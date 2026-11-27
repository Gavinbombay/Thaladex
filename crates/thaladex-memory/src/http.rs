use crate::{config::Config, embedding::QueryBusy, index, mcp, memory::{MemoryStore, NewEpisode, NewFact, is_redaction_blocked}, ui};
use axum::{
    Extension, Json, Router,
    body::to_bytes,
    extract::{Query, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use hyper::server::conn::http1;
use hyper_util::{
    rt::{TokioIo, TokioTimer},
    service::TowerToHyperService,
};
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
const BODY_LIMIT: usize = 1_048_576;
type Shared = Arc<Config>;
// Clones keep a slot occupied until blocking work actually finishes, even if
// the request times out or the caller disconnects.
type WorkPermit = Arc<OwnedSemaphorePermit>;
#[derive(Clone)]
struct Limits {
    semaphore: Arc<Semaphore>,
    timeout: Duration,
}
fn error(status: StatusCode) -> Response {
    (status, Json(json!({"error":"Unable to complete request"}))).into_response()
}
async fn run(config: Shared, permit: WorkPermit, name: &'static str, args: Value) -> Response {
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        mcp::call_with_build(&config, name, &args, index::try_build)
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(err)) if err.is::<index::BuildBusy>() || err.is::<QueryBusy>() => {
            error(StatusCode::SERVICE_UNAVAILABLE)
        }
        outcome => {
            eprintln!("HTTP operation failed: {outcome:?}");
            error(StatusCode::BAD_REQUEST)
        }
    }
}
async fn limited(
    State(limits): State<Limits>,
    mut request: Request,
    next: axum::middleware::Next,
) -> Response {
    let permit = match limits.semaphore.try_acquire_owned() {
        Ok(permit) => Arc::new(permit),
        Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE),
    };
    request.extensions_mut().insert(permit.clone());
    // Include body reading and route handling in the deadline. The local permit
    // covers the whole request; blocking closures retain their own clone.
    match tokio::time::timeout(limits.timeout, bounded(request, next)).await {
        Ok(response) => response,
        Err(_) => error(StatusCode::GATEWAY_TIMEOUT),
    }
}
async fn bounded(request: Request, next: axum::middleware::Next) -> Response {
    let (parts, body) = request.into_parts();
    match to_bytes(body, BODY_LIMIT).await {
        Ok(bytes) => {
            next.run(Request::from_parts(parts, axum::body::Body::from(bytes)))
                .await
        }
        Err(_) => error(StatusCode::PAYLOAD_TOO_LARGE),
    }
}
async fn health() -> Json<Value> {
    Json(json!({"status":"ok"}))
}
async fn search(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let args: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    let Some(query_str) = args["query"].as_str() else {
        return error(StatusCode::BAD_REQUEST);
    };
    let query_owned = query_str.to_string();
    let layer = args.get("layer").and_then(Value::as_str).filter(|s| !s.is_empty()).map(ToString::to_string);
    let corpus = args.get("corpus").and_then(Value::as_str).filter(|s| !s.is_empty()).map(ToString::to_string);
    let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(10) as usize;
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut resp = mcp::call_with_build(&config, "search", &args, index::try_build)?;
        let store = MemoryStore::open(&config.state_root)?;
        let as_of = args.get("as_of").and_then(Value::as_str).filter(|s| !s.is_empty()).map(ToString::to_string);
        let mem_hits = store.search_records(&query_owned, layer.as_deref(), corpus.as_deref(), as_of.as_deref(), limit)?;
        let _ = store.record_audit(
            "search",
            layer.as_deref().unwrap_or("all"),
            corpus.as_deref().unwrap_or("all"),
            "query",
            &format!("Search '{}' ({} memory records)", query_owned, mem_hits.len()),
        );
        if let Some(obj) = resp.as_object_mut() {
            if !mem_hits.is_empty() {
                obj.insert("why_empty".to_string(), Value::Null);
                let mut chips = obj
                    .get("cite_chips")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                for h in &mem_hits {
                    if let Some(cit) = h.get("citation").and_then(Value::as_str) {
                        chips.push(json!({
                            "citation": cit,
                            "layer": h.get("layer").and_then(Value::as_str).unwrap_or("agent_memory"),
                            "corpus": h.get("corpus").and_then(Value::as_str).unwrap_or("default"),
                            "kind": h.get("record_type").and_then(Value::as_str).unwrap_or("episode")
                        }));
                    }
                }
                obj.insert("cite_chips".to_string(), Value::Array(chips));
            }
            obj.insert("memory_records".to_string(), Value::Array(mem_hits));
        }
        Ok::<Value, anyhow::Error>(resp)
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(err)) if err.is::<index::BuildBusy>() || err.is::<QueryBusy>() => {
            error(StatusCode::SERVICE_UNAVAILABLE)
        }
        outcome => {
            eprintln!("HTTP search failed: {outcome:?}");
            error(StatusCode::BAD_REQUEST)
        }
    }
}

async fn viewer_ui() -> Response {
    (
        StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (axum::http::header::CONTENT_SECURITY_POLICY, "default-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none';"),
            (axum::http::header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (axum::http::header::X_FRAME_OPTIONS, "DENY"),
        ],
        ui::VIEWER_HTML,
    )
        .into_response()
}

async fn folio_ui() -> Response {
    (
        StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (axum::http::header::CONTENT_SECURITY_POLICY, "default-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none';"),
            (axum::http::header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (axum::http::header::X_FRAME_OPTIONS, "DENY"),
        ],
        ui::FOLIO_HTML,
    )
        .into_response()
}

async fn memory_layers(State(config): State<Shared>, Extension(permit): Extension<WorkPermit>) -> Response {
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.list_layers()
    }).await {
        Ok(Ok(layers)) => Json(json!({"layers": layers})).into_response(),
        _ => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_list_episodes(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let layer = q.get("layer").filter(|s| !s.is_empty()).cloned();
    let corpus = q.get("corpus").filter(|s| !s.is_empty()).cloned();
    let limit = q.get("limit").and_then(|s| s.parse().ok()).unwrap_or(50);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.list_episodes(layer.as_deref(), corpus.as_deref(), limit)
    }).await {
        Ok(Ok(episodes)) => Json(json!({"episodes": episodes})).into_response(),
        _ => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_add_episode(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: NewEpisode = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.add_episode(&req)
    }).await {
        Ok(Ok(ep)) => (StatusCode::CREATED, Json(ep)).into_response(),
        Ok(Err(err)) => {
            if let Some(blocked) = is_redaction_blocked(&err) {
                (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule}))).into_response()
            } else {
                error(StatusCode::BAD_REQUEST)
            }
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_list_facts(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let layer = q.get("layer").filter(|s| !s.is_empty()).cloned();
    let corpus = q.get("corpus").filter(|s| !s.is_empty()).cloned();
    let episode_id = q.get("episode_id").and_then(|s| s.parse().ok());
    let as_of = q.get("as_of").filter(|s| !s.is_empty()).cloned();
    let limit = q.get("limit").and_then(|s| s.parse().ok()).unwrap_or(100);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.list_facts(layer.as_deref(), corpus.as_deref(), episode_id, as_of.as_deref(), limit)
    }).await {
        Ok(Ok(facts)) => Json(json!({"facts": facts})).into_response(),
        _ => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_add_fact(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: NewFact = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.add_fact(&req)
    }).await {
        Ok(Ok(fact)) => (StatusCode::CREATED, Json(fact)).into_response(),
        Ok(Err(err)) => {
            if let Some(blocked) = is_redaction_blocked(&err) {
                (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule}))).into_response()
            } else {
                error(StatusCode::BAD_REQUEST)
            }
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_graph(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let layer = q.get("layer").filter(|s| !s.is_empty()).cloned();
    let corpus = q.get("corpus").filter(|s| !s.is_empty()).cloned();
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.graph_snapshot(layer.as_deref(), corpus.as_deref())
    }).await {
        Ok(Ok(g)) => Json(g).into_response(),
        _ => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn folio_api(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let limit = q.get("limit").and_then(|s| s.parse().ok()).unwrap_or(100);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.folio_entries(limit)
    }).await {
        Ok(Ok(entries)) => Json(json!({"entries": entries})).into_response(),
        _ => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}
async fn page(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    query: Result<Query<Value>, axum::extract::rejection::QueryRejection>,
) -> Response {
    match query {
        Ok(Query(args)) => run(config, permit, "read_page", args).await,
        Err(_) => error(StatusCode::BAD_REQUEST),
    }
}
async fn backlinks(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    query: Result<Query<Value>, axum::extract::rejection::QueryRejection>,
) -> Response {
    match query {
        Ok(Query(args)) => run(config, permit, "backlinks", args).await,
        Err(_) => error(StatusCode::BAD_REQUEST),
    }
}
async fn recent(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
) -> Response {
    run(config, permit, "recent_changes", json!({})).await
}
async fn rebuild(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    if !bytes.is_empty() && serde_json::from_slice::<Value>(&bytes).is_err() {
        return error(StatusCode::BAD_REQUEST);
    }
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        index::try_build(&config)
    }).await {
        Ok(Ok(index))=>Json(json!({"ok":true,"pages":index.pages.len(),"chunks":index.chunks.len(),"built_at":index.built_at})).into_response(),
        Ok(Err(err)) if err.is::<index::BuildBusy>() => error(StatusCode::SERVICE_UNAVAILABLE),
        outcome=>{eprintln!("HTTP reindex failed: {outcome:?}");error(StatusCode::INTERNAL_SERVER_ERROR)}
    }
}
pub fn router(config: Config) -> anyhow::Result<Router> {
    config.validate()?;
    let limits = Limits {
        semaphore: Arc::new(Semaphore::new(config.max_concurrent_http_requests)),
        timeout: Duration::from_secs(config.http_request_timeout_secs),
    };
    Ok(Router::new()
        .route("/", get(viewer_ui))
        .route("/viewer", get(viewer_ui))
        .route("/folio", get(folio_ui))
        .route("/health", get(health))
        .route("/v1/search", post(search))
        .route("/v1/page", get(page))
        .route("/v1/backlinks", get(backlinks))
        .route("/v1/recent", get(recent))
        .route("/v1/reindex", post(rebuild))
        .route("/v1/sync", post(rebuild))
        .route("/v1/memory/layers", get(memory_layers))
        .route("/v1/memory/episodes", get(memory_list_episodes).post(memory_add_episode))
        .route("/v1/memory/facts", get(memory_list_facts).post(memory_add_fact))
        .route("/v1/memory/graph", get(memory_graph))
        .route("/v1/folio", get(folio_api))
        .fallback(|| async { error(StatusCode::NOT_FOUND) })
        .method_not_allowed_fallback(|| async { error(StatusCode::METHOD_NOT_ALLOWED) })
        .layer(axum::middleware::from_fn_with_state(limits, limited))
        .with_state(Arc::new(config)))
}
async fn accept_connection(
    listener: &tokio::net::TcpListener,
    connections: Arc<Semaphore>,
) -> anyhow::Result<(tokio::net::TcpStream, OwnedSemaphorePermit)> {
    // Reserve a slot before accepting, including before any HTTP parsing.
    let permit = connections.acquire_owned().await?;
    let (stream, _) = listener.accept().await?;
    Ok((stream, permit))
}

pub fn serve(config: Config) -> anyhow::Result<()> {
    config.validate()?;
    let address = config.bind;
    let connections = Arc::new(Semaphore::new(config.max_http_connections));
    let header_timeout = Duration::from_secs(config.http_request_timeout_secs);
    let router = router(config)?;
    tokio::runtime::Runtime::new()?.block_on(async move {
        let listener = tokio::net::TcpListener::bind(address).await?;
        loop {
            // Acquire before accept so even connections that have not sent a
            // request are bounded. Excess connections wait in the OS backlog.
            let (stream, permit) = match accept_connection(&listener, connections.clone()).await {
                Ok(connection) => connection,
                Err(_) => {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
            };
            let service = TowerToHyperService::new(router.clone());
            tokio::spawn(async move {
                let _permit = permit;
                let _ = http1::Builder::new()
                    .timer(TokioTimer::new())
                    .header_read_timeout(header_timeout)
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::{TcpListener, TcpStream};

    #[tokio::test]
    async fn connection_admission_reserves_and_releases_slots() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let connections = Arc::new(Semaphore::new(1));
        let client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (stream, permit) = accept_connection(&listener, connections.clone())
            .await
            .unwrap();
        assert_eq!(connections.available_permits(), 0);
        assert!(connections.clone().try_acquire_owned().is_err());
        drop((stream, permit, client));
        assert_eq!(connections.available_permits(), 1);
        let client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (stream, permit) = accept_connection(&listener, connections.clone())
            .await
            .unwrap();
        assert_eq!(connections.available_permits(), 0);
        drop((stream, permit, client));
    }
}
