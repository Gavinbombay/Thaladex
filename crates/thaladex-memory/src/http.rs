use crate::{
    compiler,
    config::Config,
    embedding::{Embedder, QueryBusy},
    index, mcp,
    memory::{
        BatchIngestRequest, MaintenancePassRequest, MemoryStore, NewFact, UpsertMemoryBlock,
        is_redaction_blocked, is_version_conflict,
    },
    scenes::{self, NewForesightState, RecordTrajectoryRequest},
    ui,
};
use axum::{
    Extension, Json, Router,
    body::to_bytes,
    extract::{Path, Query, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use hyper::server::conn::http1;
use hyper_util::{
    rt::{TokioIo, TokioTimer},
    service::TowerToHyperService,
};
use serde::Deserialize;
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
    payload_body_limit: usize,
    semaphore: Arc<Semaphore>,
    timeout: Duration,
}
fn error(status: StatusCode) -> Response {
    (status, Json(json!({"error":"Unable to complete request"}))).into_response()
}

/// F14: consistent permanent (400/409) vs retryable (503) vs internal (500) HTTP error mapping.
fn classify_store_error(err: &anyhow::Error) -> StatusCode {
    if err.is::<index::BuildBusy>() || err.is::<QueryBusy>() {
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    if is_version_conflict(err).is_some() {
        return StatusCode::CONFLICT;
    }
    if is_redaction_blocked(err).is_some() {
        return StatusCode::BAD_REQUEST;
    }
    for cause in err.chain() {
        if let Some(sql_err) = cause.downcast_ref::<rusqlite::Error>() {
            match sql_err {
                rusqlite::Error::SqliteFailure(ffi_err, _)
                    if matches!(
                        ffi_err.code,
                        rusqlite::ErrorCode::DatabaseBusy
                            | rusqlite::ErrorCode::DatabaseLocked
                            | rusqlite::ErrorCode::SystemIoFailure
                    ) =>
                {
                    return StatusCode::SERVICE_UNAVAILABLE;
                }
                _ => return StatusCode::INTERNAL_SERVER_ERROR,
            }
        }
        if let Some(io_err) = cause.downcast_ref::<std::io::Error>() {
            if io_err.raw_os_error() == Some(18) {
                return StatusCode::BAD_REQUEST;
            }
            return match io_err.kind() {
                std::io::ErrorKind::NotFound => StatusCode::NOT_FOUND,
                std::io::ErrorKind::InvalidInput
                | std::io::ErrorKind::InvalidData
                | std::io::ErrorKind::PermissionDenied => StatusCode::BAD_REQUEST,
                std::io::ErrorKind::WouldBlock
                | std::io::ErrorKind::TimedOut
                | std::io::ErrorKind::Interrupted => StatusCode::SERVICE_UNAVAILABLE,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            };
        }
    }
    let msg = err.to_string();
    let lower = msg.to_ascii_lowercase();
    if lower.contains("redaction_blocked") {
        return StatusCode::BAD_REQUEST;
    }
    if lower.contains("no such file") {
        return StatusCode::NOT_FOUND;
    }
    if lower.contains("database is locked")
        || lower.contains("database table is locked")
        || lower.contains("busy")
        || lower.contains("retry")
    {
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    if lower.contains("invalid")
        || lower.contains("must not be empty")
        || lower.contains("provide a source reference")
        || lower.contains("unsupported_")
        || lower.contains("not found")
        || lower.contains("conflict:")
        || lower.contains("redaction_blocked")
        || lower.contains("exceeds")
        || lower.contains("required")
        || lower.contains("expected ")
        || lower.contains("escape")
        || lower.contains("outside")
        || lower.contains("must be")
        || lower.contains("path ")
        || lower.contains("markdown")
        || lower.contains("relative")
    {
        return StatusCode::BAD_REQUEST;
    }
    StatusCode::INTERNAL_SERVER_ERROR
}
async fn run(config: Shared, permit: WorkPermit, name: &'static str, args: Value) -> Response {
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        mcp::call_with_build(&config, name, &args, index::try_build)
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(err)) => {
            let status = classify_store_error(&err);
            crate::log::error("http", format_args!("HTTP operation failed ({status}): {err:?}"));
            error(status)
        }
        Err(join_err) => {
            crate::log::error("http", format_args!("HTTP operation join failed: {join_err:?}"));
            error(StatusCode::INTERNAL_SERVER_ERROR)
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
    let body_limit = if request.method() == axum::http::Method::POST
        && request.uri().path() == STORE_PAYLOAD_PATH
    {
        limits.payload_body_limit
    } else {
        BODY_LIMIT
    };
    match tokio::time::timeout(limits.timeout, bounded(request, next, body_limit)).await {
        Ok(response) => response,
        Err(_) => error(StatusCode::GATEWAY_TIMEOUT),
    }
}
fn is_loopback_host_str(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let host_only = if let Some(rest) = trimmed.strip_prefix('[') {
        match rest.split_once(']') {
            Some((inner, after)) if after.is_empty() || after.starts_with(':') => inner,
            _ => return false,
        }
    } else if trimmed.matches(':').count() == 1 {
        trimmed.split_once(':').map(|(h, _)| h).unwrap_or(trimmed)
    } else {
        trimmed
    };
    host_only.eq_ignore_ascii_case("localhost")
        || host_only == "127.0.0.1"
        || host_only == "::1"
}

fn is_loopback_origin_str(raw: &str) -> bool {
    let trimmed = raw.trim();
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    if authority.contains('@') || authority.is_empty() {
        return false;
    }
    is_loopback_host_str(authority)
}

fn validate_loopback_headers(parts: &axum::http::request::Parts) -> Result<(), StatusCode> {
    if let Some(host_val) = parts.headers.get(axum::http::header::HOST) {
        let host_str = host_val.to_str().map_err(|_| StatusCode::FORBIDDEN)?;
        if !is_loopback_host_str(host_str) {
            return Err(StatusCode::FORBIDDEN);
        }
    }
    if let Some(sfs_val) = parts.headers.get("sec-fetch-site") {
        let sfs = sfs_val.to_str().map_err(|_| StatusCode::FORBIDDEN)?;
        if sfs.trim().eq_ignore_ascii_case("cross-site") {
            return Err(StatusCode::FORBIDDEN);
        }
    }
    if let Some(origin_val) = parts.headers.get(axum::http::header::ORIGIN) {
        let origin = origin_val.to_str().map_err(|_| StatusCode::FORBIDDEN)?;
        if !is_loopback_origin_str(origin) {
            return Err(StatusCode::FORBIDDEN);
        }
    }
    Ok(())
}

fn is_mutating_method(method: &axum::http::Method) -> bool {
    matches!(
        *method,
        axum::http::Method::POST
            | axum::http::Method::PUT
            | axum::http::Method::PATCH
            | axum::http::Method::DELETE
    )
}

fn has_json_content_type(parts: &axum::http::request::Parts) -> bool {
    let Some(ct_val) = parts.headers.get(axum::http::header::CONTENT_TYPE) else {
        return false;
    };
    let Ok(ct_str) = ct_val.to_str() else {
        return false;
    };
    let media_type = ct_str.split(';').next().unwrap_or("").trim();
    media_type.eq_ignore_ascii_case("application/json")
}

async fn bounded(request: Request, next: axum::middleware::Next, body_limit: usize) -> Response {
    let (parts, body) = request.into_parts();
    if let Err(code) = validate_loopback_headers(&parts) {
        return error(code);
    }
    match to_bytes(body, body_limit).await {
        Ok(bytes) => {
            if is_mutating_method(&parts.method) && !bytes.is_empty() && !has_json_content_type(&parts) {
                return error(StatusCode::UNSUPPORTED_MEDIA_TYPE);
            }
            next.run(Request::from_parts(parts, axum::body::Body::from(bytes)))
                .await
        }
        Err(_) => error(StatusCode::PAYLOAD_TOO_LARGE),
    }
}
async fn health(State(config): State<Shared>) -> Json<Value> {
    Json(crate::embedding::sidecar_health_report(&config))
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
    if args.get("query").and_then(Value::as_str).is_none() {
        return error(StatusCode::BAD_REQUEST);
    }
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        mcp::call_with_build(&config, "search", &args, index::try_build)
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(err)) => {
            let status = classify_store_error(&err);
            crate::log::error("http", format_args!("HTTP search failed ({status}): {err:?}"));
            error(status)
        }
        Err(join_err) => {
            crate::log::error("http", format_args!("HTTP search join failed: {join_err:?}"));
            error(StatusCode::INTERNAL_SERVER_ERROR)
        }
    }
}

async fn viewer_ui() -> Response {
    (
        StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (axum::http::header::CONTENT_SECURITY_POLICY, "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none';"),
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
            (axum::http::header::CONTENT_SECURITY_POLICY, "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none';"),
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
        let store = MemoryStore::open(&config.state_root)?;
        let layers = store.list_layers()?;
        let disk_ann = store.disk_ann_status();
        Ok::<_, anyhow::Error>((layers, disk_ann))
    }).await {
        Ok(Ok((layers, disk_ann))) => Json(json!({"layers": layers, "disk_ann": disk_ann})).into_response(),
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
        let store = MemoryStore::open(&config.state_root)?;
        let episodes = store.list_episodes(layer.as_deref(), corpus.as_deref(), limit)?;
        let total_count = store.count_active_episodes(layer.as_deref(), corpus.as_deref())?;
        Ok::<_, anyhow::Error>((episodes, total_count))
    }).await {
        Ok(Ok((episodes, total_count))) => {
            let truncated = total_count > episodes.len();
            Json(json!({
                "episodes": episodes,
                "total_count": total_count,
                "truncated": truncated,
                "server_cap": 200
            })).into_response()
        }
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_expand_span(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Ok(Json(args)) = payload else {
        return error(StatusCode::BAD_REQUEST);
    };
    run(config, permit, "memory_expand_span", args).await
}

async fn memory_recall_occurrences(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Ok(Json(args)) = payload else {
        return error(StatusCode::BAD_REQUEST);
    };
    run(config, permit, "memory_recall_occurrences", args).await
}

async fn memory_episode_status(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let Some(title_prefix) = q.get("title_prefix").filter(|s| !s.trim().is_empty()).cloned() else {
        return error(StatusCode::BAD_REQUEST);
    };
    let layer = q.get("layer").filter(|s| !s.is_empty()).cloned();
    let corpus = q.get("corpus").filter(|s| !s.is_empty()).cloned();
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.episode_status_by_prefix(
            &title_prefix,
            layer.as_deref(),
            corpus.as_deref(),
        )
    }).await {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_withdraw_source(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let expected_nonce = std::env::var("THALADEX_MANAGED_WITHDRAW_NONCE").ok();
    memory_withdraw_source_with_nonce(config, permit, expected_nonce.as_deref(), request).await
}

const STORE_PAYLOAD_PATH: &str = "/v1/memory/store_payload";
const PAYLOAD_UPLOAD_PATH: &str = "/v1/memory/payload_upload";

async fn memory_payload_upload(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let req: crate::payload_upload::PayloadUploadChunkRequest =
            serde_json::from_slice(&bytes)
                .map_err(|_| anyhow::anyhow!("invalid chunked upload request"))?;
        let store = MemoryStore::open_with_config(&config)?;
        store.upload_payload_chunk(&config, &req)
    })
    .await
    {
        Ok(Ok(result)) => Json(result).into_response(),
        Ok(Err(err)) => {
            if let Some(blocked) = is_redaction_blocked(&err) {
                (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({
                    "error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule
                }))).into_response()
            } else if err.to_string().contains("source_ref_tombstoned") {
                (StatusCode::CONFLICT, Json(json!({"code":"SOURCE_REF_TOMBSTONED"}))).into_response()
            } else if err.to_string().contains("max_payload_bytes")
                || err.to_string().contains("max_chunk_bytes")
                || err.to_string().contains("staged bytes")
            {
                error(StatusCode::PAYLOAD_TOO_LARGE)
            } else {
                error(classify_store_error(&err))
            }
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_store_payload(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let limit = config.payload_body_limit();
    payload_request(config, permit, request, limit, MemoryStore::store_payload).await
}

async fn memory_read_payload_span(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    payload_request(config, permit, request, BODY_LIMIT, MemoryStore::read_payload_span).await
}

async fn payload_request<T, R>(
    config: Shared,
    permit: WorkPermit,
    request: Request,
    limit: usize,
    operation: fn(&MemoryStore, &T) -> anyhow::Result<R>,
) -> Response
where
    T: serde::de::DeserializeOwned + 'static,
    R: serde::Serialize + Send + 'static,
{
    let bytes = match to_bytes(request.into_body(), limit).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let req = serde_json::from_slice(&bytes)
            .map_err(|_| anyhow::anyhow!("invalid payload request"))?;
        operation(&MemoryStore::open_with_config(&config)?, &req)
    }).await {
        Ok(Ok(result)) => Json(result).into_response(),
        Ok(Err(err)) => {
            if let Some(blocked) = is_redaction_blocked(&err) {
                (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({
                    "error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule
                }))).into_response()
            } else if err.to_string().contains("source_ref_tombstoned") {
                (StatusCode::CONFLICT, Json(json!({"code":"SOURCE_REF_TOMBSTONED"}))).into_response()
            } else if err.to_string() == "payload exceeds max_payload_bytes" {
                error(StatusCode::PAYLOAD_TOO_LARGE)
            } else {
                error(classify_store_error(&err))
            }
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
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
    let raw: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    let extract = raw.get("extract").and_then(Value::as_bool).unwrap_or(false);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        mcp::write_episode(&config, raw, extract, false)
    }).await {
        Ok(Ok(ep)) => (StatusCode::CREATED, Json(ep)).into_response(),
        Ok(Err(err)) => {
            let msg = err.to_string();
            if let Some(blocked) = is_redaction_blocked(&err) {
                (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule}))).into_response()
            } else if msg.contains("source_ref_tombstoned") {
                (StatusCode::CONFLICT, Json(json!({"error": msg, "code": "SOURCE_REF_TOMBSTONED"}))).into_response()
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
    let include_historical = q
        .get("include_historical")
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes"));
    let limit = q.get("limit").and_then(|s| s.parse().ok()).unwrap_or(100);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.list_facts_with_options(
            layer.as_deref(),
            corpus.as_deref(),
            episode_id,
            as_of.as_deref(),
            include_historical,
            limit,
        )
    }).await {
        Ok(Ok(facts)) => Json(json!({"facts": facts})).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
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
        let store = MemoryStore::open(&config.state_root)?;
        let embedder = Embedder::new(&config).ok();
        store.add_fact_with_embedder(&req, embedder.as_ref(), &config.model)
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

#[derive(Debug, Default, Deserialize)]
struct ConsolidateRequest {
    #[serde(default)]
    layer: Option<String>,
    #[serde(default)]
    corpus: Option<String>,
    #[serde(default)]
    apply: bool,
    #[serde(default)]
    compact_disk_ann: bool,
    #[serde(default)]
    safe: bool,
    #[serde(default)]
    preview_only: bool,
    #[serde(default)]
    cursor_fact_id: Option<i64>,
    #[serde(default)]
    max_items: Option<usize>,
    #[serde(default)]
    dry_run: Option<bool>,
    #[serde(default)]
    run_wal_optimize: Option<bool>,
    #[serde(default)]
    maintenance: bool,
}

#[derive(Debug, Default, Deserialize)]
struct WithdrawSourceRequest {
    #[serde(default)]
    source_ref: Option<String>,
    #[serde(default)]
    producer_id: Option<String>,
    #[serde(default)]
    event_id: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    layer: Option<String>,
    #[serde(default)]
    corpus: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct AnnCompactRequest {
    #[serde(default)]
    model: Option<String>,
}

async fn memory_consolidate(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: ConsolidateRequest = if bytes.is_empty() {
        ConsolidateRequest::default()
    } else {
        match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(_) => return error(StatusCode::BAD_REQUEST),
        }
    };
    let layer = req.layer.filter(|s| !s.is_empty());
    let corpus = req.corpus.filter(|s| !s.is_empty());
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.consolidate(
            layer.as_deref(),
            corpus.as_deref(),
            req.apply,
        )
    })
    .await
    {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_sleep(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: ConsolidateRequest = if bytes.is_empty() {
        ConsolidateRequest::default()
    } else {
        match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(_) => return error(StatusCode::BAD_REQUEST),
        }
    };
    let wants_maintenance = req.maintenance
        || req.cursor_fact_id.is_some()
        || req.max_items.is_some()
        || req.dry_run.is_some()
        || req.run_wal_optimize.is_some();
    if wants_maintenance {
        let maint = MaintenancePassRequest {
            layer: req.layer,
            corpus: req.corpus,
            cursor_fact_id: req.cursor_fact_id,
            max_items: req.max_items,
            dry_run: req.dry_run,
            run_wal_optimize: req.run_wal_optimize,
        };
        return memory_maintenance_run(config, permit, maint).await;
    }
    let layer = req.layer.filter(|s| !s.is_empty());
    let corpus = req.corpus.filter(|s| !s.is_empty());
    let compact_disk_ann = req.compact_disk_ann && !req.preview_only;
    let sleep_policy = crate::memory::SleepPolicy {
        safe: req.safe,
        preview_only: req.preview_only,
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        let embedder = Embedder::new(&config).ok();
        let mut report = store.sleep_consolidate_with_policy(
            &config,
            embedder.as_ref(),
            layer.as_deref(),
            corpus.as_deref(),
            req.apply,
            sleep_policy,
        )?;
        if compact_disk_ann
            && report.get("disk_ann_compacted").is_none_or(Value::is_null)
            && let Some(target_model) = store.default_vector_model(Some(&config.model))
        {
            let compact_report = store.compact_disk_ann(&target_model)?;
            if let Some(obj) = report.as_object_mut() {
                obj.insert(
                    "disk_ann_compacted".to_string(),
                    serde_json::to_value(&compact_report)?,
                );
            }
        }
        Ok::<_, anyhow::Error>(report)
    })
    .await
    {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_maintenance(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: MaintenancePassRequest = if bytes.is_empty() {
        MaintenancePassRequest::default()
    } else {
        match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(_) => return error(StatusCode::BAD_REQUEST),
        }
    };
    memory_maintenance_run(config, permit, req).await
}

async fn memory_maintenance_run(
    config: Shared,
    permit: WorkPermit,
    req: MaintenancePassRequest,
) -> Response {
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        let receipt = store.run_maintenance_pass(&req)?;
        Ok::<_, anyhow::Error>(receipt)
    })
    .await
    {
        Ok(Ok(receipt)) => Json(receipt).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_ann_compact(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: AnnCompactRequest = if bytes.is_empty() {
        AnnCompactRequest::default()
    } else {
        match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(_) => return error(StatusCode::BAD_REQUEST),
        }
    };
    let requested_model = req
        .model
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        let model = if let Some(explicit) = requested_model {
            explicit
        } else if let Some(detected) = store.default_vector_model(Some(&config.model)) {
            detected
        } else if !config.model.trim().is_empty() {
            config.model.trim().to_string()
        } else {
            anyhow::bail!("no vector model specified or indexed");
        };
        let report = store.compact_disk_ann(&model)?;
        let disk_ann = store.disk_ann_status();
        let mut out = serde_json::to_value(&report)?;
        if let Some(obj) = out.as_object_mut() {
            obj.insert("disk_ann".to_string(), serde_json::to_value(&disk_ann)?);
        }
        Ok::<_, anyhow::Error>(out)
    })
    .await
    {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_list_blocks(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let namespace = q.get("namespace").filter(|s| !s.is_empty()).cloned();
    let block_key = q.get("block_key").filter(|s| !s.is_empty()).cloned();
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?
            .list_memory_blocks(namespace.as_deref(), block_key.as_deref())
    })
    .await
    {
        Ok(Ok(blocks)) => Json(json!({"blocks": blocks})).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_set_block(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: UpsertMemoryBlock = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        MemoryStore::open(&config.state_root)?.set_memory_block(&req)
    })
    .await
    {
        Ok(Ok(block)) => Json(block).into_response(),
        Ok(Err(err)) => {
            if let Some(blocked) = is_redaction_blocked(&err) {
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule})),
                )
                    .into_response()
            } else if let Some(conflict) = is_version_conflict(&err) {
                (
                    StatusCode::CONFLICT,
                    Json(json!({
                        "error": "VERSION_CONFLICT",
                        "code": "VERSION_CONFLICT",
                        "namespace": conflict.namespace,
                        "block_key": conflict.block_key,
                        "expected_version": conflict.expected_version,
                        "actual_version": conflict.actual_version
                    })),
                )
                    .into_response()
            } else {
                error(StatusCode::BAD_REQUEST)
            }
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_ingest_batch(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: BatchIngestRequest = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        let embedder = Embedder::new(&config).ok();
        store.ingest_batch(&req, embedder.as_ref(), &config.model)
    })
    .await
    {
        Ok(Ok(report)) => (StatusCode::CREATED, Json(report)).into_response(),
        Ok(Err(err)) => {
            let msg = err.to_string();
            if let Some(blocked) = is_redaction_blocked(&err) {
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule})),
                )
                    .into_response()
            } else if msg.contains("event_identity_conflict") {
                (
                    StatusCode::CONFLICT,
                    Json(json!({"error": msg, "code": "EVENT_IDENTITY_CONFLICT"})),
                )
                    .into_response()
            } else if msg.contains("event_tombstoned") {
                (
                    StatusCode::CONFLICT,
                    Json(json!({"error": msg, "code": "EVENT_TOMBSTONED"})),
                )
                    .into_response()
            } else if msg.contains("source_ref_tombstoned") {
                (
                    StatusCode::CONFLICT,
                    Json(json!({"error": msg, "code": "SOURCE_REF_TOMBSTONED"})),
                )
                    .into_response()
            } else {
                error(StatusCode::BAD_REQUEST)
            }
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_managed_withdraw_nonce(
    headers: &axum::http::HeaderMap,
    expected: Option<&str>,
) -> bool {
    let Some(expected_nonce) = expected.filter(|s| !s.is_empty()) else {
        return true;
    };
    let mut vals = headers.get_all("x-thaladex-withdraw-nonce").iter();
    let Some(header_val) = vals.next() else {
        return false;
    };
    if vals.next().is_some() {
        return false;
    }
    let Ok(provided) = header_val.to_str() else {
        return false;
    };
    if !provided.is_ascii() {
        return false;
    }
    constant_time_eq(provided.as_bytes(), expected_nonce.as_bytes())
}

async fn memory_withdraw_source_with_nonce(
    config: Shared,
    permit: WorkPermit,
    expected_nonce: Option<&str>,
    request: Request,
) -> Response {
    if !check_managed_withdraw_nonce(request.headers(), expected_nonce) {
        return error(StatusCode::FORBIDDEN);
    }
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: WithdrawSourceRequest = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        store.withdraw_source_scoped(
            req.source_ref.as_deref(),
            req.producer_id.as_deref(),
            req.event_id.as_deref(),
            req.reason.as_deref(),
            req.layer.as_deref(),
            req.corpus.as_deref(),
        )
    })
    .await
    {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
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

#[derive(Debug, Default, Deserialize)]
struct RebuildScenesBody {
    #[serde(default)]
    corpus: Option<String>,
    #[serde(default)]
    temporal_window_secs: Option<i64>,
}

async fn memory_scenes_rebuild(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: RebuildScenesBody = if bytes.is_empty() {
        RebuildScenesBody::default()
    } else {
        match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(_) => return error(StatusCode::BAD_REQUEST),
        }
    };
    let corpus = req.corpus.filter(|s| !s.trim().is_empty());
    let window = req
        .temporal_window_secs
        .unwrap_or(scenes::DEFAULT_TEMPORAL_WINDOW_SECS);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        let report = scenes::rebuild_scenes(store.connection(), corpus.as_deref(), window)?;
        let _ = store.record_audit(
            "scenes_rebuild",
            "all",
            corpus.as_deref().unwrap_or("all"),
            "scenes",
            &format!("Rebuilt {} scene(s)", report.scenes_rebuilt),
        );
        Ok::<scenes::RebuildScenesReport, anyhow::Error>(report)
    })
    .await
    {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(err)) => {
            if let Some(blocked) = is_redaction_blocked(&err) {
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule})),
                )
                    .into_response()
            } else {
                error(StatusCode::BAD_REQUEST)
            }
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_scenes_list(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let corpus = q.get("corpus").filter(|s| !s.is_empty()).cloned();
    let query = q.get("query").filter(|s| !s.trim().is_empty()).cloned();
    let limit = q.get("limit").and_then(|s| s.parse().ok()).unwrap_or(50);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        if let Some(q_str) = query {
            let matches = scenes::match_scenes(store.connection(), &q_str, corpus.as_deref(), limit)?;
            let matched_scenes: Vec<_> = matches.iter().map(|m| m.scene.clone()).collect();
            Ok::<Value, anyhow::Error>(json!({"scenes": matched_scenes, "matches": matches}))
        } else {
            let items = scenes::list_scenes(store.connection(), corpus.as_deref(), limit)?;
            Ok::<Value, anyhow::Error>(json!({"scenes": items}))
        }
    })
    .await
    {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_foresight_add(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: NewForesightState = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        let item = scenes::add_foresight(store.connection(), &req)?;
        let _ = store.record_audit(
            "foresight_add",
            "all",
            &item.corpus,
            &format!("foresight:{}", item.id),
            &item.title,
        );
        Ok::<scenes::ForesightState, anyhow::Error>(item)
    })
    .await
    {
        Ok(Ok(item)) => (StatusCode::CREATED, Json(item)).into_response(),
        Ok(Err(err)) => {
            if let Some(blocked) = is_redaction_blocked(&err) {
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule})),
                )
                    .into_response()
            } else {
                error(StatusCode::BAD_REQUEST)
            }
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_foresight_list(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let corpus = q.get("corpus").filter(|s| !s.is_empty()).cloned();
    let status = q.get("status").filter(|s| !s.is_empty()).cloned();
    let query = q.get("query").filter(|s| !s.trim().is_empty()).cloned();
    let as_of = q.get("as_of").filter(|s| !s.is_empty()).cloned();
    let horizon_secs = q
        .get("horizon_secs")
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(scenes::DEFAULT_FORESIGHT_HORIZON_SECS);
    let auto_expire_requested = q
        .get("auto_expire")
        .is_some_and(|s| matches!(s.as_str(), "true" | "1" | "yes"));
    if auto_expire_requested {
        return error(StatusCode::BAD_REQUEST);
    }
    let limit = q.get("limit").and_then(|s| s.parse().ok()).unwrap_or(50);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        if query.is_some() || as_of.is_some() {
            let matches = scenes::query_active_foresight_with_options(
                store.connection(),
                query.as_deref().unwrap_or(""),
                as_of.as_deref(),
                corpus.as_deref(),
                limit,
                horizon_secs,
                false,
            )?;
            let items: Vec<_> = matches.iter().map(|m| m.foresight.clone()).collect();
            Ok::<Value, anyhow::Error>(json!({"foresight": items, "matches": matches}))
        } else {
            let items = scenes::list_foresight(
                store.connection(),
                corpus.as_deref(),
                status.as_deref(),
                limit,
            )?;
            Ok::<Value, anyhow::Error>(json!({"foresight": items}))
        }
    })
    .await
    {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

#[derive(Debug, Deserialize)]
struct ExpireForesightBody {
    corpus: String,
}

async fn memory_foresight_expire(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: ExpireForesightBody = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    let corpus = req.corpus.trim().to_string();
    if corpus.is_empty() {
        return error(StatusCode::BAD_REQUEST);
    }
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        let expired = scenes::expire_overdue_foresight(store.connection(), None, Some(&corpus))?;
        let _ = store.record_audit(
            "foresight_expire",
            "all",
            &corpus,
            "foresight",
            &format!("Expired {expired} overdue foresight state(s) in corpus '{corpus}'"),
        );
        Ok::<Value, anyhow::Error>(json!({"corpus": corpus, "expired_count": expired}))
    })
    .await
    {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

#[derive(Debug, Default, Deserialize)]
struct ResolveForesightBody {
    #[serde(default)]
    note: Option<String>,
}

async fn memory_foresight_resolve(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    Path(id): Path<i64>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: ResolveForesightBody = if bytes.is_empty() {
        ResolveForesightBody::default()
    } else {
        match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(_) => return error(StatusCode::BAD_REQUEST),
        }
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        let item = scenes::resolve_foresight(store.connection(), id, req.note.as_deref())?;
        let _ = store.record_audit(
            "foresight_resolve",
            "all",
            &item.corpus,
            &format!("foresight:{}", item.id),
            &format!("Resolved foresight:{}", item.id),
        );
        Ok::<scenes::ForesightState, anyhow::Error>(item)
    })
    .await
    {
        Ok(Ok(item)) => Json(item).into_response(),
        Ok(Err(err)) => {
            if let Some(blocked) = is_redaction_blocked(&err) {
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule})),
                )
                    .into_response()
            } else if scenes::is_not_found(&err).is_some() {
                error(StatusCode::NOT_FOUND)
            } else {
                error(StatusCode::BAD_REQUEST)
            }
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_trajectories_record(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let req: RecordTrajectoryRequest = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        let traj = scenes::record_trajectory(store.connection(), &req)?;
        let _ = store.record_audit(
            "trajectory_record",
            "procedural",
            &traj.corpus,
            &format!("trajectory:{}", traj.id),
            &traj.task_pattern,
        );
        Ok::<scenes::AgentTrajectory, anyhow::Error>(traj)
    })
    .await
    {
        Ok(Ok(traj)) => (StatusCode::CREATED, Json(traj)).into_response(),
        Ok(Err(err)) => {
            if let Some(blocked) = is_redaction_blocked(&err) {
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule})),
                )
                    .into_response()
            } else {
                error(StatusCode::BAD_REQUEST)
            }
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn memory_trajectories_list(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let corpus = q.get("corpus").filter(|s| !s.is_empty()).cloned();
    let query = q.get("query").filter(|s| !s.trim().is_empty()).cloned();
    let limit = q.get("limit").and_then(|s| s.parse().ok()).unwrap_or(50);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = MemoryStore::open(&config.state_root)?;
        if let Some(q_str) = query {
            let matches =
                scenes::match_trajectories(store.connection(), &q_str, corpus.as_deref(), limit)?;
            let items: Vec<_> = matches.iter().map(|m| m.trajectory.clone()).collect();
            Ok::<Value, anyhow::Error>(json!({"trajectories": items, "matches": matches}))
        } else {
            let items = scenes::list_trajectories(store.connection(), corpus.as_deref(), limit)?;
            Ok::<Value, anyhow::Error>(json!({"trajectories": items}))
        }
    })
    .await
    {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(err)) => error(classify_store_error(&err)),
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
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

async fn context_compile(
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
    request: Request,
) -> Response {
    let bytes = match to_bytes(request.into_body(), BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::PAYLOAD_TOO_LARGE),
    };
    let raw: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    let explicit_pack_format = raw.get("pack_format").is_some();
    let mut req: compiler::CompileRequest = match serde_json::from_value(raw) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_REQUEST),
    };
    if !explicit_pack_format
        && let Some(fmt) = config.effective_default_pack_format()
    {
        req.pack_format = fmt;
    }
    crate::prefix_cache::apply_request_prefix_cache_mode(&mut req);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        compiler::compile_context_with_build(&config, &req, index::try_build)
    })
    .await
    {
        Ok(Ok(resp)) => Json(resp).into_response(),
        Ok(Err(err)) if err.is::<index::BuildBusy>() || err.is::<QueryBusy>() => {
            error(StatusCode::SERVICE_UNAVAILABLE)
        }
        Ok(Err(err)) if err.to_string().contains("unsupported_temporal_mode") => {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": err.to_string(), "code": "UNSUPPORTED_TEMPORAL_MODE"})),
            )
                .into_response()
        }
        Ok(Err(err)) => {
            crate::log::error("http", format_args!("HTTP context compile failed: {err:#}"));
            error(StatusCode::BAD_REQUEST)
        }
        Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

async fn ledger_verify(
    Query(check): Query<crate::ledger::Checkpoint>,
    State(config): State<Shared>,
    Extension(permit): Extension<WorkPermit>,
) -> Response {
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        check.verify(&MemoryStore::open(&config.state_root)?)
    })
    .await
    {
        Ok(Ok(report)) => Json(report).into_response(),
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
        let index = index::try_build(&config)?;
        let memory_embedded = if let Ok(embedder) = Embedder::new(&config)
            && embedder.has_endpoints()
            && let Ok(store) = MemoryStore::open(&config.state_root)
        {
            store.embed_missing(&embedder, &config.model).unwrap_or(0)
        } else {
            0
        };
        Ok::<(index::Index, usize), anyhow::Error>((index, memory_embedded))
    }).await {
        Ok(Ok((index, memory_embedded))) => Json(json!({
            "ok": true,
            "pages": index.pages.len(),
            "chunks": index.chunks.len(),
            "built_at": index.built_at,
            "memory_embedded": memory_embedded
        })).into_response(),
        Ok(Err(err)) if err.is::<index::BuildBusy>() => error(StatusCode::SERVICE_UNAVAILABLE),
        outcome => {
            crate::log::error("http", format_args!("HTTP reindex failed: {outcome:?}"));
            error(StatusCode::INTERNAL_SERVER_ERROR)
        }
    }
}
pub fn router(config: Config) -> anyhow::Result<Router> {
    config.validate()?;
    let limits = Limits {
        payload_body_limit: config.payload_body_limit(),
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
        .route(STORE_PAYLOAD_PATH, post(memory_store_payload))
        .route(PAYLOAD_UPLOAD_PATH, post(memory_payload_upload))
        .route("/v1/memory/read_payload_span", post(memory_read_payload_span))
        .route("/v1/memory/episodes/status", get(memory_episode_status))
        .route("/v1/memory/expand_span", post(memory_expand_span))
        .route("/v1/memory/occurrences", post(memory_recall_occurrences))
        .route("/v1/memory/facts", get(memory_list_facts).post(memory_add_fact))
        .route("/v1/memory/consolidate", post(memory_consolidate))
        .route("/v1/memory/sleep", post(memory_sleep))
        .route("/v1/memory/maintenance", post(memory_maintenance))
        .route("/v1/memory/ann/compact", post(memory_ann_compact))
        .route("/v1/memory/blocks", get(memory_list_blocks).put(memory_set_block))
        .route("/v1/memory/ingest/batch", post(memory_ingest_batch))
        .route("/v1/memory/episodes/batch", post(memory_ingest_batch))
        .route("/v1/memory/withdraw", post(memory_withdraw_source))
        .route("/v1/memory/graph", get(memory_graph))
        .route("/v1/memory/scenes/rebuild", post(memory_scenes_rebuild))
        .route("/v1/memory/scenes", get(memory_scenes_list))
        .route("/v1/memory/foresight", get(memory_foresight_list).post(memory_foresight_add))
        .route("/v1/memory/foresight/expire", post(memory_foresight_expire))
        .route("/v1/memory/foresight/{id}/resolve", post(memory_foresight_resolve))
        .route("/v1/memory/trajectories", get(memory_trajectories_list).post(memory_trajectories_record))
        .route("/v1/folio", get(folio_api))
        .route("/v1/context/compile", post(context_compile))
        .route("/v1/ledger/verify", get(ledger_verify))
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

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

pub fn serve(config: Config) -> anyhow::Result<()> {
    config.validate()?;
    // Do not advertise readiness until the store can open and migrations have committed.
    // A bad schema or failed recovery must fail startup, not the first agent request.
    drop(MemoryStore::open(&config.state_root)?);
    let state_root = config.state_root.clone();
    let address = config.bind;
    let connections = Arc::new(Semaphore::new(config.max_http_connections));
    let header_timeout = Duration::from_secs(config.http_request_timeout_secs);
    let router = router(config)?;
    let res: anyhow::Result<()> = tokio::runtime::Runtime::new()?.block_on(async move {
        let listener = tokio::net::TcpListener::bind(address).await?;
        let shutdown = shutdown_signal();
        tokio::pin!(shutdown);
        loop {
            tokio::select! {
                _ = &mut shutdown => {
                    crate::log::info("http", format_args!("shutdown signal received; checkpointing SQLite WAL"));
                    break;
                }
                accepted = accept_connection(&listener, connections.clone()) => {
                    let (stream, permit) = match accepted {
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
            }
        }
        Ok(())
    });
    if let Err(err) = MemoryStore::close_and_checkpoint_pool(&state_root) {
        crate::log::warn("http", format_args!("shutdown WAL checkpoint warning: {err}"));
    }
    res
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

    #[test]
    fn managed_withdraw_nonce_header_checks() {
        use axum::http::{HeaderMap, HeaderValue};

        let empty = HeaderMap::new();
        assert!(check_managed_withdraw_nonce(&empty, None));
        assert!(check_managed_withdraw_nonce(&empty, Some("")));
        assert!(!check_managed_withdraw_nonce(&empty, Some("secret-nonce-1")));

        let mut wrong = HeaderMap::new();
        wrong.insert("x-thaladex-withdraw-nonce", HeaderValue::from_static("wrong-nonce-12"));
        assert!(!check_managed_withdraw_nonce(&wrong, Some("secret-nonce-1")));

        let mut short = HeaderMap::new();
        short.insert("x-thaladex-withdraw-nonce", HeaderValue::from_static("short"));
        assert!(!check_managed_withdraw_nonce(&short, Some("secret-nonce-1")));

        let mut dup = HeaderMap::new();
        dup.append("x-thaladex-withdraw-nonce", HeaderValue::from_static("secret-nonce-1"));
        dup.append("x-thaladex-withdraw-nonce", HeaderValue::from_static("secret-nonce-1"));
        assert!(!check_managed_withdraw_nonce(&dup, Some("secret-nonce-1")));

        let mut non_ascii = HeaderMap::new();
        non_ascii.insert(
            "x-thaladex-withdraw-nonce",
            HeaderValue::from_bytes(b"secret-\xFF").unwrap(),
        );
        assert!(!check_managed_withdraw_nonce(&non_ascii, Some("secret-nonce-1")));

        let mut valid = HeaderMap::new();
        valid.insert("X-Thaladex-Withdraw-Nonce", HeaderValue::from_static("secret-nonce-1"));
        assert!(check_managed_withdraw_nonce(&valid, Some("secret-nonce-1")));
    }

    #[tokio::test]
    async fn managed_withdraw_nonce_enforced_over_http() {
        let tmp = tempfile::tempdir().unwrap();
        let vault_root = tmp.path().join("vault");
        let state_root = tmp.path().join("state");
        std::fs::create_dir_all(&vault_root).unwrap();
        std::fs::create_dir_all(&state_root).unwrap();

        let cfg = Config {
            vault_root,
            state_root: state_root.clone(),
            bind: "127.0.0.1:0".parse().unwrap(),
            ..Default::default()
        };

        let ingest_req: BatchIngestRequest = serde_json::from_value(json!({
            "episodes": [
                {
                    "corpus": "task",
                    "layer": "agent_memory",
                    "title": "ep-nonce-unmanaged",
                    "content": "unmanaged nonce test payload",
                    "source": "shell",
                    "producer_id": "context_proxy",
                    "event_id": "ev-nonce-unmanaged",
                    "chunk_pos": 0,
                    "event_order": 0,
                    "role": "user"
                },
                {
                    "corpus": "task",
                    "layer": "agent_memory",
                    "title": "ep-nonce-managed",
                    "content": "managed nonce test payload",
                    "source": "shell",
                    "producer_id": "context_proxy",
                    "event_id": "ev-nonce-managed",
                    "chunk_pos": 0,
                    "event_order": 1,
                    "role": "user"
                }
            ]
        }))
        .unwrap();
        {
            let store = MemoryStore::open(&state_root).unwrap();
            store.ingest_batch(&ingest_req, None, &cfg.model).unwrap();
        }

        // 1. Standalone router (env unset): succeeds without header.
        let app_unmanaged = router(cfg.clone()).unwrap();
        let listener1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr1 = listener1.local_addr().unwrap();
        let srv1 = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener1.accept().await else {
                    break;
                };
                let svc = TowerToHyperService::new(app_unmanaged.clone());
                tokio::spawn(async move {
                    let _ = http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), svc)
                        .await;
                });
            }
        });

        let client = reqwest::Client::new();
        let resp_unset = client
            .post(format!("http://{addr1}/v1/memory/withdraw"))
            .json(&json!({
                "producer_id": "context_proxy",
                "event_id": "ev-nonce-unmanaged",
                "layer": "agent_memory",
                "corpus": "task"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_unset.status(), reqwest::StatusCode::OK);
        srv1.abort();

        // 2. Managed nonce active: missing -> 403, wrong -> 403, valid -> 200.
        let nonce = "a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let limits = Limits {
            payload_body_limit: cfg.payload_body_limit(),
            semaphore: Arc::new(Semaphore::new(cfg.max_concurrent_http_requests)),
            timeout: Duration::from_secs(cfg.http_request_timeout_secs),
        };
        let app_managed = Router::new()
            .route(
                "/v1/memory/withdraw",
                post(
                    move |State(c): State<Shared>, Extension(p): Extension<WorkPermit>, req: Request| async move {
                        memory_withdraw_source_with_nonce(c, p, Some(nonce), req).await
                    },
                ),
            )
            .route("/v1/memory/episodes/status", get(memory_episode_status))
            .layer(axum::middleware::from_fn_with_state(limits, limited))
            .with_state(Arc::new(cfg));

        let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let srv2 = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener2.accept().await else {
                    break;
                };
                let svc = TowerToHyperService::new(app_managed.clone());
                tokio::spawn(async move {
                    let _ = http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), svc)
                        .await;
                });
            }
        });

        let managed_url = format!("http://{addr2}/v1/memory/withdraw");
        let managed_body = json!({
            "producer_id": "context_proxy",
            "event_id": "ev-nonce-managed",
            "layer": "agent_memory",
            "corpus": "task"
        });

        let resp_missing = client.post(&managed_url).json(&managed_body).send().await.unwrap();
        assert_eq!(resp_missing.status(), reqwest::StatusCode::FORBIDDEN);
        let missing_json: Value = resp_missing.json().await.unwrap();
        assert_eq!(missing_json["error"], "Unable to complete request");

        let resp_wrong = client
            .post(&managed_url)
            .header("X-Thaladex-Withdraw-Nonce", "wrong-nonce-value")
            .json(&managed_body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp_wrong.status(), reqwest::StatusCode::FORBIDDEN);

        let status_before: Value = client
            .get(format!(
                "http://{addr2}/v1/memory/episodes/status?corpus=task&layer=agent_memory&title_prefix=ep-nonce-managed"
            ))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status_before["status"], "active");

        let resp_valid = client
            .post(&managed_url)
            .header("X-Thaladex-Withdraw-Nonce", nonce)
            .json(&managed_body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp_valid.status(), reqwest::StatusCode::OK);

        let status_after: Value = client
            .get(format!(
                "http://{addr2}/v1/memory/episodes/status?corpus=task&layer=agent_memory&title_prefix=ep-nonce-managed"
            ))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status_after["status"], "withdrawn");

        srv2.abort();
    }
}
