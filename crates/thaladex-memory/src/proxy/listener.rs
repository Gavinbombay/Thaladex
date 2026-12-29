use super::{
    session::{ProxySessionState, offload_oversized_tool_output},
    upstream::UpstreamClient,
};
use crate::{
    compiler::{self, CompileRequest},
    config::{Config, ProxyConfig},
    index,
    memory::{self, is_redaction_blocked, MemoryStore},
    reader_state::resolve_reader_state,
    redaction,
};
use axum::{
    Json, Router,
    body::to_bytes,
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header},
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
const PROXY_VERSION: &str = env!("CARGO_PKG_VERSION");

type SharedConfig = Arc<Config>;
#[derive(Clone)]
struct AppState {
    config: SharedConfig,
    proxy: ProxyConfig,
    session: Arc<ProxySessionState>,
    upstream: Arc<UpstreamClient>,
    compile_slots: Arc<Semaphore>,
}

fn proxy_json_error(status: StatusCode, body: Value) -> Response {
    (status, Json(body)).into_response()
}

fn generic_error(status: StatusCode) -> Response {
    proxy_json_error(
        status,
        json!({"error":{"message":"Unable to complete request","type":"invalid_request_error"}}),
    )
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

fn check_bearer_auth(headers: &HeaderMap, expected: Option<&str>) -> Result<(), StatusCode> {
    let Some(token) = expected.filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let Some(rest) = auth.strip_prefix("Bearer ") else {
        return Err(StatusCode::UNAUTHORIZED);
    };
    if !constant_time_eq(rest.trim().as_bytes(), token.as_bytes()) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    Ok(())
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

fn validate_loopback_headers(headers: &HeaderMap) -> Result<(), StatusCode> {
    if let Some(host_val) = headers.get(header::HOST) {
        let host_str = host_val.to_str().map_err(|_| StatusCode::FORBIDDEN)?;
        if !is_loopback_host_str(host_str) {
            return Err(StatusCode::FORBIDDEN);
        }
    }
    if let Some(sfs_val) = headers.get("sec-fetch-site") {
        let sfs = sfs_val.to_str().map_err(|_| StatusCode::FORBIDDEN)?;
        if sfs.trim().eq_ignore_ascii_case("cross-site") {
            return Err(StatusCode::FORBIDDEN);
        }
    }
    if let Some(origin_val) = headers.get(header::ORIGIN) {
        let origin = origin_val.to_str().map_err(|_| StatusCode::FORBIDDEN)?;
        if !is_loopback_origin_str(origin) {
            return Err(StatusCode::FORBIDDEN);
        }
    }
    Ok(())
}

fn has_json_content_type(headers: &HeaderMap) -> bool {
    let Some(ct_val) = headers.get(header::CONTENT_TYPE) else {
        return false;
    };
    let Ok(ct_str) = ct_val.to_str() else {
        return false;
    };
    let media_type = ct_str.split(';').next().unwrap_or("").trim();
    media_type.eq_ignore_ascii_case("application/json")
}

async fn read_bounded_json_body(request: Request) -> Result<(HeaderMap, Vec<u8>), StatusCode> {
    let (parts, body) = request.into_parts();
    validate_loopback_headers(&parts.headers)?;
    let bytes = to_bytes(body, BODY_LIMIT)
        .await
        .map_err(|_| StatusCode::PAYLOAD_TOO_LARGE)?;
    if !bytes.is_empty() && !has_json_content_type(&parts.headers) {
        return Err(StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }
    Ok((parts.headers, bytes.to_vec()))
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

async fn health(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "ok": true,
        "version": PROXY_VERSION,
        "mode": "native-rust-proxy",
        "tombstone_epoch": state.session.tombstone_epoch(),
        "store_gen": state.session.store_gen(),
    }))
}

async fn memory_withdraw(State(state): State<AppState>, request: Request) -> Response {
    let auth_err = check_bearer_auth(
        request.headers(),
        state.proxy.auth_token.as_deref(),
    );
    if auth_err.is_err() {
        return proxy_json_error(
            StatusCode::UNAUTHORIZED,
            json!({"error":{"message":"Valid bearer token required","code":"unauthorized","type":"auth_error"}}),
        );
    }
    let body_result = read_bounded_json_body(request).await;
    let (_headers, bytes) = match body_result {
        Ok(v) => v,
        Err(code) => return generic_error(code),
    };
    let req: WithdrawSourceRequest = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return generic_error(StatusCode::BAD_REQUEST),
    };
    let session = state.session.clone();
    let report = match tokio::task::spawn_blocking(move || {
        session.with_withdrawal(|store| {
            store.withdraw_source_scoped(
                req.source_ref.as_deref(),
                req.producer_id.as_deref(),
                req.event_id.as_deref(),
                req.reason.as_deref(),
                req.layer.as_deref(),
                req.corpus.as_deref(),
            )
        })
    })
    .await
    {
        Ok(Ok(report)) => report,
        Ok(Err(err)) => {
            return generic_error(classify_store_error(&err));
        }
        _ => return generic_error(StatusCode::INTERNAL_SERVER_ERROR),
    };
    Json(report).into_response()
}

fn classify_store_error(err: &anyhow::Error) -> StatusCode {
    if err.is::<index::BuildBusy>() {
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    if memory::is_version_conflict(err).is_some() {
        return StatusCode::CONFLICT;
    }
    if is_redaction_blocked(err).is_some() {
        return StatusCode::BAD_REQUEST;
    }
    StatusCode::INTERNAL_SERVER_ERROR
}

fn message_text(msg: &Value) -> String {
    if let Some(s) = msg.get("content").and_then(Value::as_str) {
        return s.to_string();
    }
    if let Some(parts) = msg.get("content").and_then(Value::as_array) {
        let mut out = String::new();
        for part in parts {
            if let Some(t) = part.get("text").and_then(Value::as_str) {
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

fn estimate_messages_tokens(messages: &[Value]) -> usize {
    messages
        .iter()
        .map(|m| compiler::estimate_tokens(&message_text(m)))
        .sum()
}

fn check_json_secrets(value: &Value) -> Result<(), redaction::RedactionBlocked> {
    match value {
        Value::String(text) => redaction::check_secrets(text)?,
        Value::Array(items) => {
            for item in items {
                check_json_secrets(item)?;
            }
        }
        Value::Object(fields) => {
            for (name, field) in fields {
                redaction::check_secrets(name)?;
                check_json_secrets(field)?;
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
    Ok(())
}

fn check_messages_joined_content_secrets(
    messages: &[Value],
) -> Result<(), redaction::RedactionBlocked> {
    for msg in messages {
        if msg.get("content").is_some_and(Value::is_array) {
            redaction::check_secrets(&message_text(msg))?;
        }
    }
    Ok(())
}

fn offload_oversized_chat_tool_messages(
    session: &ProxySessionState,
    config: &Config,
    payload: &mut Value,
) -> Result<(), anyhow::Error> {
    let Some(messages) = payload.get_mut("messages").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "assistant" && role != "tool" {
            continue;
        }
        let Some(content) = msg.get("content").and_then(Value::as_str) else {
            continue;
        };
        if content.len() < config.oversized_payload_bytes {
            continue;
        }
        let replacement = session.with_store(|store| {
            offload_oversized_tool_output(
                store,
                content,
                config.oversized_payload_bytes,
                "agent_memory",
                "task",
                "Chat tool output",
            )
        })?;
        msg["content"] = Value::String(replacement);
    }
    Ok(())
}

fn last_user_query(messages: &[Value]) -> Option<String> {
    for msg in messages.iter().rev() {
        if msg.get("role").and_then(Value::as_str) == Some("user") {
            let t = message_text(msg);
            if !t.trim().is_empty() {
                return Some(t);
            }
        }
    }
    None
}

fn select_tail(messages: &[Value], tail_msgs: usize) -> Vec<Value> {
    if messages.len() <= tail_msgs {
        return messages.to_vec();
    }
    messages[messages.len() - tail_msgs..].to_vec()
}

fn should_compile_messages(
    messages: &[Value],
    est_tokens: usize,
    resolved: &crate::reader_state::ResolvedReaderState,
    proxy: &ProxyConfig,
) -> bool {
    if messages.len() <= 1 + proxy.tail_msgs {
        return false;
    }
    if est_tokens > resolved.available_memory_budget {
        return true;
    }
    est_tokens > proxy.compile_budget
}

fn inject_compiled_messages(
    compiled_text: &str,
    query: &str,
    tail: Vec<Value>,
) -> Vec<Value> {
    let system = json!({
        "role": "system",
        "content": format!(
            "## Relevant Earlier Workspace Memory (Thaladex Compiled)\n{compiled_text}\n\nProceed using this memory and the recent turns below."
        ),
    });
    let mut out = vec![system];
    if !query.is_empty() {
        out.push(json!({"role": "user", "content": query}));
    }
    out.extend(tail);
    out
}

async fn chat_completions(State(state): State<AppState>, request: Request) -> Response {
    if let Err(code) = check_bearer_auth(request.headers(), state.proxy.auth_token.as_deref()) {
        return proxy_json_error(
            code,
            json!({"error":{"message":"Valid bearer token required","code":"unauthorized","type":"auth_error"}}),
        );
    }
    let (headers, raw_body) = match read_bounded_json_body(request).await {
        Ok(v) => v,
        Err(code) => return generic_error(code),
    };
    let mut payload: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(_) => return generic_error(StatusCode::BAD_REQUEST),
    };
    if payload
        .get("messages")
        .and_then(Value::as_array)
        .is_none_or(|m| m.is_empty())
    {
        return generic_error(StatusCode::BAD_REQUEST);
    }

    if let Err(blocked) = check_json_secrets(&payload) {
        return proxy_json_error(
            StatusCode::BAD_REQUEST,
            json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule}),
        );
    }
    if let Some(messages) = payload.get("messages").and_then(Value::as_array)
        && let Err(blocked) = check_messages_joined_content_secrets(messages)
    {
        return proxy_json_error(
            StatusCode::BAD_REQUEST,
            json!({"error":"REDACTION_BLOCKED","code":"REDACTION_BLOCKED","rule":blocked.rule}),
        );
    }
    if let Err(err) =
        offload_oversized_chat_tool_messages(&state.session, &state.config, &mut payload)
    {
        crate::log::warn("proxy", format_args!("oversized message offload failed: {err:#}"));
        return generic_error(StatusCode::BAD_REQUEST);
    }
    let messages = payload
        .get("messages")
        .and_then(Value::as_array)
        .expect("messages validated");

    let request_id = state
        .session
        .chat_requests
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    // Snapshot before compilation so a withdrawal during retrieval also invalidates capture.
    let preflight = (payload.get("stream").and_then(Value::as_bool) == Some(true))
        .then(|| state.session.preflight(request_id));

    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let max_tokens = payload.get("max_tokens").and_then(Value::as_u64).map(|v| v as usize);
    let reader_profile = payload
        .get("reader_profile")
        .and_then(Value::as_str)
        .map(str::to_string);
    let reader_model = payload
        .get("reader_model")
        .and_then(Value::as_str)
        .or(Some(model.as_str()))
        .map(str::to_string);

    let resolved_reader = match resolve_reader_state(
        reader_profile.as_deref(),
        reader_model.as_deref(),
        None,
        None,
        None,
        None,
        max_tokens,
        state.proxy.ctx_size,
        state.proxy.tool_and_template_overhead,
        false,
    ) {
        Ok(r) => r,
        Err(_) => return generic_error(StatusCode::BAD_REQUEST),
    };

    let est_tokens = estimate_messages_tokens(messages);
    let do_compile = should_compile_messages(messages, est_tokens, &resolved_reader, &state.proxy);

    if do_compile {
        let Some(query) = last_user_query(messages) else {
            return generic_error(StatusCode::BAD_REQUEST);
        };
        let query_for_compile = query.clone();
        let tail = select_tail(messages, state.proxy.tail_msgs);
        let cfg = state.config.clone();
        let proxy_cfg = state.proxy.clone();
        let compile_budget = proxy_cfg
            .compile_budget
            .min(resolved_reader.available_memory_budget.max(256));
        let permit: OwnedSemaphorePermit =
            match state.compile_slots.clone().acquire_owned().await {
                Ok(p) => p,
                Err(_) => return generic_error(StatusCode::SERVICE_UNAVAILABLE),
            };
        let compile_out = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let compile_req = CompileRequest {
                query: query_for_compile,
                token_budget: compile_budget,
                reader_profile: reader_profile.clone(),
                reader_model: reader_model.clone(),
                ..CompileRequest::default()
            };
            let resp =
                compiler::compile_context_with_build(&cfg, &compile_req, index::try_build)?;
            Ok::<_, anyhow::Error>((resp.compiled_text, tail))
        })
        .await;
        match compile_out {
            Ok(Ok((compiled_text, tail))) => {
                state
                    .session
                    .chat_compiled
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let new_messages = inject_compiled_messages(&compiled_text, &query, tail);
                payload["messages"] = Value::Array(new_messages);
            }
            Ok(Err(err)) if err.is::<index::BuildBusy>() => {
                return generic_error(StatusCode::SERVICE_UNAVAILABLE);
            }
            Ok(Err(_)) => return generic_error(StatusCode::BAD_REQUEST),
            _ => return generic_error(StatusCode::INTERNAL_SERVER_ERROR),
        }
    } else {
        state
            .session
            .chat_passthrough
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    // Raw input may contain duplicate fields discarded before secret checks.
    let forward_body = match serde_json::to_vec(&payload) {
        Ok(body) => body,
        Err(_) => return generic_error(StatusCode::INTERNAL_SERVER_ERROR),
    };

    match state
        .upstream
        .forward_with_capture(&headers, &forward_body, preflight)
        .await
    {
        Ok(resp) => resp,
        Err((status, msg)) => proxy_json_error(status, json!({"error":{"message":msg}})),
    }
}

pub fn router(
    config: Config,
    proxy: ProxyConfig,
    session: Arc<ProxySessionState>,
    upstream: Arc<UpstreamClient>,
) -> anyhow::Result<Router> {
    config.validate()?;
    proxy.validate(&config)?;
    let compile_slots = Arc::new(Semaphore::new(config.max_concurrent_http_requests));
    let state = AppState {
        config: Arc::new(config),
        proxy,
        session,
        upstream,
        compile_slots,
    };
    Ok(Router::new()
        .route("/health", get(health))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/memory/withdraw", post(memory_withdraw))
        .route("/v1/memory/withdraw_source", post(memory_withdraw))
        .fallback(|| async { generic_error(StatusCode::NOT_FOUND) })
        .with_state(state))
}

async fn accept_connection(
    listener: &tokio::net::TcpListener,
    connections: Arc<Semaphore>,
) -> anyhow::Result<(tokio::net::TcpStream, OwnedSemaphorePermit)> {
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
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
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

pub fn run_listener(
    config: Config,
    proxy: ProxyConfig,
    session: Arc<ProxySessionState>,
    upstream: Arc<UpstreamClient>,
) -> anyhow::Result<()> {
    let address = config.bind;
    let connections = Arc::new(Semaphore::new(config.max_http_connections));
    let header_timeout = Duration::from_secs(config.http_request_timeout_secs);
    let router = router(config.clone(), proxy, session.clone(), upstream)?;
    let state_root = config.state_root.clone();
    tokio::runtime::Runtime::new()?.block_on(async move {
        let listener = tokio::net::TcpListener::bind(address).await?;
        let shutdown = shutdown_signal();
        tokio::pin!(shutdown);
        loop {
            tokio::select! {
                _ = &mut shutdown => break,
                accepted = accept_connection(&listener, connections.clone()) => {
                    let (stream, permit) = match accepted {
                        Ok(c) => c,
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
        Ok::<(), anyhow::Error>(())
    })?;
    if let Err(err) = MemoryStore::close_and_checkpoint_pool(&state_root) {
        crate::log::warn("proxy", format_args!("shutdown WAL checkpoint warning: {err}"));
    }
    Ok(())
}
