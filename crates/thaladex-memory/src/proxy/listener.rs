use super::{
    session::{ProxySessionState, Scope, offload_oversized_tool_output},
    upstream::UpstreamClient,
};
use crate::{
    compiler::{self, CompileRequest},
    config::{Config, ProxyConfig},
    index,
    memory::{self, MemoryStore, is_redaction_blocked},
    redaction,
};
use anyhow::Context;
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
use sha2::{Digest, Sha256};
use std::sync::atomic::Ordering;
use std::{sync::Arc, time::Duration};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const BODY_LIMIT: usize = 1_048_576;
const PROXY_VERSION: &str = env!("CARGO_PKG_VERSION");

type SharedConfig = Arc<Config>;
#[derive(Clone)]
struct AppState {
    started: std::time::Instant,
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
    host_only.eq_ignore_ascii_case("localhost") || host_only == "127.0.0.1" || host_only == "::1"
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
        "uptime": state.started.elapsed().as_secs(),
        "version": PROXY_VERSION,
        "mode": "native-rust-proxy",
    }))
}

async fn proxy_status(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(code) = validate_loopback_headers(&headers)
        .and_then(|_| check_bearer_auth(&headers, state.proxy.auth_token.as_deref()))
    {
        return generic_error(code);
    }
    Json(json!({
        "ok": true,
        "uptime": state.started.elapsed().as_secs(),
        "version": PROXY_VERSION,
        "mode": "native-rust-proxy",
        "tombstone_epoch": state.session.tombstone_epoch(),
        "store_gen": state.session.store_gen(),
    }))
    .into_response()
}

async fn models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(code) = validate_loopback_headers(&headers)
        .and_then(|_| check_bearer_auth(&headers, state.proxy.auth_token.as_deref()))
    {
        return generic_error(code);
    }
    state
        .upstream
        .models(&headers)
        .await
        .unwrap_or_else(|(code, _)| generic_error(code))
}

async fn memory_withdraw(State(state): State<AppState>, request: Request) -> Response {
    let auth_err = check_bearer_auth(request.headers(), state.proxy.auth_token.as_deref());
    if auth_err.is_err() {
        return proxy_json_error(
            StatusCode::UNAUTHORIZED,
            json!({"error":{"message":"Valid bearer token required","code":"unauthorized","type":"auth_error"}}),
        );
    }
    let body_result = read_bounded_json_body(request).await;
    let (headers, bytes) = match body_result {
        Ok(v) => v,
        Err(code) => return generic_error(code),
    };
    let mut req: WithdrawSourceRequest = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return generic_error(StatusCode::BAD_REQUEST),
    };
    if [
        "x-thaladex-layer",
        "x-thaladex-corpus",
        "x-thaladex-session",
    ]
    .iter()
    .any(|k| headers.contains_key(*k))
    {
        let Ok(scope) = request_scope(&headers, req.layer.as_deref(), req.corpus.as_deref()) else {
            return generic_error(StatusCode::BAD_REQUEST);
        };
        req.layer = Some(scope.layer);
        req.corpus = Some(scope.corpus);
    }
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
    scope: &Scope,
    epoch: u64,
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
            anyhow::ensure!(
                session.tombstone_epoch() == epoch,
                "withdrawn before offload"
            );
            offload_oversized_tool_output(
                store,
                content,
                config.oversized_payload_bytes,
                &scope.layer,
                &scope.corpus,
                "Chat tool output",
            )
        })?;
        session.refresh_store_gen();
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

fn request_scope(
    headers: &HeaderMap,
    layer: Option<&str>,
    corpus: Option<&str>,
) -> anyhow::Result<Scope> {
    let label = |key: &str, body: Option<&str>, default: &str| -> anyhow::Result<String> {
        let mut values = headers.get_all(key).iter();
        let header = values.next().map(|v| v.to_str()).transpose()?;
        anyhow::ensure!(
            values.next().is_none() && (header.is_none() || body.is_none() || header == body),
            "ambiguous scope"
        );
        let value = header.or(body).unwrap_or(default);
        memory::validate_label(value, key)?;
        redaction::check_secrets(value)?;
        Ok(value.to_owned())
    };
    let layer = label("x-thaladex-layer", layer, "agent_memory")?;
    let mut corpus = label("x-thaladex-corpus", corpus, "task")?;
    anyhow::ensure!(!corpus.starts_with("session."), "reserved corpus");
    if headers.contains_key("x-thaladex-session") {
        let id = label("x-thaladex-session", None, "")?;
        corpus = format!("session.{:x}", Sha256::digest(format!("{corpus}\0{id}")));
    }
    Ok(Scope { layer, corpus })
}

fn reader_request(
    payload: &mut Value,
    cfg: &Config,
    proxy: &ProxyConfig,
) -> anyhow::Result<CompileRequest> {
    use crate::reader_state::EffectiveThinking::{Off, On, Unknown};
    let defaults = cfg.proxy_reader.clone().unwrap_or_default();
    let fields = payload.as_object_mut().context("expected object")?;
    let mut take_string = |key: &str| {
        fields
            .remove(key)
            .map(serde_json::from_value::<String>)
            .transpose()
    };
    let reader_profile = take_string("reader_profile")?.or(defaults.reader_profile);
    let reader_model = take_string("reader_model")?
        .or(defaults.reader_model)
        .or_else(|| fields.get("model")?.as_str().map(str::to_owned));
    let mut thinking = defaults.thinking;
    let top = fields.remove("thinking");
    let template = fields.get("chat_template_kwargs");
    let flag = template.and_then(|v| v.get("enable_thinking"));
    for value in [top.as_ref(), flag].into_iter().flatten() {
        let next = match value {
            Value::Null => continue,
            Value::Bool(true) => On,
            Value::Bool(false) => Off,
            v => serde_json::from_value(v.clone())?,
        };
        anyhow::ensure!(
            thinking.is_none_or(|t| t == Unknown || next == Unknown || t == next),
            "conflicting thinking"
        );
        if thinking.is_none() || next != Unknown {
            thinking = Some(next);
        }
    }
    if let Some(t @ (On | Off)) = thinking {
        fields
            .entry("chat_template_kwargs")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .context("expected template object")?
            .insert("enable_thinking".into(), json!(t == On));
    }
    let mut reserve = 0;
    for key in ["max_tokens", "max_completion_tokens"] {
        if let Some(v) = fields.get(key).filter(|v| !v.is_null()) {
            reserve = reserve.max(serde_json::from_value::<usize>(v.clone())?);
        }
    }
    Ok(CompileRequest {
        reader_profile,
        reader_model,
        thinking,
        context_window_tokens: Some(proxy.ctx_size),
        generation_reserve: Some(reserve),
        reserved_output_tokens: Some(reserve),
        adaptive_budget: true,
        evidence_budget_ceiling: Some(proxy.compile_budget),
        ..Default::default()
    })
}

fn archive_history(
    session: &ProxySessionState,
    scope: &Scope,
    history: &[Value],
    epoch: u64,
) -> anyhow::Result<()> {
    let mut episodes = Vec::new();
    for (i, msg) in history.iter().enumerate() {
        let Some(role @ ("assistant" | "tool" | "user")) = msg["role"].as_str() else {
            continue;
        };
        let text = message_text(msg);
        if text.trim().is_empty() {
            continue;
        }
        let event = Sha256::digest(format!(
            "{}\0{}\0{i}\0{role}\0{text}",
            scope.layer, scope.corpus
        ));
        scope.append_chunks(
            &mut episodes,
            role,
            "Conversation history",
            &format!("history-{event:x}"),
            &text,
        );
    }
    if !episodes.is_empty() {
        session.with_store(|store| {
            anyhow::ensure!(
                session.tombstone_epoch() == epoch,
                "withdrawn during preparation"
            );
            store.ingest_batch(
                &memory::BatchIngestRequest {
                    episodes,
                    facts: vec![],
                },
                None,
                "",
            )?;
            Ok(())
        })?;
        session.refresh_store_gen();
    }
    Ok(())
}

fn prepare_chat(
    session: &ProxySessionState,
    cfg: &Config,
    proxy: &ProxyConfig,
    scope: Scope,
    mut payload: Value,
    mut compile_req: CompileRequest,
    epoch: u64,
) -> anyhow::Result<Value> {
    let reader = compile_req.resolve_reader_state()?;
    offload_oversized_chat_tool_messages(session, cfg, &scope, epoch, &mut payload)?;
    let messages = payload["messages"].as_array().context("missing messages")?;
    let available = reader
        .available_memory_budget
        .saturating_sub(proxy.tool_and_template_overhead);
    let estimate = estimate_messages_tokens(messages);
    if estimate <= available.min(proxy.compile_budget) || messages.len() <= proxy.tail_msgs {
        anyhow::ensure!(estimate <= available, "prompt exceeds context");
        session.chat_passthrough.fetch_add(1, Ordering::Relaxed);
        return Ok(payload);
    }
    let query = last_user_query(messages).context("missing query")?;
    let mut split = messages.len() - proxy.tail_msgs;
    // Keep tool results paired with the assistant call.
    while split > 0 && messages[split]["role"] == "tool" {
        split -= 1;
    }
    let (history, tail) = messages.split_at(split);
    let mut retained: Vec<_> = history
        .iter()
        .filter(|m| matches!(m["role"].as_str(), Some("system" | "developer")))
        .cloned()
        .collect();
    let insertion = retained.len();
    if last_user_query(tail).is_none() {
        retained.push(json!({"role":"user","content":query}));
    }
    retained.extend_from_slice(tail);
    let wrapper = |text: &str| {
        let content = format!(
            "## Relevant Earlier Workspace Memory (Thaladex Compiled)\n{text}\n\nProceed using this memory and the recent turns below."
        );
        json!({"role":"system","content":content})
    };
    let used = estimate_messages_tokens(&retained).saturating_add(compiler::estimate_tokens(
        wrapper("")["content"].as_str().unwrap(),
    ));
    let budget = available.saturating_sub(used).min(proxy.compile_budget);
    anyhow::ensure!(budget > 0, "no evidence budget");
    compile_req.query = query;
    compile_req.layer = Some(scope.layer.clone());
    compile_req.corpus = Some(scope.corpus.clone());
    compile_req.include_core_blocks = false;
    compile_req.token_budget = budget;
    compile_req.used_prompt_tokens = Some(used + proxy.tool_and_template_overhead);
    compile_req.max_reader_tokens = Some(budget + reader.total_generation_allowance);
    archive_history(session, &scope, history, epoch)?;
    // The compiler checks a store-wide generation even for scoped reads.
    // Retry only the read, never replay ingestion or hold a lock across compilation.
    let mut retries = 0;
    let resp = loop {
        anyhow::ensure!(
            session.tombstone_epoch() == epoch,
            "withdrawn during compilation"
        );
        match compiler::compile_context_with_build(cfg, &compile_req, index::try_build) {
            Err(err) if err.to_string() == "memory changed during compilation; retry" => {
                if retries == 8 {
                    return Err(index::BuildBusy.into());
                }
                retries += 1;
                std::thread::sleep(Duration::from_millis(retries * 2));
            }
            result => break result?,
        }
    };
    retained.insert(insertion, wrapper(&resp.compiled_text));
    anyhow::ensure!(
        estimate_messages_tokens(&retained) <= available,
        "compiled prompt exceeds context"
    );
    payload["messages"] = Value::Array(retained);
    session.chat_compiled.fetch_add(1, Ordering::Relaxed);
    Ok(payload)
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
    let Ok(scope) = request_scope(&headers, None, None) else {
        return generic_error(StatusCode::BAD_REQUEST);
    };
    let Ok(compile_req) = reader_request(&mut payload, &state.config, &state.proxy) else {
        return generic_error(StatusCode::BAD_REQUEST);
    };

    let request_id = state.session.chat_requests.fetch_add(1, Ordering::Relaxed);
    let preflight = state.session.preflight(request_id, scope.clone());
    let epoch = preflight.epoch;
    let Ok(permit) = state.compile_slots.clone().acquire_owned().await else {
        return generic_error(StatusCode::SERVICE_UNAVAILABLE);
    };
    let session = state.session.clone();
    let proxy = state.proxy.clone();
    let cfg = state.config.clone();
    let prepared = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
        let _permit = permit;
        prepare_chat(&session, &cfg, &proxy, scope, payload, compile_req, epoch)
    })
    .await;
    let payload = match prepared {
        Ok(Ok(payload)) if epoch == state.session.tombstone_epoch() => payload,
        Ok(Ok(_)) => return generic_error(StatusCode::CONFLICT),
        Ok(Err(err)) if err.is::<index::BuildBusy>() => {
            return generic_error(StatusCode::SERVICE_UNAVAILABLE);
        }
        Ok(Err(_)) => return generic_error(StatusCode::BAD_REQUEST),
        Err(_) => return generic_error(StatusCode::INTERNAL_SERVER_ERROR),
    };
    // Raw input may contain duplicate fields discarded before secret checks.
    let forward_body = match serde_json::to_vec(&payload) {
        Ok(body) => body,
        Err(_) => return generic_error(StatusCode::INTERNAL_SERVER_ERROR),
    };

    match state
        .upstream
        .forward_with_capture(&headers, &forward_body, Some(preflight))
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
        started: std::time::Instant::now(),
        config: Arc::new(config),
        proxy,
        session,
        upstream,
        compile_slots,
    };
    Ok(Router::new()
        .route("/health", get(health))
        .route("/v1/proxy/status", get(proxy_status))
        .route("/v1/models", get(models))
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
        crate::log::warn(
            "proxy",
            format_args!("shutdown WAL checkpoint warning: {err}"),
        );
    }
    Ok(())
}
