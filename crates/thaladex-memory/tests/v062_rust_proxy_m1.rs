use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    net::TcpListener,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use tempfile::tempdir;
use thaladex_memory::{
    config::{Config, ProxyConfig},
    index,
    memory::{BatchEpisodeInput, BatchIngestRequest, MemoryStore},
    proxy::ProxySession,
    proxy::upstream::UpstreamClient,
};

fn test_config(root: &Path, upstream_port: u16) -> Config {
    let vault = root.join("vault");
    let state = root.join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        llm_endpoint: Some(format!(
            "http://127.0.0.1:{upstream_port}/v1/chat/completions"
        )),
        bind: "127.0.0.1:0".parse().unwrap(),
        compile_cache_entries: Some(32),
        proxy: Some(ProxyConfig {
            ctx_size: 4096,
            compile_budget: 800,
            tail_msgs: 2,
            tool_and_template_overhead: 200,
            upstream_url: None,
            auth_token: None,
        }),
        ..Default::default()
    }
}

fn start_mock_upstream(
    sleep_ms: u64,
    capture: Arc<AtomicU64>,
) -> (thread::JoinHandle<()>, u16, Arc<AtomicBool>) {
    let seen = Arc::new(AtomicBool::new(false));
    let seen_flag = seen.clone();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = vec![0u8; 8192];
                let _ = stream.read(&mut buf);
                capture.fetch_add(1, Ordering::Relaxed);
                seen_flag.store(true, Ordering::Relaxed);
                if sleep_ms > 0 {
                    thread::sleep(Duration::from_millis(sleep_ms));
                }
                let body = json!({
                    "id": "mock-1",
                    "object": "chat.completion",
                    "choices": [{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9}
                });
                let payload = serde_json::to_vec(&body).unwrap();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload.len()
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.write_all(&payload);
                return;
            }
            thread::sleep(Duration::from_millis(5));
        }
    });
    (handle, port, seen)
}

fn start_proxy_server(mut cfg: Config, upstream_port: u16) -> (u16, thread::JoinHandle<()>) {
    cfg.llm_endpoint = Some(format!(
        "http://127.0.0.1:{upstream_port}/v1/chat/completions"
    ));
    cfg.bind = "127.0.0.1:0".parse().unwrap();
    index::build(&cfg).unwrap();
    let proxy_cfg = cfg.proxy.clone().unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let session = Arc::new(ProxySession::new(store).unwrap());
    let timeout = Duration::from_secs(cfg.http_request_timeout_secs);
    let upstream = Arc::new(
        UpstreamClient::new(
            &cfg,
            &format!("http://127.0.0.1:{upstream_port}/v1/chat/completions"),
            timeout,
            None,
        )
        .unwrap(),
    );
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let bind_port = probe.local_addr().unwrap().port();
    drop(probe);
    cfg.bind = format!("127.0.0.1:{bind_port}").parse().unwrap();
    let join = thread::spawn(move || {
        thaladex_memory::proxy::listener::run_listener(cfg, proxy_cfg, session, upstream).unwrap();
    });
    thread::sleep(Duration::from_millis(80));
    (bind_port, join)
}

fn http_post_json(port: u16, path: &str, body: &Value) -> (u16, Value) {
    let payload = serde_json::to_vec(body).unwrap();
    let mut stream = std::net::TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    stream.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.write_all(&payload).unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw);
    let body_start = text.find("\r\n\r\n").map(|i| i + 4).unwrap_or(0);
    let status_line = text.lines().next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .unwrap_or("0")
        .parse()
        .unwrap_or(0);
    let json_body: Value = serde_json::from_str(text[body_start..].trim()).unwrap_or(json!({}));
    (status, json_body)
}

fn http_get_json(port: u16, path: &str) -> (u16, Value) {
    let mut stream = std::net::TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw);
    let body_start = text.find("\r\n\r\n").map(|i| i + 4).unwrap_or(0);
    let status = text
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("0")
        .parse()
        .unwrap_or(0);
    let json_body: Value = serde_json::from_str(text[body_start..].trim()).unwrap_or(json!({}));
    (status, json_body)
}

#[test]
fn health_reports_native_rust_proxy_mode() {
    let dir = tempdir().unwrap();
    let capture = Arc::new(AtomicU64::new(0));
    let (_up, up_port, _) = start_mock_upstream(0, capture.clone());
    thread::sleep(Duration::from_millis(20));
    let cfg = test_config(dir.path(), up_port);
    let (px_port, _join) = start_proxy_server(cfg, up_port);
    let (status, body) = http_get_json(px_port, "/health");
    assert_eq!(status, 200);
    assert_eq!(body["mode"], "native-rust-proxy");
    assert!(body.get("tombstone_epoch").is_some());
    assert!(body.get("store_gen").is_some());
}

#[test]
fn short_chat_passthrough_without_compilation() {
    let dir = tempdir().unwrap();
    let capture = Arc::new(AtomicU64::new(0));
    let (_up, up_port, _) = start_mock_upstream(0, capture.clone());
    thread::sleep(Duration::from_millis(20));
    let cfg = test_config(dir.path(), up_port);
    let (px_port, _join) = start_proxy_server(cfg, up_port);
    let filler = "word ".repeat(400);
    let req = json!({
        "model": "mock",
        "messages": [{"role":"user","content": filler}]
    });
    let (status, body) = http_post_json(px_port, "/v1/chat/completions", &req);
    assert_eq!(status, 200);
    assert_eq!(body["choices"][0]["message"]["content"], "ok");
    assert_eq!(capture.load(Ordering::Relaxed), 1);
}

#[test]
fn oversized_prompt_triggers_compilation() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path(), 9_999);
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    store
        .ingest_batch(
            &BatchIngestRequest {
                episodes: vec![BatchEpisodeInput {
                    layer: "agent_memory".into(),
                    corpus: "task".into(),
                    title: "budget-fact".into(),
                    content: "The launch code keyword is NEBULA-17 for regression checks.".into(),
                    source: "test-suite".into(),
                    ..Default::default()
                }],
                facts: vec![],
            },
            None,
            "",
        )
        .unwrap();

    let capture = Arc::new(AtomicU64::new(0));
    let (_up, up_port, _) = start_mock_upstream(0, capture);
    thread::sleep(Duration::from_millis(20));
    let (px_port, _join) = start_proxy_server(cfg, up_port);

    let mut messages: Vec<Value> = Vec::new();
    for i in 0..6 {
        messages.push(json!({"role":"user","content": format!("filler turn {i} {}", "x".repeat(900))}));
        messages.push(json!({"role":"assistant","content": format!("ack {i}")}));
    }
    messages.push(json!({"role":"user","content":"What is the launch code keyword?"}));

    let req = json!({"model": "mock-model", "messages": messages});
    let (status, body) = http_post_json(px_port, "/v1/chat/completions", &req);
    assert_eq!(status, 200, "body={body}");
    assert_eq!(body["choices"][0]["message"]["content"], "ok");
}

#[test]
fn withdraw_returns_fast_while_upstream_stalled() {
    let dir = tempdir().unwrap();
    let capture = Arc::new(AtomicU64::new(0));
    let (_up, up_port, _) = start_mock_upstream(2_000, capture);
    thread::sleep(Duration::from_millis(20));
    let cfg = test_config(dir.path(), up_port);
    let (px_port, _join) = start_proxy_server(cfg, up_port);

    let (_, health_before) = http_get_json(px_port, "/health");
    let epoch_before = health_before["tombstone_epoch"].as_u64().unwrap();

    let chat_port = px_port;
    let chat = thread::spawn(move || {
        let req = json!({
            "model": "mock",
            "messages": [{"role":"user","content":"stall probe"}]
        });
        http_post_json(chat_port, "/v1/chat/completions", &req)
    });
    thread::sleep(Duration::from_millis(100));

    let t0 = Instant::now();
    let (wd_status, _) = http_post_json(
        px_port,
        "/v1/memory/withdraw",
        &json!({"source_ref":"noop-ref","layer":"agent_memory","corpus":"task"}),
    );
    let withdraw_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(wd_status, 200);
    assert!(
        withdraw_ms < 100.0,
        "withdraw took {withdraw_ms:.2} ms, expected < 100 ms"
    );
  eprintln!("measured_stalled_upstream_withdraw_ms={withdraw_ms:.3}");

    let (_, health_after) = http_get_json(px_port, "/health");
    assert!(
        health_after["tombstone_epoch"].as_u64().unwrap() > epoch_before,
        "tombstone_epoch should increase after withdraw"
    );

    let _ = chat.join();
}

#[test]
fn secret_payload_is_blocked_before_forward() {
    let dir = tempdir().unwrap();
    let capture = Arc::new(AtomicU64::new(0));
    let (_up, up_port, _) = start_mock_upstream(0, capture.clone());
    thread::sleep(Duration::from_millis(20));
    let cfg = test_config(dir.path(), up_port);
    let (px_port, _join) = start_proxy_server(cfg, up_port);
    let secret = format!("sk-{}", "a".repeat(48));
    let req = json!({
        "model": "mock",
        "messages": [{"role":"user","content": secret}]
    });
    let (status, body) = http_post_json(px_port, "/v1/chat/completions", &req);
    assert_eq!(status, 422);
    assert_eq!(body["code"], "REDACTION_BLOCKED");
    assert_eq!(capture.load(Ordering::Relaxed), 0);
}

#[test]
fn oversize_body_returns_413() {
    let dir = tempdir().unwrap();
    let capture = Arc::new(AtomicU64::new(0));
    let (_up, up_port, _) = start_mock_upstream(0, capture);
    thread::sleep(Duration::from_millis(20));
    let cfg = test_config(dir.path(), up_port);
    let (px_port, _join) = start_proxy_server(cfg, up_port);
    let huge = "x".repeat(BODY_LIMIT_SENTINEL);
    let payload = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{huge}"}}]}}"#);
    let mut stream = std::net::TcpStream::connect(format!("127.0.0.1:{px_port}")).unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{px_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw);
    assert!(
        text.contains("413"),
        "expected HTTP 413, got: {}",
        text.lines().next().unwrap_or("")
    );
}

const BODY_LIMIT_SENTINEL: usize = 1_048_577;

#[test]
fn configs_without_proxy_section_still_load() {
    let base = r#"
vault_root = "./vault"
state_root = "./state"
model = "nomic-embed-text"
endpoints = []
timeout_ms = 2000
hourly_seconds = 3600
bind = "127.0.0.1:5890"
"#;
    let cfg: Config = toml::from_str(base).expect("parse legacy config");
    assert!(cfg.proxy.is_none());
    assert!(cfg.validate().is_ok());
}
