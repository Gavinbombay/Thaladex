#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    os::unix::fs::{MetadataExt, PermissionsExt},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::Duration,
};
use tempfile::tempdir;
use thaladex_memory::{
    config::{Config, ProxyConfig},
    index,
    memory::{ExpandSpanRequest, MemoryStore, ReadPayloadSpanRequest},
    proxy::{ProxySession, checkpoint::validate_checkpoint, offload_oversized_tool_output},
};

const CHECKPOINT: &str = "proxy/withdrawal_checkpoint.json";
const BLOB_PREFIX: &str = "blob:sha256:";

fn start_mock_upstream(capture: Arc<AtomicU64>) -> (thread::JoinHandle<()>, u16) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while std::time::Instant::now() < deadline {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = vec![0u8; 16_384];
                let _ = stream.read(&mut buf);
                capture.fetch_add(1, Ordering::Relaxed);
                let body = json!({
                    "id":"mock","object":"chat.completion",
                    "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
                });
                let payload = serde_json::to_vec(&body).unwrap();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload.len()
                );
                stream.write_all(response.as_bytes()).unwrap();
                stream.write_all(&payload).unwrap();
                return;
            }
            thread::sleep(Duration::from_millis(5));
        }
    });
    (handle, port)
}

fn test_config(root: &Path, upstream_port: u16) -> Config {
    let vault = root.join("vault");
    let state = root.join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        oversized_payload_bytes: 64,
        llm_endpoint: Some(format!(
            "http://127.0.0.1:{upstream_port}/v1/chat/completions"
        )),
        bind: "127.0.0.1:0".parse().unwrap(),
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

fn start_proxy_server(mut cfg: Config, upstream_port: u16) -> (u16, thread::JoinHandle<()>) {
    cfg.llm_endpoint = Some(format!(
        "http://127.0.0.1:{upstream_port}/v1/chat/completions"
    ));
    index::build(&cfg).unwrap();
    let proxy_cfg = cfg.proxy.clone().unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let session = Arc::new(ProxySession::new(store).unwrap());
    let timeout = Duration::from_secs(cfg.http_request_timeout_secs);
    let upstream = Arc::new(
        thaladex_memory::proxy::upstream::UpstreamClient::new(
            &cfg,
            &format!("http://127.0.0.1:{upstream_port}/v1/chat/completions"),
            timeout,
            None,
        )
        .unwrap(),
    );
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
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
fn checkpoint_tightens_preexisting_loose_directory_and_file_modes() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("state")).unwrap();
    let proxy_dir = root.join("state/proxy");
    fs::create_dir_all(&proxy_dir).unwrap();
    let mut perms = fs::metadata(&proxy_dir).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&proxy_dir, perms).unwrap();

    let session =
        ProxySession::new(MemoryStore::open(root.join("state").as_path()).unwrap()).unwrap();
    session.bump_tombstone_after_withdraw().unwrap();
    let checkpoint_path = root.join("state").join(CHECKPOINT);
    let mut file_perms = fs::metadata(&checkpoint_path).unwrap().permissions();
    file_perms.set_mode(0o644);
    fs::set_permissions(&checkpoint_path, file_perms).unwrap();
    let mut dir_perms = fs::metadata(&proxy_dir).unwrap().permissions();
    dir_perms.set_mode(0o755);
    fs::set_permissions(&proxy_dir, dir_perms).unwrap();

    session.bump_tombstone_after_withdraw().unwrap();
    validate_checkpoint(root.join("state").as_path()).unwrap();

    assert_eq!(fs::metadata(&proxy_dir).unwrap().mode() & 0o777, 0o700);
    assert_eq!(
        fs::metadata(&checkpoint_path).unwrap().mode() & 0o777,
        0o600
    );
}

#[test]
fn secret_in_top_level_tools_parameters_blocked_before_upstream() {
    let secret = format!("sk-{}", "a".repeat(48));
    let dir = tempdir().unwrap();
    let capture = Arc::new(AtomicU64::new(0));
    let (_up, up_port) = start_mock_upstream(capture.clone());
    let (px_port, _join) = start_proxy_server(test_config(dir.path(), up_port), up_port);
    let req = json!({
        "model": "mock",
        "messages": [{"role":"user","content":"plan"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type":"object","properties":{"api_key":{"default": secret}}}
            }
        }]
    });
    let (status, body) = http_post_json(px_port, "/v1/chat/completions", &req);
    assert_eq!(capture.load(Ordering::Relaxed), 0);
    assert_eq!(status, 400);
    assert_eq!(body["code"], "REDACTION_BLOCKED");
}

#[test]
fn oversized_tool_output_offloads_once_and_withdrawal_blocks_blob_reads() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("state");
    fs::create_dir_all(&root).unwrap();
    let mut store = MemoryStore::open(&root).unwrap();
    let cfg = Config {
        state_root: root.clone(),
        oversized_payload_bytes: 32,
        ..Default::default()
    };
    let mut lines = Vec::new();
    for i in 0..50 {
        lines.push(format!("row{i} {}", "x".repeat(60)));
    }
    lines.push("UNIQUE_TAIL_MARKER".into());
    let secret_free = lines.join("\n");
    let note = offload_oversized_tool_output(
        &mut store,
        &secret_free,
        cfg.oversized_payload_bytes,
        "agent_memory",
        "task",
        "Tool output",
    )
    .unwrap();
    assert!(note.contains(BLOB_PREFIX));
    let sha = note
        .split(BLOB_PREFIX)
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .expect("blob pointer");
    let blob_path = root
        .join("blobs/sha256")
        .join(&sha[..2])
        .join(format!("{sha}.blob"));
    assert!(blob_path.exists());
    let disk = fs::read_to_string(&blob_path).unwrap();
    assert_eq!(disk, secret_free);
    assert!(!disk.contains("sk-"));

    let episode_count: i64 = store
        .connection()
        .query_row("SELECT count(*) FROM episodes", [], |r| r.get(0))
        .unwrap();
    assert_eq!(episode_count, 1);
    let pointer_only: String = store
        .connection()
        .query_row("SELECT content FROM episodes LIMIT 1", [], |r| r.get(0))
        .unwrap();
    assert!(pointer_only.contains(BLOB_PREFIX));
    assert!(!pointer_only.contains("UNIQUE_TAIL_MARKER"));

    let source = format!("{BLOB_PREFIX}{sha}");
    store
        .withdraw_source(
            Some(&source),
            Some("agent_memory"),
            Some("task"),
            Some("m3_offload_test"),
        )
        .unwrap();
    let span = store
        .read_payload_span(&ReadPayloadSpanRequest {
            source_ref: source.clone(),
            layer: "agent_memory".into(),
            corpus: "task".into(),
            ..Default::default()
        })
        .unwrap();
    assert!(span.withdrawn);
    assert!(!blob_path.exists());
    let expanded = store
        .expand_span(&ExpandSpanRequest {
            source_ref: source,
            layer: Some("agent_memory".into()),
            corpus: Some("task".into()),
            ..Default::default()
        })
        .unwrap();
    assert!(expanded.withdrawn);
    assert!(expanded.chunks.is_empty());
}