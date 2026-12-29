#![forbid(unsafe_code)]

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    os::unix::fs::{MetadataExt, symlink},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use tempfile::tempdir;
use thaladex_memory::{
    config::Config,
    http, index, mcp,
    memory::{
        ExpandSpanRequest, MemoryStore, ReadPayloadSpanRequest, StorePayloadRequest,
    },
};

fn request(content: String) -> StorePayloadRequest {
    StorePayloadRequest {
        title: "Deployment log".into(),
        content,
        ..Default::default()
    }
}

fn read(source: &str) -> ReadPayloadSpanRequest {
    ReadPayloadSpanRequest {
        source_ref: source.into(),
        ..Default::default()
    }
}

fn path(root: &Path, sha: &str) -> PathBuf {
    root.join("blobs/sha256")
        .join(&sha[..2])
        .join(format!("{sha}.blob"))
}

fn digest(content: &str) -> String {
    format!("{:x}", Sha256::digest(content.as_bytes()))
}

fn stdio_tools_call_line(id: i64, name: &str, arguments: &Value) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":{},"arguments":{}}}}}"#,
        serde_json::to_string(name).unwrap(),
        arguments
    )
}

#[test]
fn oversized_dedup_reuses_one_private_blob_and_one_searchable_pointer() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let mut req = request("rollout succeeded\n".repeat(3000));
    req.source_ref = Some("deploy/42".into());
    req.event_time = Some("2026-12-01T00:00:00Z".into());
    req.role = Some("user".into());
    let first = store.store_payload(&req).unwrap();
    assert!(first.oversized && first.total_bytes > 24 * 1024 && !first.deduplicated);
    assert_eq!(first.sha256, digest(&req.content));
    assert_eq!(first.source_ref, format!("blob:sha256:{}", first.sha256));
    let file = path(dir.path(), &first.sha256);
    let meta = file.metadata().unwrap();
    assert_eq!(meta.mode() & 0o777, 0o600);
    for parent in file.ancestors().skip(1).take(3) {
        assert_eq!(parent.metadata().unwrap().mode() & 0o777, 0o700);
    }
    req.title = "Retry".into();
    let again = store.store_payload(&req).unwrap();
    assert!(again.deduplicated);
    assert_eq!(first.pointer_episode_id, again.pointer_episode_id);
    assert_eq!(file.metadata().unwrap().ino(), meta.ino());
    assert_eq!(fs::read_dir(file.parent().unwrap()).unwrap().count(), 1);
    assert_eq!(fs::read_to_string(file).unwrap(), req.content);
    for table in ["episodes", "episodes_fts", "payload_blobs"] {
        let count: i64 = store
            .connection()
            .query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
    }
    let summary: String = store.connection().query_row(
        "SELECT e.content FROM episodes e JOIN episodes_fts ON episodes_fts.rowid=e.id
         WHERE episodes_fts MATCH 'rollout' AND e.source_ref=?1 AND e.role='user' AND e.event_time IS NOT NULL",
        [&first.source_ref], |r| r.get(0)).unwrap();
    assert!(summary.len() < 1024);
    for expected in [
        "deploy/42",
        "3000 lines",
        "memory_read_payload_span",
        &first.sha256,
    ] {
        assert!(summary.contains(expected));
    }
}

#[test]
fn redaction_blocks_before_persistence_including_metadata() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let secret = format!("sk_live_{}", "A1".repeat(16));
    let mut req = request(format!("{}\n{secret}", "ok\n".repeat(12000)));
    let hash = digest(&req.content);
    let err = store.store_payload(&req).unwrap_err().to_string();
    assert!(err.contains("REDACTION_BLOCKED") && !err.contains(&secret));
    req.content = "Safe text".into();
    req.role = Some(secret.clone());
    assert!(store.store_payload(&req).is_err());
    assert!(!dir.path().join("blobs").exists());
    let span = store.read_payload_span(&read(&hash)).unwrap();
    assert_eq!(span.status, "not_found");
    assert!(span.chunks.is_empty());
    for entry in fs::read_dir(dir.path()).unwrap() {
        let bytes = fs::read(entry.unwrap().path()).unwrap();
        assert!(!bytes.windows(secret.len()).any(|w| w == secret.as_bytes()));
    }
}

#[test]
fn spans_preserve_line_boundaries_offsets_and_exact_bytes() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let req = request(format!("{}last", "école\r\n".repeat(5000)));
    let saved = store.store_payload(&req).unwrap();
    let mut query = read(&saved.sha256);
    query.chunk_start = 1;
    query.chunk_end = Some(2);
    let span = store.read_payload_span(&query).unwrap();
    assert!(span.has_more_before && span.has_more_after);
    assert_eq!(span.chunks.len(), 2);
    assert_eq!(span.chunks[0].chunk_pos, 1);
    assert_eq!(span.completeness_status, "partial");
    query.chunk_start = 0;
    query.chunk_end = Some(usize::MAX);
    let span = store.read_payload_span(&query).unwrap();
    assert_eq!(span.completeness_status, "complete");
    assert_eq!(span.line_count, 5001);
    assert_eq!(span.total_chunks, saved.chunk_count);
    let (mut pos, mut line) = (0, 1);
    for chunk in &span.chunks {
        assert_eq!(chunk.byte_start, pos);
        assert_eq!(chunk.line_start, line);
        assert_eq!(chunk.content, req.content[pos..chunk.byte_end]);
        assert_eq!(chunk.chunk_sha256, digest(&chunk.content));
        assert_eq!(chunk.line_end, line + chunk.content.lines().count() - 1);
        pos = chunk.byte_end;
        line = chunk.line_end + 1;
        assert!(chunk.content.ends_with('\n') || pos == req.content.len());
    }
    assert_eq!(pos, req.content.len());
}

#[test]
fn long_lines_are_utf8_safe_and_ranges_are_bounded() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    for (text, expected) in [("x".repeat(200_000), 16), ("界".repeat(70_000), 32)] {
        let saved = store.store_payload(&request(text.clone())).unwrap();
        let mut query = read(&saved.source_ref);
        query.chunk_end = Some(usize::MAX);
        let mut reconstructed = String::new();
        loop {
            let span = store.read_payload_span(&query).unwrap();
            if reconstructed.is_empty() {
                assert_eq!(span.chunks.len(), expected);
                assert!(span.has_more_after);
            }
            assert!(span.chunks.len() <= 32);
            assert!(
                span.chunks
                    .iter()
                    .map(|c| c.content.chars().count())
                    .sum::<usize>()
                    <= 65_536
            );
            for chunk in span.chunks {
                assert!(!chunk.content.is_empty());
                assert_eq!((chunk.line_start, chunk.line_end), (1, 1));
                reconstructed.push_str(&chunk.content);
                query.chunk_start += 1;
            }
            if !span.has_more_after {
                break;
            }
        }
        assert_eq!(reconstructed, text);
    }
}

#[test]
fn detects_tamper_missing_files_and_symlink_substitution() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let req = request("original content\n".repeat(3000));
    let saved = store.store_payload(&req).unwrap();
    let file = path(dir.path(), &saved.sha256);
    let mut query = read(&saved.source_ref);
    let mut altered = req.content.clone().into_bytes();
    *altered.last_mut().unwrap() = b'!';
    fs::write(&file, altered).unwrap();
    assert!(
        store
            .read_payload_span(&query)
            .unwrap_err()
            .to_string()
            .contains("SHA-256")
    );
    assert!(store.store_payload(&req).is_err());
    query.verify_sha256 = false;
    query.chunk_start = saved.chunk_count - 1;
    assert!(store.read_payload_span(&query).is_err());
    fs::remove_file(&file).unwrap();
    assert!(
        store
            .read_payload_span(&query)
            .unwrap_err()
            .to_string()
            .contains("missing")
    );
    let target = dir.path().join("elsewhere");
    fs::write(&target, &req.content).unwrap();
    symlink(&target, &file).unwrap();
    assert!(store.read_payload_span(&query).is_err());
    assert!(store.store_payload(&req).is_err());
    assert!(
        store
            .withdraw_source(Some(&saved.source_ref), None, None, None)
            .is_err()
    );
    assert_eq!(fs::read_to_string(target).unwrap(), req.content);
    assert!(store.read_payload_span(&query).unwrap().withdrawn);
}

#[test]
fn symlinked_directory_cannot_publish_or_leave_a_pointer() {
    let dir = tempdir().unwrap();
    let outside = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    symlink(outside.path(), dir.path().join("blobs")).unwrap();
    assert!(store.store_payload(&request("test".into())).is_err());
    assert_eq!(fs::read_dir(outside.path()).unwrap().count(), 0);
    let count: i64 = store
        .connection()
        .query_row("SELECT count(*) FROM episodes", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 0);
}

#[test]
fn scoped_withdrawal_keeps_shared_content_until_last_reference() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let req = request("shared payload".into());
    let saved = store.store_payload(&req).unwrap();
    let file = path(dir.path(), &saved.sha256);
    let mut query = read(&saved.source_ref);
    query.layer = "other".into();
    assert_eq!(store.read_payload_span(&query).unwrap().status, "not_found");
    query.layer.clone_from(&req.layer);
    query.corpus = "other".into();
    assert_eq!(store.read_payload_span(&query).unwrap().status, "not_found");
    let mut other = req.clone();
    other.corpus.clone_from(&query.corpus);
    let shared = store.store_payload(&other).unwrap();
    assert!(shared.deduplicated);
    assert_ne!(shared.pointer_episode_id, saved.pointer_episode_id);
    store
        .withdraw_source_scoped(
            Some(&saved.source_ref),
            None,
            None,
            None,
            Some(&req.layer),
            Some(&req.corpus),
        )
        .unwrap();
    let blocked = store.read_payload_span(&read(&saved.sha256)).unwrap();
    assert!(blocked.withdrawn && blocked.chunks.is_empty());
    assert_eq!(blocked.completeness_status, "withdrawn");
    assert!(
        store
            .store_payload(&req)
            .unwrap_err()
            .to_string()
            .contains("source_ref_tombstoned")
    );
    assert!(file.exists());
    assert_eq!(
        store.read_payload_span(&query).unwrap().chunks[0].content,
        other.content
    );
    store
        .withdraw_source(Some(&shared.source_ref), None, None, None)
        .unwrap();
    assert!(!file.exists());
    assert_eq!(store.read_payload_span(&query).unwrap().status, "withdrawn");
    query.layer = "never_used".into();
    assert!(store.read_payload_span(&query).unwrap().withdrawn);
    other.layer = query.layer;
    assert!(store.store_payload(&other).is_err());
    assert!(!file.exists());
}

#[test]
fn version_eight_reopens_and_old_configs_default_cleanly() {
    let cfg: Config = toml::from_str(
        r#"
        vault_root = "./vault"
        state_root = "./state"
        model = "model"
        endpoints = []
        timeout_ms = 2000
        hourly_seconds = 3600
        bind = "127.0.0.1:5890"
    "#,
    )
    .unwrap();
    assert_eq!(cfg.max_payload_bytes, 10 * 1024 * 1024);
    assert_eq!(cfg.oversized_payload_bytes, 16_384);
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    store
        .connection()
        .execute_batch("DROP TABLE payload_blobs;")
        .unwrap();
    drop(store);
    let store = MemoryStore::open(dir.path()).unwrap();
    let version: i64 = store
        .connection()
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap();
    assert_eq!(version, 8);
    store.store_payload(&request("new data".into())).unwrap();
}

#[test]
fn validates_payload_limits_identifiers_and_digest_paths() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().into(),
        oversized_payload_bytes: 3,
        max_payload_bytes: 4,
        ..Default::default()
    };
    let store = MemoryStore::open_with_config(&cfg).unwrap();
    assert!(store.store_payload(&request("ééé".into())).is_err());
    assert!(store.store_payload(&request(String::new())).is_err());
    let mut req = request("éé".into());
    req.source_ref = Some("bad\nref".into());
    assert!(store.store_payload(&req).is_err());
    req.source_ref = None;
    assert!(store.store_payload(&req).unwrap().oversized);
    for bad in [
        "../path",
        "blob:sha256:../../",
        &"x".repeat(64),
        "",
        &"0".repeat(65),
    ] {
        assert!(store.read_payload_span(&read(bad)).is_err());
    }
}

#[tokio::test]
async fn http_round_trip_keeps_larger_body_allowance_local_to_payload_writes() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().into(),
        max_payload_bytes: 1_100_000,
        ..Default::default()
    };
    let app = http::router(cfg).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1/memory", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let content = "abcd\n".repeat(220_000);
    let body = json!({"title":"large","content":content});
    let post = |method: &str| client.post(format!("{base}/{method}"));
    let resp = post("store_payload").json(&body).send().await.unwrap();
    assert!(resp.status().is_success());
    let saved: Value = resp.json().await.unwrap();
    assert_eq!(saved["total_bytes"], 1_100_000);
    let span: Value = post("read_payload_span")
        .json(&json!({"source_ref":saved["source_ref"]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(span["chunks"][0]["content"], &content[..4095]);
    assert_eq!(span["has_more_after"], true);
    for endpoint in ["episodes", "read_payload_span"] {
        assert_eq!(
            post(endpoint).json(&body).send().await.unwrap().status(),
            413
        );
    }
    assert_eq!(
        post("episodes")
            .json(&json!({"title":"big","content":"a".repeat(32769)}))
            .send()
            .await
            .unwrap()
            .status(),
        400
    );
    assert_eq!(
        post("store_payload")
            .json(&json!({"title":"big","content":"a".repeat(1_100_001)}))
            .send()
            .await
            .unwrap()
            .status(),
        413
    );
    assert_eq!(
        post("store_payload")
            .json(&json!({"title":"secret","content":format!("password={}", "x".repeat(25))}))
            .send()
            .await
            .unwrap()
            .status(),
        422
    );
    server.abort();
}

#[test]
fn mcp_catalog_and_stdio_payload_round_trip() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().join("state"),
        vault_root: dir.path().join("vault"),
        max_payload_bytes: 1_100_000,
        ..Default::default()
    };
    fs::create_dir_all(&cfg.vault_root).unwrap();
    let catalog = mcp::tools_for_config(&cfg);
    let schema = |name: &str| {
        &catalog
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["name"] == name)
            .unwrap()["inputSchema"]["properties"]
    };
    assert_eq!(
        schema("memory_store_payload")["content"]["maxLength"],
        cfg.max_payload_bytes
    );
    assert_eq!(schema("memory_add_episode")["content"]["maxLength"], 32768);
    assert_eq!(
        schema("memory_read_payload_span")["verify_sha256"]["default"],
        true
    );
    let file = dir.path().join("config.json");
    fs::write(&file, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_thaladex-memory"))
        .arg(file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let text = "a".repeat(cfg.max_payload_bytes);
    let sha = digest(&text);
    writeln!(
        stdin,
        "{}",
        stdio_tools_call_line(
            1,
            "memory_store_payload",
            &json!({"title":"log","content":text}),
        )
    )
    .unwrap();
    writeln!(
        stdin,
        "{}",
        stdio_tools_call_line(
            2,
            "memory_read_payload_span",
            &json!({"source_ref":sha,"chunk_start":1}),
        )
    )
    .unwrap();
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let replies: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| {
            let response: Value = serde_json::from_str(line).unwrap();
            assert_eq!(response["result"]["isError"], false);
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap()
        })
        .collect();
    assert_eq!(replies[0]["sha256"], sha);
    assert_eq!(replies[1]["chunks"][0]["chunk_pos"], 1);
    assert_eq!(replies[1]["chunks"][0]["content"], &text[4096..8192]);
}

#[test]
fn store_payload_stdio_line_qualifies_after_default_cap() {
    let cfg = Config {
        max_payload_bytes: 1_100_000,
        ..Default::default()
    };
    let text = "a".repeat(cfg.max_payload_bytes);
    let line = serde_json::to_string(&json!({
        "jsonrpc":"2.0","id":1,"method":"tools/call",
        "params":{"name":"memory_store_payload","arguments":{"title":"log","content":text}}
    }))
    .unwrap();
    assert!(line.len() > 1_048_576);
    let prefix = &line.as_bytes()[..1_048_577];
    assert!(
        mcp::stdio_line_qualifies_for_payload_body(prefix),
        "serde-sorted prefix must qualify for extended stdio read"
    );
}

fn assert_stdio_store_payload_success(file: &Path, line: String, cfg: &Config) {
    assert!(line.len() > 1_048_576);
    let mut child = spawn_stdio(file);
    writeln!(child.stdin.take().unwrap(), "{line}").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let response: Value =
        serde_json::from_str(String::from_utf8(output.stdout).unwrap().lines().next().unwrap())
            .unwrap();
    assert_eq!(response["result"]["isError"], false);
    let body: Value =
        serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(body["oversized"].as_bool().unwrap_or(false));
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let count: i64 = store
        .connection()
        .query_row("SELECT count(*) FROM payload_blobs", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 1);
}

#[test]
fn stdio_accepts_oversized_store_payload_serde_sorted_key_order() {
    let dir = tempdir().unwrap();
    let (cfg, file) = write_stdio_config(&dir);
    let text = "a".repeat(1_100_000);
    let line = serde_json::to_string(&json!({
        "jsonrpc":"2.0","id":11,"method":"tools/call",
        "params":{"name":"memory_store_payload","arguments":{"title":"log","content":text}}
    }))
    .unwrap();
    assert_stdio_store_payload_success(&file, line, &cfg);
}

#[test]
fn stdio_accepts_oversized_store_payload_name_before_content() {
    let dir = tempdir().unwrap();
    let (cfg, file) = write_stdio_config(&dir);
    let text = "b".repeat(1_100_000);
    let line = stdio_tools_call_line(
        12,
        "memory_store_payload",
        &json!({"title":"log","content":text}),
    );
    assert_stdio_store_payload_success(&file, line, &cfg);
}

#[test]
fn stdio_rejects_oversized_memory_add_episode_serde_sorted_key_order() {
    const MCP_LIMIT: usize = 1_048_576;
    let dir = tempdir().unwrap();
    let (cfg, file) = write_stdio_config(&dir);
    let content = "d".repeat(1_100_000);
    let line = serde_json::to_string(&json!({
        "jsonrpc":"2.0","id":13,"method":"tools/call",
        "params":{"name":"memory_add_episode","arguments":{"title":"huge","content":content}}
    }))
    .unwrap();
    assert!(line.len() > MCP_LIMIT);
    let mut child = spawn_stdio(&file);
    writeln!(child.stdin.take().unwrap(), "{line}").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let count: i64 = store
        .connection()
        .query_row("SELECT count(*) FROM episodes", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 0);
}

#[test]
fn stdio_rejects_oversized_memory_block_set() {
    const MCP_LIMIT: usize = 1_048_576;
    let dir = tempdir().unwrap();
    let (cfg, file) = write_stdio_config(&dir);
    let body = "e".repeat(1_100_000);
    let line = serde_json::to_string(&json!({
        "jsonrpc":"2.0","id":14,"method":"tools/call",
        "params":{"name":"memory_block_set","arguments":{"block_key":"k","content":body}}
    }))
    .unwrap();
    assert!(line.len() > MCP_LIMIT);
    let mut child = spawn_stdio(&file);
    writeln!(child.stdin.take().unwrap(), "{line}").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let count: i64 = store
        .connection()
        .query_row("SELECT count(*) FROM memory_blocks", [], |r| r.get(0))
        .unwrap_or(0);
    assert_eq!(count, 0);
}

#[test]
fn stdio_rejects_oversized_search_with_store_payload_name_bait_in_query() {
    const MCP_LIMIT: usize = 1_048_576;
    let dir = tempdir().unwrap();
    let (cfg, file) = write_stdio_config(&dir);
    let bait = r#"xx \"name\": \"memory_store_payload\" yy"#;
    let padding = "q".repeat(MCP_LIMIT);
    let query = format!("{padding}{bait}");
    let line = serde_json::to_string(&json!({
        "jsonrpc":"2.0","id":15,"method":"tools/call",
        "params":{"name":"search","arguments":{"query":query}}
    }))
    .unwrap();
    assert!(line.len() > MCP_LIMIT);
    let mut child = spawn_stdio(&file);
    writeln!(child.stdin.take().unwrap(), "{line}").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let count: i64 = store
        .connection()
        .query_row("SELECT count(*) FROM episodes", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 0);
}

fn spawn_stdio(cfg_path: &Path) -> std::process::Child {
    Command::new(env!("CARGO_BIN_EXE_thaladex-memory"))
        .arg(cfg_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

fn write_stdio_config(dir: &tempfile::TempDir) -> (Config, PathBuf) {
    let cfg = Config {
        state_root: dir.path().join("state"),
        vault_root: dir.path().join("vault"),
        max_payload_bytes: 1_100_000,
        ..Default::default()
    };
    fs::create_dir_all(&cfg.vault_root).unwrap();
    fs::create_dir_all(&cfg.state_root).unwrap();
    index::build(&cfg).unwrap();
    let file = dir.path().join("config.json");
    fs::write(&file, serde_json::to_vec(&cfg).unwrap()).unwrap();
    (cfg, file)
}

#[test]
fn stdio_rejects_oversized_memory_add_episode_without_executing() {
    const MCP_LIMIT: usize = 1_048_576;
    let dir = tempdir().unwrap();
    let (cfg, file) = write_stdio_config(&dir);
    let content = "c".repeat(1_100_000);
    let line = json!({
        "jsonrpc":"2.0","id":7,"method":"tools/call",
        "params":{"name":"memory_add_episode","arguments":{"title":"huge","content":content}}
    })
    .to_string();
    assert!(line.len() > MCP_LIMIT);
    let mut child = spawn_stdio(&file);
    writeln!(child.stdin.take().unwrap(), "{line}").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let count: i64 = store
        .connection()
        .query_row("SELECT count(*) FROM episodes", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 0);
}

#[test]
fn stdio_rejects_oversized_search_with_embedded_store_payload_name() {
    const MCP_LIMIT: usize = 1_048_576;
    let dir = tempdir().unwrap();
    let (cfg, file) = write_stdio_config(&dir);
    let padding = "q".repeat(MCP_LIMIT);
    let line = format!(
        r#"{{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{{"name":"memory_store_payload","name":"search","arguments":{{"query":"{padding}"}}}}}}"#
    );
    assert!(line.len() > MCP_LIMIT);
    let request: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(request["params"]["name"], "search");
    let header_len = line.find(r#""arguments""#).unwrap().saturating_add(64);
    assert!(mcp::stdio_extended_read_must_abort(
        line.as_bytes().get(..header_len).unwrap()
    ));
    assert!(!mcp::stdio_line_qualifies_for_payload_body(
        line.as_bytes().get(..header_len).unwrap()
    ));
    let mut child = spawn_stdio(&file);
    writeln!(child.stdin.take().unwrap(), "{line}").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let count: i64 = store
        .connection()
        .query_row("SELECT count(*) FROM episodes", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 0);
}

#[test]
fn stdio_rejects_oversized_memory_compile_context_with_embedded_store_payload_name() {
    const MCP_LIMIT: usize = 1_048_576;
    let dir = tempdir().unwrap();
    let (_cfg, file) = write_stdio_config(&dir);
    let padding = "q".repeat(MCP_LIMIT);
    let line = format!(
        r#"{{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{{"name":"memory_store_payload","name":"memory_compile_context","arguments":{{"query":"{padding}","token_budget":512}}}}}}"#
    );
    assert!(line.len() > MCP_LIMIT);
    let header_len = line.find(r#""arguments""#).unwrap().saturating_add(64);
    assert!(mcp::stdio_extended_read_must_abort(
        line.as_bytes().get(..header_len).unwrap()
    ));
    assert!(!mcp::stdio_line_qualifies_for_payload_body(
        line.as_bytes().get(..header_len).unwrap()
    ));
    let mut child = spawn_stdio(&file);
    writeln!(child.stdin.take().unwrap(), "{line}").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
}

#[test]
fn stdio_rejects_nested_arguments_name_bait_without_extended_read() {
    const MCP_LIMIT: usize = 1_048_576;
    let dir = tempdir().unwrap();
    let (cfg, file) = write_stdio_config(&dir);
    let bait_tail = "z".repeat(8 * 1024 * 1024);
    let line = format!(
        r#"{{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{{"name":"search","arguments":{{"name":"memory_store_payload","query":"{bait_tail}"}}}}}}"#
    );
    assert!(line.len() > MCP_LIMIT);
    let header_len = line.find(r#""arguments""#).unwrap().saturating_add(80);
    assert!(
        mcp::stdio_extended_read_must_abort(line.as_bytes().get(..header_len).unwrap()),
        "params.name=search must abort before buffering nested arguments.name bait"
    );
    assert!(!mcp::stdio_line_qualifies_for_payload_body(
        line.as_bytes().get(..header_len).unwrap()
    ));
    let mut child = spawn_stdio(&file);
    writeln!(child.stdin.take().unwrap(), "{line}").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    let _ = cfg;
}

#[test]
fn withdraw_canonicalizes_blob_sha_case_and_unlinks_cold_store() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let saved = store.store_payload(&request("indexed line\n".repeat(5000))).unwrap();
    let file = path(dir.path(), &saved.sha256);
    assert!(file.exists());
    let upper = format!("blob:sha256:{}", saved.sha256.to_uppercase());
    let mixed = format!(
        "blob:sha256:{}{}",
        saved.sha256[..32].to_uppercase(),
        &saved.sha256[32..],
    );
    store
        .withdraw_source(Some(upper.as_str()), None, None, Some("case_regression"))
        .unwrap();
    for src in [&saved.source_ref, &mixed, &upper] {
        let span = store.read_payload_span(&read(src)).unwrap();
        assert!(span.withdrawn, "read_payload_span must hide {src}");
        assert!(span.chunks.is_empty());
    }
    let expanded = store
        .expand_span(&ExpandSpanRequest {
            source_ref: saved.source_ref.clone(),
            ..Default::default()
        })
        .unwrap();
    assert!(expanded.withdrawn);
    assert!(expanded.chunks.is_empty());
    assert!(!file.exists());
}

#[test]
fn stdio_rejects_oversized_non_payload_tools_at_default_cap() {
    const MCP_LIMIT: usize = 1_048_576;
    let dir = tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().join("state"),
        vault_root: dir.path().join("vault"),
        max_payload_bytes: 1_100_000,
        ..Default::default()
    };
    fs::create_dir_all(&cfg.vault_root).unwrap();
    fs::create_dir_all(&cfg.state_root).unwrap();
    index::build(&cfg).unwrap();
    let file = dir.path().join("config.json");
    fs::write(&file, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let padding = "z".repeat(MCP_LIMIT);
    let line = format!(
        r#"{{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{{"name":"search","arguments":{{"query":"{padding}"}}}}}}"#
    );
    assert!(line.len() > MCP_LIMIT);
    let mut child = Command::new(env!("CARGO_BIN_EXE_thaladex-memory"))
        .arg(&file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(child.stdin.take().unwrap(), "{line}").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
}
