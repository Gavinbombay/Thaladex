#![forbid(unsafe_code)]

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use tempfile::tempdir;
use thaladex_memory::{
    config::Config,
    http, index, mcp,
    memory::{ExpandSpanRequest, MemoryStore},
    payload_upload::{
        self, MCP_CHUNK_STDIO_LINE_BUDGET, MAX_CONCURRENT_UPLOADS, PayloadUploadChunkRequest,
        PayloadUploadOp,
    },
};

fn digest(content: &str) -> String {
    format!("{:x}", Sha256::digest(content.as_bytes()))
}

fn blob_path(root: &Path, sha: &str) -> PathBuf {
    root.join("blobs/sha256")
        .join(&sha[..2])
        .join(format!("{sha}.blob"))
}

fn stdio_tools_call_line(id: i64, name: &str, arguments: &Value) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":{},"arguments":{}}}}}"#,
        serde_json::to_string(name).unwrap(),
        arguments
    )
}

fn write_stdio_config(dir: &tempfile::TempDir) -> (Config, PathBuf) {
    let cfg = Config {
        state_root: dir.path().join("state"),
        vault_root: dir.path().join("vault"),
        max_payload_bytes: 10 * 1024 * 1024,
        ..Default::default()
    };
    fs::create_dir_all(&cfg.vault_root).unwrap();
    fs::create_dir_all(&cfg.state_root).unwrap();
    index::build(&cfg).unwrap();
    let file = dir.path().join("config.json");
    fs::write(&file, serde_json::to_vec(&cfg).unwrap()).unwrap();
    (cfg, file)
}

fn interactive_stdio_upload(file: &Path, payload: &str, chunk_size: usize) -> Value {
    let sha = digest(payload);
    let mut child = Command::new(env!("CARGO_BIN_EXE_thaladex-memory"))
        .arg(file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = std::io::BufReader::new(stdout);
    let mut rpc_id = 1i64;
    let begin_line = stdio_tools_call_line(
        rpc_id,
        "memory_upload_payload_chunk",
        &json!({
            "op":"begin",
            "title":"chunked log",
            "content_type":"text/plain",
            "expected_bytes": payload.len(),
            "expected_sha256": sha,
        }),
    );
    assert!(begin_line.len() < MCP_CHUNK_STDIO_LINE_BUDGET);
    writeln!(stdin, "{begin_line}").unwrap();
    stdin.flush().unwrap();
    rpc_id += 1;
    let mut response_line = String::new();
    reader.read_line(&mut response_line).unwrap();
    let begin_resp: Value = serde_json::from_str(&response_line).unwrap();
    let begin_body: Value = serde_json::from_str(
        begin_resp["result"]["content"][0]["text"].as_str().unwrap(),
    )
    .unwrap();
    let upload_id = begin_body["upload_id"].as_str().unwrap().to_string();
    let mut offset = 0usize;
    let mut seq = 0u64;
    while offset < payload.len() {
        let end = (offset + chunk_size).min(payload.len());
        let chunk = &payload[offset..end];
        let line = stdio_tools_call_line(
            rpc_id,
            "memory_upload_payload_chunk",
            &json!({
                "op":"append",
                "upload_id": upload_id,
                "seq": seq,
                "data": chunk,
            }),
        );
        assert!(
            line.len() < MCP_CHUNK_STDIO_LINE_BUDGET,
            "append line {} bytes",
            line.len()
        );
        writeln!(stdin, "{line}").unwrap();
        stdin.flush().unwrap();
        rpc_id += 1;
        seq += 1;
        offset = end;
        response_line.clear();
        reader.read_line(&mut response_line).unwrap();
    }
    let commit_line = stdio_tools_call_line(
        rpc_id,
        "memory_upload_payload_chunk",
        &json!({"op":"commit","upload_id": upload_id}),
    );
    assert!(commit_line.len() < MCP_CHUNK_STDIO_LINE_BUDGET);
    writeln!(stdin, "{commit_line}").unwrap();
    drop(stdin);
    response_line.clear();
    reader.read_line(&mut response_line).unwrap();
    let commit_resp: Value = serde_json::from_str(&response_line).unwrap();
    let commit_body: Value = serde_json::from_str(
        commit_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert!(
        child.wait().unwrap().success(),
        "stdio server exited with failure"
    );
    commit_body
}

#[test]
fn e2e_stdio_chunked_128k_commit_expand_withdraw() {
    let dir = tempdir().unwrap();
    let (cfg, file) = write_stdio_config(&dir);
    let payload = "x".repeat(128 * 1024);
    assert_eq!(payload.len(), 128 * 1024);
    let saved = interactive_stdio_upload(&file, &payload, 40 * 1024);
    assert_eq!(saved["sha256"], digest(&payload));
    let store = MemoryStore::open_with_config(&cfg).unwrap();
    let expanded = store
        .expand_span(&ExpandSpanRequest {
            source_ref: saved["source_ref"].as_str().unwrap().into(),
            ..Default::default()
        })
        .unwrap();
    assert!(!expanded.chunks.is_empty());
    assert!(expanded
        .chunks
        .iter()
        .map(|c| c.content.as_str())
        .collect::<String>()
        .contains('x'));
    store
        .withdraw_source(
            Some(saved["source_ref"].as_str().unwrap()),
            None,
            None,
            Some("chunked_test"),
        )
        .unwrap();
    assert!(!blob_path(&cfg.state_root, saved["sha256"].as_str().unwrap()).exists());
}

#[test]
fn secret_split_across_chunk_boundary_blocks_commit() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().join("state"),
        vault_root: dir.path().join("vault"),
        ..Default::default()
    };
    fs::create_dir_all(&cfg.vault_root).unwrap();
    let store = MemoryStore::open_with_config(&cfg).unwrap();
    let tail = "1234567890abcdefghijklmnop";
    let chunk0 = "safe prefix sk-".to_string();
    let chunk1 = tail.to_string();
    let begin = store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Begin,
                title: Some("secret".into()),
                content_type: Some("text/plain".into()),
                ..Default::default()
            },
        )
        .unwrap();
    let upload_id = match begin {
        payload_upload::PayloadUploadChunkResponse::Begin(b) => b.upload_id,
        _ => panic!("begin"),
    };
    store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Append,
                upload_id: Some(upload_id.clone()),
                seq: Some(0),
                data: Some(chunk0),
                ..Default::default()
            },
        )
        .unwrap();
    store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Append,
                upload_id: Some(upload_id.clone()),
                seq: Some(1),
                data: Some(chunk1.clone()),
                ..Default::default()
            },
        )
        .unwrap();
    let err = store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Commit,
                upload_id: Some(upload_id),
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("REDACTION_BLOCKED"));
    assert!(!dir.path().join("blobs").exists());
    let secret = format!("sk-{tail}");
    for entry in fs::read_dir(dir.path()).unwrap() {
        let bytes = fs::read(entry.unwrap().path()).unwrap_or_default();
        assert!(!bytes.windows(secret.len()).any(|w| w == secret.as_bytes()));
    }
}

#[test]
fn rejects_out_of_order_and_duplicate_seq() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().join("state"),
        vault_root: dir.path().join("vault"),
        ..Default::default()
    };
    fs::create_dir_all(&cfg.vault_root).unwrap();
    let store = MemoryStore::open_with_config(&cfg).unwrap();
    let begin = store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Begin,
                title: Some("seq".into()),
                ..Default::default()
            },
        )
        .unwrap();
    let upload_id = match begin {
        payload_upload::PayloadUploadChunkResponse::Begin(b) => b.upload_id,
        _ => panic!("begin"),
    };
    assert!(store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Append,
                upload_id: Some(upload_id.clone()),
                seq: Some(1),
                data: Some("late".into()),
                ..Default::default()
            },
        )
        .is_err());
    store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Append,
                upload_id: Some(upload_id.clone()),
                seq: Some(0),
                data: Some("first".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Append,
                upload_id: Some(upload_id.clone()),
                seq: Some(0),
                data: Some("dup".into()),
                ..Default::default()
            },
        )
        .is_err());
}

#[test]
fn expected_digest_mismatch_wipes_buffer() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().join("state"),
        vault_root: dir.path().join("vault"),
        ..Default::default()
    };
    fs::create_dir_all(&cfg.vault_root).unwrap();
    let store = MemoryStore::open_with_config(&cfg).unwrap();
    let payload = "payload-bytes";
    let wrong_sha = digest("other");
    let begin = store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Begin,
                title: Some("m".into()),
                expected_bytes: Some(payload.len() as u64),
                expected_sha256: Some(wrong_sha),
                ..Default::default()
            },
        )
        .unwrap();
    let upload_id = match begin {
        payload_upload::PayloadUploadChunkResponse::Begin(b) => b.upload_id,
        _ => panic!("begin"),
    };
    store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Append,
                upload_id: Some(upload_id.clone()),
                seq: Some(0),
                data: Some(payload.into()),
                ..Default::default()
            },
        )
        .unwrap();
    let err = store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Commit,
                upload_id: Some(upload_id),
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("expected_sha256 mismatch"));
    assert!(!dir.path().join("blobs").exists());
}

#[test]
fn concurrent_upload_cap_enforced() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().join("state"),
        vault_root: dir.path().join("vault"),
        ..Default::default()
    };
    fs::create_dir_all(&cfg.vault_root).unwrap();
    let store = MemoryStore::open_with_config(&cfg).unwrap();
    let mut ids = Vec::new();
    for i in 0..MAX_CONCURRENT_UPLOADS {
        let begin = store
            .upload_payload_chunk(
                &cfg,
                &PayloadUploadChunkRequest {
                    op: PayloadUploadOp::Begin,
                    title: Some(format!("u{i}")),
                    ..Default::default()
                },
            )
            .unwrap();
        if let payload_upload::PayloadUploadChunkResponse::Begin(b) = begin {
            ids.push(b.upload_id);
        }
    }
    assert_eq!(ids.len(), MAX_CONCURRENT_UPLOADS);
    assert!(store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Begin,
                title: Some("overflow".into()),
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string()
        .contains("too many concurrent"));
}

#[test]
fn abort_frees_slot() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().join("state"),
        vault_root: dir.path().join("vault"),
        ..Default::default()
    };
    fs::create_dir_all(&cfg.vault_root).unwrap();
    let store = MemoryStore::open_with_config(&cfg).unwrap();
    let mut ids = Vec::new();
    for i in 0..MAX_CONCURRENT_UPLOADS {
        let begin = store
            .upload_payload_chunk(
                &cfg,
                &PayloadUploadChunkRequest {
                    op: PayloadUploadOp::Begin,
                    title: Some(format!("fill{i}")),
                    ..Default::default()
                },
            )
            .unwrap();
        if let payload_upload::PayloadUploadChunkResponse::Begin(b) = begin {
            ids.push(b.upload_id);
        }
    }
    assert!(store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Begin,
                title: Some("blocked".into()),
                ..Default::default()
            },
        )
        .is_err());
    let aborted = store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Abort,
                upload_id: Some(ids.pop().unwrap()),
                ..Default::default()
            },
        )
        .unwrap();
    match aborted {
        payload_upload::PayloadUploadChunkResponse::Abort(a) => assert!(a.aborted),
        _ => panic!("abort response"),
    }
    store
        .upload_payload_chunk(
            &cfg,
            &PayloadUploadChunkRequest {
                op: PayloadUploadOp::Begin,
                title: Some("after_abort".into()),
                ..Default::default()
            },
        )
        .unwrap();
}

#[tokio::test]
async fn http_chunked_round_trip() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().into(),
        max_payload_bytes: 256 * 1024,
        ..Default::default()
    };
    let app = http::router(cfg.clone()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let payload = "z".repeat(96 * 1024);
    let sha = digest(&payload);
    let begin: Value = client
        .post(format!("{base}/v1/memory/payload_upload"))
        .json(&json!({
            "op":"begin",
            "title":"http",
            "expected_bytes": payload.len(),
            "expected_sha256": sha,
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let upload_id = begin["upload_id"].as_str().unwrap();
    let chunk_size = 32 * 1024;
    let mut offset = 0usize;
    let mut seq = 0u64;
    while offset < payload.len() {
        let end = (offset + chunk_size).min(payload.len());
        let resp = client
            .post(format!("{base}/v1/memory/payload_upload"))
            .json(&json!({
                "op":"append",
                "upload_id": upload_id,
                "seq": seq,
                "data": &payload[offset..end],
            }))
            .send()
            .await
            .unwrap();
        assert!(resp.status().is_success());
        offset = end;
        seq += 1;
    }
    let saved: Value = client
        .post(format!("{base}/v1/memory/payload_upload"))
        .json(&json!({"op":"commit","upload_id": upload_id}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(saved["sha256"], sha);
    let span: Value = client
        .post(format!("{base}/v1/memory/read_payload_span"))
        .json(&json!({"source_ref": saved["source_ref"]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(span["total_bytes"], payload.len());
    server.abort();
}

#[test]
fn mcp_catalog_lists_chunked_upload_tool() {
    let cfg = Config::default();
    let catalog = mcp::tools_for_config(&cfg);
    assert!(
        catalog
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "memory_upload_payload_chunk")
    );
}