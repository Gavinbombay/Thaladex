use thaladex_memory::{config::Config, embedding::Embedder, index, mcp};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

struct MockGate {
    input: &'static str,
    entered: std::sync::mpsc::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
}
struct Mock {
    endpoint: String,
    calls: Arc<Mutex<Vec<Value>>>,
    stopped: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}
impl Mock {
    fn new(status: u16, body: Value) -> Self {
        Self::with_gate(status, body, None)
    }
    fn with_gate(status: u16, body: Value, mut gate: Option<MockGate>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let endpoint = format!("http://{}/v1/embeddings", listener.local_addr().unwrap());
        let calls = Arc::new(Mutex::new(Vec::<Value>::new()));
        let stopped = Arc::new(AtomicBool::new(false));
        let events = calls.clone();
        let stop = stopped.clone();
        let handle = thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                let Ok((mut stream, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(2));
                    continue;
                };
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert!(line.starts_with("POST /v1/embeddings "));
                let mut len = 0;
                loop {
                    line.clear();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some((key, value)) = line.split_once(':')
                        && key.eq_ignore_ascii_case("content-length")
                    {
                        len = value.trim().parse().unwrap();
                    }
                }
                let mut bytes = vec![0; len];
                reader.read_exact(&mut bytes).unwrap();
                events
                    .lock()
                    .unwrap()
                    .push(serde_json::from_slice(&bytes).unwrap());
                if gate
                    .as_ref()
                    .is_some_and(|g| events.lock().unwrap().last().unwrap()["input"].as_str().is_some_and(|v| v.contains(g.input)))
                {
                    let gate = gate.take().unwrap();
                    gate.entered.send(()).unwrap();
                    gate.release.recv_timeout(Duration::from_secs(10)).unwrap();
                }
                let req_json: Value = serde_json::from_slice(&bytes).unwrap();
                let resp_val = if status == 200
                    && let Some(arr) = req_json.get("input").and_then(Value::as_array)
                    && arr.len() > 1
                    && let Some(single) = body.get("data").and_then(Value::as_array).filter(|d| d.len() == 1)
                {
                    let emb = single[0]["embedding"].clone();
                    let items: Vec<Value> = (0..arr.len())
                        .map(|idx| json!({"index": idx, "embedding": emb.clone()}))
                        .collect();
                    json!({"data": items})
                } else {
                    body.clone()
                };
                let body_str = resp_val.to_string();
                write!(stream,"HTTP/1.1 {status} Response\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_str}",body_str.len()).unwrap();
            }
        });
        Self {
            endpoint,
            calls,
            stopped,
            handle: Some(handle),
        }
    }
    fn vector(v: Vec<f32>) -> Self {
        Self::new(200, json!({"data":[{"embedding":v}]}))
    }
    fn count(&self) -> usize {
        self.calls.lock().unwrap().len()
    }
    fn input_count(&self) -> usize {
        self.calls
            .lock()
            .unwrap()
            .iter()
            .map(|c| c["input"].as_array().map_or(1, Vec::len))
            .sum()
    }
}
impl Drop for Mock {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::SeqCst);
        self.handle.take().unwrap().join().unwrap();
    }
}
fn setup() -> (tempfile::TempDir, Config) {
    let temp = tempfile::Builder::new()
        .prefix("test-")
        .tempdir_in(env!("CARGO_MANIFEST_DIR"))
        .unwrap();
    let vault_root = temp.path().join("vault");
    fs::create_dir(&vault_root).unwrap();
    fs::write(
        vault_root.join("rulebook.md"),
        "# Rulebook\nTrammel policy applies.\nCONFLICT: [[other]] supersedes an earlier claim.",
    )
    .unwrap();
    fs::write(
        vault_root.join("other.md"),
        "# Other\nSee [[rulebook]] and [rulebook](rulebook.md).\n",
    )
    .unwrap();
    let config = Config {
        vault_root,
        code_roots: vec![],
        state_root: temp.path().join("state"),
        model: "test-model".into(),
        max_chunk_tokens: 200,
        chunk_overlap_tokens: 20,
        endpoints: vec![],
        allowed_embedding_hosts: vec![],
        allow_insecure_http_hosts: vec![],
        max_page_bytes: 2 * 1024 * 1024,
        oversized_payload_bytes: 16_384,
        max_payload_bytes: 10 * 1024 * 1024,
        max_index_bytes: 64 * 1024 * 1024,
        max_snapshot_files: 10_000,
        max_vault_entries: 100_000,
        max_concurrent_http_requests: 16,
        max_http_connections: 128,
        http_request_timeout_secs: 30,
        api_key_env: None,
        timeout_ms: 200,
        hourly_seconds: 3600,
        bind: "127.0.0.1:15830".parse::<SocketAddr>().unwrap(),
        rerank_endpoint: None,
        rerank_model: None,
        rerank_candidates: None,
        rerank_blend_weight: None,
        llm_endpoint: None,
        llm_model: None,
        llm_api_key_env: None,
        mcp_profile: thaladex_memory::config::McpProfile::Full,
        rerank_mode: None,
        rerank_conditional_margin: None,
        length_penalty_mode: None,
        default_pack_format: None,
        default_episode_decay: None,
        compile_cache_entries: None,
        proxy: None,
        proxy_reader: None,
    };
    (temp, config)
}
#[test]
fn ordered_backend_fallback() {
    let (_t, mut config) = setup();
    let first = Mock::new(503, json!({}));
    let second = Mock::vector(vec![1., 2., 3.]);
    let third = Mock::vector(vec![3., 2., 1.]);
    config.endpoints = vec![
        first.endpoint.clone(),
        second.endpoint.clone(),
        third.endpoint.clone(),
    ];
    assert_eq!(
        Embedder::new(&config).unwrap().embed("hello", None),
        Some(vec![1., 2., 3.])
    );
    assert_eq!((first.count(), second.count(), third.count()), (1, 1, 0));
    assert_eq!(second.calls.lock().unwrap()[0]["model"], "test-model");
}
#[test]
fn malformed_dimension_and_model_fall_through_to_cpu() {
    let (_t, mut config) = setup();
    let a = Mock::new(
        200,
        json!({"model":"wrong-model","data":[{"embedding":[1,2]}]}),
    );
    let b = Mock::vector(vec![1.]);
    let c = Mock::vector(vec![1., 2.]);
    config.endpoints = vec![a.endpoint.clone(), b.endpoint.clone(), c.endpoint.clone()];
    assert_eq!(
        Embedder::new(&config).unwrap().embed("hi", Some(2)),
        Some(vec![1., 2.])
    );
    assert_eq!((a.count(), b.count(), c.count()), (1, 1, 1));
}
#[test]
fn keyword_only_after_all_backends_fail() {
    let (_t, mut config) = setup();
    let bad = Mock::new(500, json!({}));
    config.endpoints = vec![bad.endpoint.clone()];
    index::build(&config).unwrap();
    let result = mcp::call(&config, "search", &json!({"query":"Trammel"})).unwrap();
    assert_eq!(result["mode"], "keyword-only");
    assert_eq!(result["results"][0]["path"], "rulebook.md");
}
#[test]
fn copy_root_atomic_swap_and_failure_preserves_index() {
    let (_t, config) = setup();
    index::build(&config).unwrap();
    let old = fs::read(config.state_root.join("index.sqlite3")).unwrap();
    fs::write(config.vault_root.join("bad.md"), [255, 254]).unwrap();
    assert!(index::build(&config).is_err());
    assert_eq!(
        old,
        fs::read(config.state_root.join("index.sqlite3")).unwrap()
    );
    fs::remove_file(config.vault_root.join("bad.md")).unwrap();
    fs::write(config.vault_root.join("new.md"), "new page").unwrap();
    assert_eq!(index::build(&config).unwrap().pages.len(), 3);
    assert!(fs::read_dir(&config.state_root).unwrap().all(|e| {
        !e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("snapshot-")
    }));
}
#[test]
fn concurrent_readers_always_see_complete_generation() {
    let (_t, config) = setup();
    index::build(&config).unwrap();
    let reader_config = config.clone();
    let reader = thread::spawn(move || {
        for _ in 0..150 {
            assert_eq!(index::load(&reader_config).unwrap().pages.len(), 2);
        }
    });
    for n in 0..8 {
        fs::write(
            config.vault_root.join("other.md"),
            format!("generation {n}"),
        )
        .unwrap();
        index::build(&config).unwrap();
    }
    reader.join().unwrap();
}
#[test]
fn model_swap_rebuilds_and_dimensions_are_dynamic() {
    let (_t, mut config) = setup();
    let a = Mock::vector(vec![1., 2.]);
    config.endpoints = vec![a.endpoint.clone()];
    let first = index::build(&config).unwrap();
    assert_eq!(first.dimension, Some(2));
    assert_eq!(a.count(), 3);
    let b = Mock::vector(vec![1., 2., 3., 4., 5.]);
    config.endpoints = vec![b.endpoint.clone()];
    config.model = "another-model".into();
    assert!(index::load(&config).is_err());
    // Search lazily rebuilds on a model changed through configuration.
    mcp::call(&config, "search", &json!({"query":"Trammel"})).unwrap();
    let second = index::load(&config).unwrap();
    assert_eq!(second.dimension, Some(5));
    assert_eq!(second.model, "another-model");
    assert!(
        second
            .pages
            .iter()
            .all(|p| p.vector.as_ref().unwrap().len() == 5)
    );
    assert_eq!(b.count(), 4);
}
#[test]
fn incremental_reembedding_only_changed_pages() {
    let (_t, mut config) = setup();
    let a = Mock::vector(vec![1., 2., 3.]);
    config.endpoints = vec![a.endpoint.clone()];
    index::build(&config).unwrap();
    assert_eq!(a.count(), 3);
    index::build(&config).unwrap();
    assert_eq!(a.count(), 4); // dimension probe only
    fs::write(config.vault_root.join("other.md"), "edited text").unwrap();
    index::build(&config).unwrap();
    assert_eq!(a.count(), 6);
    fs::remove_file(config.vault_root.join("other.md")).unwrap();
    assert_eq!(index::build(&config).unwrap().pages.len(), 1);
}
#[test]
fn same_model_dimension_change_rebuilds_vectors() {
    let (_t, mut config) = setup();
    let a = Mock::vector(vec![1., 2.]);
    config.endpoints = vec![a.endpoint.clone()];
    index::build(&config).unwrap();
    let b = Mock::vector(vec![1., 2., 3., 4.]);
    config.endpoints = vec![b.endpoint.clone()];
    let rebuilt = index::build(&config).unwrap();
    assert_eq!(b.count(), 3);
    assert_eq!(rebuilt.dimension, Some(4));
}
#[test]
fn all_five_tools_have_citations_and_append_preserves_bytes() {
    let (_t, config) = setup();
    index::build(&config).unwrap();
    assert_eq!(mcp::tools().as_array().unwrap().len(), 23);
    let search = mcp::call(&config, "search", &json!({"query":"Trammel"})).unwrap();
    assert_eq!(search["results"][0]["citation"], "rulebook.md:1-3");
    assert_eq!(
        search["results"][0]["conflicts"][0]["citation"],
        "rulebook.md:3-3"
    );
    assert!(
        mcp::call(&config, "read_page", &json!({"path":"rulebook.md"})).unwrap()["text"]
            .as_str()
            .unwrap()
            .contains("Trammel")
    );
    assert_eq!(
        mcp::call(&config, "backlinks", &json!({"path":"rulebook.md"})).unwrap()["results"][0]["path"],
        "other.md"
    );
    assert_eq!(
        mcp::call(&config, "recent_changes", &json!({"limit":1})).unwrap()["results"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let args = json!({"path":"Notes/History/journal.md","text":"first event"});
    mcp::call(&config, "append_log", &args).unwrap();
    let path = config.vault_root.join("Notes/History/journal.md");
    let before = fs::read(&path).unwrap();
    mcp::call(
        &config,
        "append_log",
        &json!({"path":"Notes/History/journal.md","text":"second event"}),
    )
    .unwrap();
    assert!(fs::read(path).unwrap().starts_with(&before));
}
#[test]
fn hybrid_rrf_fuses_keyword_and_vectors() {
    let (_t, mut config) = setup();
    let server = Mock::vector(vec![1., 2., 3.]);
    config.endpoints = vec![server.endpoint.clone()];
    index::build(&config).unwrap();
    let result = mcp::call(&config, "search", &json!({"query":"Trammel"})).unwrap();
    assert_eq!(result["mode"], "hybrid");
    assert_eq!(result["results"][0]["path"], "rulebook.md");
    assert!(result["results"][0]["score"].as_f64().unwrap() > 1.0 / 61.0);
}
#[test]
fn traversal_links_and_write_boundary_are_rejected() {
    let (_t, config) = setup();
    for path in [
        "../other.md",
        "/tmp/other.md",
        "Notes/History/../bad.md",
        "Notes/History/sub/a.md",
        "rulebook.md",
    ] {
        assert!(mcp::call(&config, "append_log", &json!({"path":path,"text":"bad"})).is_err());
    }
    assert!(mcp::call(&config, "read_page", &json!({"path":"../outside.md"})).is_err());
    std::os::unix::fs::symlink(
        config.vault_root.join("rulebook.md"),
        config.vault_root.join("link.md"),
    )
    .unwrap();
    assert!(mcp::call(&config, "read_page", &json!({"path":"link.md"})).is_err());
    assert!(index::build(&config).is_err());
}
#[test]
fn config_toml_json_and_loopback_guard() {
    let (temp, mut config) = setup();
    let toml_path = temp.path().join("memory.toml");
    fs::write(&toml_path, toml::to_string(&config).unwrap()).unwrap();
    assert_eq!(Config::load(&toml_path).unwrap().model, config.model);
    let json_path = temp.path().join("memory.json");
    fs::write(&json_path, serde_json::to_vec(&config).unwrap()).unwrap();
    assert_eq!(Config::load(&json_path).unwrap().model, config.model);
    config.bind = "0.0.0.0:15830".parse().unwrap();
    assert!(config.validate().is_err());
}
#[test]
fn protocol_handshake_errors_and_notifications() {
    let (_t, config) = setup();
    assert_eq!(
        mcp::dispatch(&config, &json!({"id":1,"method":"initialize"})).unwrap()["result"]["serverInfo"]
            ["name"],
        "crew-vault-mcp"
    );
    assert!(mcp::dispatch(&config, &json!({"method":"notifications/initialized"})).is_none());
    assert_eq!(
        mcp::dispatch(&config, &json!({"id":2,"method":"unknown"})).unwrap()["error"]["code"],
        -32601
    );
    assert_eq!(
        mcp::dispatch(
            &config,
            &json!({"id":3,"method":"tools/call","params":{"name":"unknown","arguments":{}}})
        )
        .unwrap()["result"]["isError"],
        true
    );
}
#[test]
fn stdio_binary_round_trip() {
    use std::process::{Command, Stdio};
    let (temp, config) = setup();
    let file = temp.path().join("config.json");
    fs::write(&file, serde_json::to_vec(&config).unwrap()).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_thaladex-memory"))
        .arg(file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    writeln!(
        input,
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"initialize"})
    )
    .unwrap();
    writeln!(
        input,
        "{}",
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list"})
    )
    .unwrap();
    for (i, (name, args)) in [
        ("search", json!({"query":"Trammel"})),
        ("read_page", json!({"path":"rulebook.md"})),
        ("backlinks", json!({"path":"rulebook.md"})),
        ("recent_changes", json!({"limit":2})),
        (
            "append_log",
            json!({"path":"Notes/History/stdio.md","text":"process transport test"}),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        writeln!(input,"{}",json!({"jsonrpc":"2.0","id":i+3,"method":"tools/call","params":{"name":name,"arguments":args}})).unwrap();
    }
    drop(input);
    let result = child.wait_with_output().unwrap();
    assert!(result.status.success());
    let lines: Vec<Value> = String::from_utf8(result.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 7);
    for line in &lines[2..] {
        assert_eq!(line["result"]["isError"], false);
    }
    assert_eq!(lines[1]["result"]["tools"].as_array().unwrap().len(), 23);
}
#[test]
#[ignore = "opt-in read-only requests to live local embedding servers"]
fn live_embeddings_smoke() {
    let (_t, mut config) = setup();
    config.model = "bge-small-en-v1.5".into();
    config.timeout_ms = 30000;
    config.api_key_env = Some(
        std::env::var("CREW_EMBED_API_KEY_ENV").unwrap_or_else(|_| "CREW_EMBED_API_KEY".into()),
    );
    let mut failed = Vec::new();
    for port in [18610, 18611] {
        config.endpoints = vec![format!("http://127.0.0.1:{port}/v1/embeddings")];
        match Embedder::new(&config)
            .unwrap()
            .embed("Crew memory read-only verification", None)
        {
            Some(vector) => println!(
                "loopback:{port}: valid embedding, dynamic dimension={}",
                vector.len()
            ),
            None => {
                eprintln!(
                    "loopback:{port}: embedding unavailable or rejected; check health and credential availability"
                );
                failed.push(port);
            }
        }
    }
    assert!(
        failed.is_empty(),
        "live embedding smoke failed for loopback ports: {failed:?}"
    );
}

#[test]
fn hourly_scheduler_reloads_config_and_refreshes_pages() {
    use std::process::{Command, Stdio};
    let (temp, mut config) = setup();
    config.hourly_seconds = 1;
    let file = temp.path().join("config.json");
    fs::write(&file, serde_json::to_vec(&config).unwrap()).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_thaladex-memory"))
        .arg(&file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // Keep stdio open while the hourly worker runs at a shortened test interval.
    let mut ready = false;
    for _ in 0..100 {
        if index::load(&config).is_ok() {
            ready = true;
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    if !ready {
        child.kill().unwrap();
        child.wait().unwrap();
        panic!("service did not start");
    }
    config.model = "reloaded-model".into();
    fs::write(config.vault_root.join("scheduled.md"), "scheduled update").unwrap();
    let pending = temp.path().join("pending.json");
    fs::write(&pending, serde_json::to_vec(&config).unwrap()).unwrap();
    fs::rename(pending, &file).unwrap();
    let mut refreshed = false;
    for _ in 0..200 {
        if index::load(&config).is_ok_and(|i| i.pages.len() == 3) {
            refreshed = true;
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    drop(child.stdin.take());
    assert!(child.wait().unwrap().success());
    assert!(refreshed, "scheduled config reload must rebuild");
}
#[test]
fn hardlinked_history_and_symlinked_history_directory_are_rejected() {
    let (_t, config) = setup();
    fs::create_dir_all(config.vault_root.join("Notes/History")).unwrap();
    fs::hard_link(
        config.vault_root.join("rulebook.md"),
        config.vault_root.join("Notes/History/link.md"),
    )
    .unwrap();
    assert!(
        mcp::call(
            &config,
            "append_log",
            &json!({"path":"Notes/History/link.md","text":"bad"})
        )
        .is_err()
    );
    fs::remove_file(config.vault_root.join("Notes/History/link.md")).unwrap();
    fs::remove_dir(config.vault_root.join("Notes/History")).unwrap();
    std::os::unix::fs::symlink(&config.state_root, config.vault_root.join("Notes/History"))
        .unwrap();
    assert!(
        mcp::call(
            &config,
            "append_log",
            &json!({"path":"Notes/History/link.md","text":"bad"})
        )
        .is_err()
    );
}
#[test]
fn overlapping_roots_and_malformed_backend_payloads_are_rejected() {
    let (_t, mut config) = setup();
    config.state_root = config.vault_root.join("state");
    assert!(index::build(&config).is_err());
    for body in [
        json!({"data":[]}),
        json!({"data":[{"embedding":[]}]}),
        json!({"data":[{"embedding":[0,0]}]}),
        json!({"data":[{"embedding":[1]},{"embedding":[2]}]}),
    ] {
        let server = Mock::new(200, body);
        config.endpoints = vec![server.endpoint.clone()];
        assert!(
            Embedder::new(&config)
                .unwrap()
                .embed("probe", None)
                .is_none()
        );
    }
}

#[test]
fn endpoint_policy_is_enforced_before_credentials_or_network() {
    let (_t, mut config) = setup();
    config.api_key_env = Some("PATH".into());
    for host in ["127.0.0.1", "[::1]", "localhost"] {
        config.endpoints = vec![format!("http://{host}/v1/embeddings")];
        assert!(Embedder::new(&config).is_ok());
    }
    let cred_ep = format!("http://{}:{}@localhost/v1/embeddings", "usr", "pw");
    for endpoint in [
        "https://untrusted.example/v1/embeddings",
        "http://127.0.0.2/v1/embeddings",
        "http://localhost.untrusted.example/v1/embeddings",
        cred_ep.as_str(),
    ] {
        config.endpoints = vec![endpoint.into()];
        assert!(config.validate().is_err());
        assert!(Embedder::new(&config).is_err());
    }
    config.allowed_embedding_hosts = vec!["trusted.example".into()];
    config.endpoints = vec!["https://trusted.example/v1/embeddings".into()];
    assert!(config.validate().is_ok());
    config.endpoints = vec!["http://trusted.example/v1/embeddings".into()];
    assert!(config.validate().is_err());
    config.allow_insecure_http_hosts = vec!["trusted.example".into()];
    assert!(config.validate().is_ok());
    config.endpoints = vec!["http://untrusted.example/v1/embeddings".into()];
    config
        .allow_insecure_http_hosts
        .push("untrusted.example".into());
    assert!(Embedder::new(&config).is_err());
}

#[test]
fn page_index_and_snapshot_limits_fail_closed() {
    let (_t, mut config) = setup();
    index::build(&config).unwrap();
    let original = fs::read(config.state_root.join("index.sqlite3")).unwrap();
    config.max_page_bytes = 8;
    assert!(mcp::call(&config, "read_page", &json!({"path":"rulebook.md"})).is_err());
    assert!(index::build(&config).is_err());
    assert_eq!(
        fs::read(config.state_root.join("index.sqlite3")).unwrap(),
        original
    );
    config.max_page_bytes = 2 * 1024 * 1024;
    config.max_index_bytes = 8;
    assert!(
        index::load(&config)
            .unwrap_err()
            .to_string()
            .contains("byte limit")
    );
    assert!(index::build(&config).is_err());
    config.max_index_bytes = 64 * 1024 * 1024;
    config.max_snapshot_files = 1;
    assert!(
        index::build(&config)
            .unwrap_err()
            .to_string()
            .contains("file count")
    );
    assert!(index::load(&config).is_err());
    assert_eq!(
        index::read_bounded(&b"12345678"[..], 8).unwrap(),
        b"12345678"
    );
    assert!(index::read_bounded(&b"123456789"[..], 8).is_err());
}

#[test]
fn index_descriptor_rejects_symlinks_hardlinks_and_special_files() {
    use std::os::unix::fs::symlink;
    let (_t, config) = setup();
    index::build(&config).unwrap();
    let path = config.state_root.join("index.sqlite3");
    let saved = config.state_root.join("saved.json");
    fs::rename(&path, &saved).unwrap();
    symlink(&saved, &path).unwrap();
    assert!(index::load(&config).is_err());
    fs::remove_file(&path).unwrap();
    fs::hard_link(&saved, &path).unwrap();
    assert!(index::load(&config).is_err());
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    assert!(index::load(&config).is_err());
    fs::remove_dir(&path).unwrap();
    fs::rename(&saved, &path).unwrap();
    assert!(index::load(&config).is_ok());
}

#[test]
fn state_snapshot_and_files_have_private_permissions() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let (_t, mut config) = setup();
    fs::create_dir(&config.state_root).unwrap();
    fs::set_permissions(&config.state_root, fs::Permissions::from_mode(0o777)).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    config.endpoints = vec![format!(
        "http://{}/v1/embeddings",
        listener.local_addr().unwrap()
    )];
    config.timeout_ms = 5000;
    let worker_config = config.clone();
    let worker = thread::spawn(move || index::build(&worker_config).unwrap());
    let (mut stream, _) = listener.accept().unwrap();
    let mode = |path: &std::path::Path| fs::metadata(path).unwrap().mode() & 0o777;
    assert_eq!(mode(&config.state_root), 0o700);
    assert_eq!(mode(&config.state_root.join("build.lock")), 0o600);
    let snapshot = fs::read_dir(&config.state_root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("snapshot-")
        })
        .unwrap();
    assert_eq!(mode(&snapshot), 0o700);
    assert_eq!(mode(&snapshot.join("rulebook.md")), 0o600);
    // Close the mock after the dimension probe, allowing the builder to finish.
    write!(
        stream,
        "HTTP/1.1 500 Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    drop(stream);
    drop(listener);
    worker.join().unwrap();
    assert_eq!(mode(&config.state_root.join("index.sqlite3")), 0o600);
}

#[test]
fn staged_unit_requires_unprivileged_identity() {
    let unit = include_str!("../../../deploy/thaladex-memory-index.service");
    assert!(unit.contains("User=thaladex-memory\n"));
    assert!(unit.contains("Group=thaladex-memory\n"));
    assert!(unit.contains("Staged example only. No unit has been installed or enabled."));
}

#[test]
fn mcp_errors_are_sanitized_on_stdout() {
    use std::process::{Command, Stdio};
    let (temp, mut config) = setup();
    config.vault_root = temp.path().join("private-host-location");
    fs::create_dir(&config.vault_root).unwrap();
    let file = temp.path().join("config.json");
    fs::write(&file, serde_json::to_vec(&config).unwrap()).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_thaladex-memory"))
        .arg(file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(child.stdin.take().unwrap(), "{}", json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"read_page","arguments":{"path":"missing.md"}}})).unwrap();
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let response: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(response["result"]["isError"], true);
    assert_eq!(
        response["result"]["content"][0]["text"],
        "TOOL_FAILED: Unable to complete tool request."
    );
    assert!(!stdout.contains(temp.path().to_str().unwrap()));
    assert!(!stdout.contains("No such file"));
    assert!(!stdout.contains("os error"));
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("MCP tool failed:")
    );
}

#[test]
fn heading_chunks_have_exact_lines_and_source_excerpts() {
    let text = "---\nstatus: active\n---\n# Parent\nintro\n## Child\nneedle here\nlast line\n";
    let chunks = thaladex_memory::chunk::split("note.md", text, 200, 20).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!((chunks[0].start_line, chunks[0].end_line), (4, 5));
    assert_eq!((chunks[1].start_line, chunks[1].end_line), (6, 8));
    assert_eq!(chunks[1].heading_path, "Parent > Child");
    assert_eq!(chunks[1].text, "## Child\nneedle here\nlast line");
    assert!(text.contains(&chunks[1].text));
}
#[test]
fn chunk_budget_overlap_long_lines_and_unicode() {
    let text = "# A\none two three four five six seven eight nine ten\n## B\nété 日本語";
    let chunks = thaladex_memory::chunk::split("note.md", text, 5, 1).unwrap();
    assert!(
        chunks
            .iter()
            .all(|c| c.text.split_whitespace().count() <= 5)
    );
    for pair in chunks
        .windows(2)
        .filter(|p| p[0].heading_path == p[1].heading_path)
    {
        assert_eq!(
            pair[0].text.split_whitespace().last(),
            pair[1].text.split_whitespace().next()
        );
    }
    assert!(chunks.iter().any(|c| c.start_line == 2 && c.end_line == 2));
    assert!(chunks.last().unwrap().text.contains("日本語"));
    assert!(
        thaladex_memory::chunk::split("empty.md", "", 200, 20)
            .unwrap()
            .is_empty()
    );
}
#[test]
fn fenced_headings_do_not_change_breadcrumbs() {
    let chunks =
        thaladex_memory::chunk::split("note.md", "# A\n```md\n## code\n```\n## B\nbody", 200, 20)
            .unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].heading_path, "A");
    assert_eq!(chunks[1].heading_path, "A > B");
}
#[test]
fn invalid_frontmatter_is_indexed_and_searchable() {
    for yaml in ["description: project: planning", "priority: ["] {
        let (_t, config) = setup();
        fs::write(
            config.vault_root.join("obsidian.md"),
            format!("---\nstatus: retired\n{yaml}\n---\nObsidianbody first line\nObsidianending last line\n"),
        )
        .unwrap();
        assert_eq!(index::build(&config).unwrap().pages.len(), 3);
        let loaded = index::load(&config).unwrap();
        let page = loaded
            .pages
            .iter()
            .find(|p| p.path == "obsidian.md")
            .unwrap();
        assert_eq!(
            serde_json::to_value(&page.metadata).unwrap(),
            serde_json::to_value(thaladex_memory::chunk::Frontmatter::default()).unwrap()
        );
        let chunks: Vec<_> = loaded
            .chunks
            .iter()
            .filter(|c| c.path == page.path)
            .collect();
        assert_eq!(chunks.len(), 1);
        assert_eq!(
            chunks[0].text,
            "Obsidianbody first line\nObsidianending last line"
        );
        assert_eq!((chunks[0].start_line, chunks[0].end_line), (5, 6));
        for (query, path) in [
            ("Obsidianbody", "obsidian.md"),
            ("Obsidianending", "obsidian.md"),
            ("Trammel", "rulebook.md"),
        ] {
            let result = mcp::call(&config, "search", &json!({"query":query})).unwrap();
            assert_eq!(result["results"][0]["path"], path);
        }
    }
}
#[test]
fn opening_horizontal_rule_without_closing_delimiter_is_body() {
    let (_t, config) = setup();
    let text = "---\nHorizontalneedle starts the body\nHorizontalending ends the body\n";
    fs::write(config.vault_root.join("horizontal.md"), text).unwrap();
    let (metadata, skip) = thaladex_memory::chunk::frontmatter(text).unwrap();
    assert_eq!(skip, 0);
    assert_eq!(
        serde_json::to_value(metadata).unwrap(),
        serde_json::to_value(thaladex_memory::chunk::Frontmatter::default()).unwrap()
    );
    assert_eq!(index::build(&config).unwrap().pages.len(), 3);
    let loaded = index::load(&config).unwrap();
    let chunk = loaded
        .chunks
        .iter()
        .find(|c| c.path == "horizontal.md")
        .unwrap();
    assert_eq!(chunk.text, text.trim_end());
    assert_eq!((chunk.start_line, chunk.end_line), (1, 3));
    for query in ["Horizontalneedle", "Horizontalending"] {
        let result = mcp::call(&config, "search", &json!({"query":query})).unwrap();
        assert_eq!(result["results"][0]["path"], "horizontal.md");
    }
}
#[test]
fn invalid_budgets_preserve_database() {
    let (_t, mut config) = setup();
    index::build(&config).unwrap();
    let bytes = fs::read(config.state_root.join("index.sqlite3")).unwrap();
    let overlap = config.max_chunk_tokens; config.chunk_overlap_tokens = overlap;
    assert!(index::build(&config).is_err());
    assert_eq!(
        bytes,
        fs::read(config.state_root.join("index.sqlite3")).unwrap()
    );
    assert!(config.validate().is_err());
    assert!(thaladex_memory::chunk::split("a.md", "text", 0, 0).is_err());
}
#[test]
fn sqlite_fts_vectors_hashes_and_metadata_are_persistent() {
    let (_t, mut config) = setup();
    let backend = Mock::vector(vec![1.25, 2.5]);
    config.endpoints = vec![backend.endpoint.clone()];
    index::build(&config).unwrap();
    let bytes = fs::read(config.state_root.join("index.sqlite3")).unwrap();
    assert!(bytes.starts_with(b"SQLite format 3\0"));
    let db = rusqlite::Connection::open(config.state_root.join("index.sqlite3")).unwrap();
    let model: String = db
        .query_row(
            "SELECT value FROM metadata WHERE key='embedding_model'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(model, config.model);
    let (hash, blob): (String, Vec<u8>) = db
        .query_row("SELECT sha256,vector FROM chunks LIMIT 1", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap();
    assert_eq!(hash.len(), 64);
    assert_eq!(
        blob,
        [1.25_f32.to_le_bytes(), 2.5_f32.to_le_bytes()].concat()
    );
    let rank: f64 = db
        .query_row(
            "SELECT bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH 'Trammel'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(rank < 0.0);
    assert!(
        db.query_row("SELECT COUNT(*) FROM edges", [], |r| r.get::<_, i64>(0))
            .unwrap()
            > 0
    );
}
#[test]
fn incremental_chunks_reuse_unchanged_sections_and_relocate_citations() {
    let (_t, mut config) = setup();
    fs::write(
        config.vault_root.join("sections.md"),
        "# One\nalpha\n## Two\nbeta",
    )
    .unwrap();
    let backend = Mock::vector(vec![1., 2.]);
    config.endpoints = vec![backend.endpoint.clone()];
    index::build(&config).unwrap();
    let first = backend.count();
    fs::write(
        config.vault_root.join("sections.md"),
        "\n# One\nalpha\n## Two\nchanged",
    )
    .unwrap();
    let next = index::build(&config).unwrap();
    assert_eq!(backend.count() - first, 2); // probe + changed section
    let chunk = next
        .chunks
        .iter()
        .find(|c| c.path == "sections.md" && c.heading_path == "One")
        .unwrap();
    assert_eq!((chunk.start_line, chunk.end_line), (2, 3));
}
#[test]
fn search_returns_matched_section_not_page_start() {
    let (_t, config) = setup();
    fs::write(
        config.vault_root.join("sections.md"),
        "# Intro\nordinary\n## Details\nuniqueneedle\nlast",
    )
    .unwrap();
    index::build(&config).unwrap();
    let result = mcp::call(&config, "search", &json!({"query":"uniqueneedle"})).unwrap();
    let hit = &result["results"][0];
    assert_eq!(hit["citation"], "sections.md:3-5");
    assert_eq!(hit["heading_path"], "Intro > Details");
    assert_eq!(hit["excerpt"], "## Details\nuniqueneedle\nlast");
}
#[test]
fn salience_priority_recency_centrality_and_retirement_affect_ranking() {
    let (_t, config) = setup();
    for (name, front) in [
        ("high", "priority: high\nupdated: '2026-11-19'"),
        ("low", "priority: low\nupdated: '2020-01-01'"),
        ("retired", "priority: high\nstatus: retired"),
        ("central", "priority: high\nupdated: '2026-11-19'"),
    ] {
        fs::write(
            config.vault_root.join(format!("{name}.md")),
            format!("---\n{front}\n---\n# Same\nrankneedle"),
        )
        .unwrap();
    }
    fs::write(config.vault_root.join("links.md"), "[[central]]").unwrap();
    index::build(&config).unwrap();
    let result = mcp::call(&config, "search", &json!({"query":"rankneedle"})).unwrap();
    let hits = result["results"].as_array().unwrap();
    let score = |name: &str| {
        hits.iter().find(|v| v["path"] == name).unwrap()["score"]
            .as_f64()
            .unwrap()
    };
    assert!(score("central.md") > score("high.md"));
    assert!(score("high.md") > score("low.md"));
    assert!(score("low.md") > score("retired.md"));
}
#[test]
fn graph_expansion_is_multi_hop_ppr_and_surfaces_relationships() {
    let (_t, config) = setup();
    fs::write(config.vault_root.join("seed.md"),"---\nsuperseded_by: replacement\nconflicts_with: [dispute]\ntags: [policy]\n---\n# Seed\nexpandneedle\nCONFLICT: explicit claim\n[[support]]").unwrap();
    fs::write(
        config.vault_root.join("replacement.md"),
        "---\nsupersedes: seed\n---\n# Replacement\nnew policy",
    )
    .unwrap();
    fs::write(
        config.vault_root.join("support.md"),
        "# Support\n[[secondhop]]",
    )
    .unwrap();
    fs::write(config.vault_root.join("secondhop.md"), "# Distant\nremote").unwrap();
    fs::write(config.vault_root.join("dispute.md"), "# Dispute\nclaim").unwrap();
    index::build(&config).unwrap();
    let result = mcp::call(&config, "search", &json!({"query":"expandneedle"})).unwrap();
    let hits = result["results"].as_array().unwrap();
    assert_eq!(hits[0]["path"], "seed.md");
    assert!(
        hits[0]["conflicts"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["citation"] == "seed.md:8-8")
    );
    assert!(
        hits[0]["relationships"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "superseded_by")
    );
    for path in ["replacement.md", "support.md", "dispute.md"] {
        let hit = hits.iter().find(|v| v["path"] == path).unwrap();
        assert_eq!(hit["graph_expanded"], true);
        assert!(hit["linking_edge"].is_object());
        assert_eq!(hit["hop_distance"], 1);
        assert_eq!(hit["graph_path"], json!(["seed.md", path]));
    }
    let second = hits
        .iter()
        .find(|v| v["path"] == "secondhop.md")
        .expect("2-hop page should be expanded via PPR");
    assert_eq!(second["graph_expanded"], true);
    assert!(second["linking_edge"].is_object());
    assert_eq!(second["hop_distance"], 2);
    assert_eq!(
        second["graph_path"],
        json!(["seed.md", "support.md", "secondhop.md"])
    );
    assert!(second["score"].as_f64().unwrap() > 0.0);
    assert!(
        hits[0]["conflicts"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["kind"] == "conflicts_with" && c["citation"] == "seed.md:3-3")
    );
    let narrow = mcp::call(
        &config,
        "search",
        &json!({"query":"expandneedle","limit":1}),
    )
    .unwrap();
    assert_eq!(narrow["results"][1]["path"], "replacement.md");
    assert_eq!(narrow["results"][1]["hop_distance"], 1);
}
#[test]
fn markdown_relative_and_wiki_alias_links_resolve() {
    let meta = thaladex_memory::chunk::Frontmatter::default();
    let edges = thaladex_memory::chunk::edges(
        "folder/source.md",
        "[[target#Heading|Alias]] [up](../root.md) [local](sibling.md#A) [external](https://example.com/n.md)",
        &meta,
    );
    assert_eq!(
        edges.iter().map(|e| e.target.as_str()).collect::<Vec<_>>(),
        vec!["target.md", "root.md", "folder/sibling.md"]
    );
    assert!(thaladex_memory::chunk::resolve("source.md", "../../escape.md", false).is_none());
}
struct HttpProcess(std::process::Child);
impl Drop for HttpProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn start_http(temp: &tempfile::TempDir, config: &mut Config) -> (HttpProcess, String) {
    use std::process::{Command, Stdio};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    config.bind = listener.local_addr().unwrap();
    drop(listener);
    let file = temp.path().join("http.json");
    fs::write(&file, serde_json::to_vec(config).unwrap()).unwrap();
    let child = HttpProcess(
        Command::new(env!("CARGO_BIN_EXE_thaladex-memory"))
            .arg(file)
            .arg("serve-http")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let base = format!("http://{}", config.bind);
    let client = reqwest::blocking::Client::new();
    for _ in 0..200 {
        if client.get(format!("{base}/health")).send().is_ok() {
            return (child, base);
        }
        thread::sleep(Duration::from_millis(10));
    }
    panic!("HTTP startup failed");
}
#[test]
fn http_all_endpoints_and_streamline_sync() {
    let (temp, mut config) = setup();
    let (_server, base) = start_http(&temp, &mut config);
    let client = reqwest::blocking::Client::new();
    for route in [
        "/health",
        "/v1/page?path=rulebook.md",
        "/v1/backlinks?path=rulebook.md",
        "/v1/recent",
    ] {
        let response = client.get(format!("{base}{route}")).send().unwrap();
        assert_eq!(response.status(), 200, "{route}");
        assert!(response.json::<Value>().unwrap().is_object());
    }
    let result: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({"query":"Trammel"}))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(result["results"][0]["citation"], "rulebook.md:1-3");
    fs::write(config.vault_root.join("synced.md"), "# Synced\nsyncneedle").unwrap();
    for route in ["/v1/reindex", "/v1/sync"] {
        let response = client
            .post(format!("{base}{route}"))
            .json(&json!({"project_id":"example"}))
            .send()
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.json::<Value>().unwrap()["pages"], 3);
    }
    assert_eq!(index::load(&config).unwrap().pages.len(), 3);
}
#[test]
fn http_limits_errors_and_methods_are_sanitized() {
    let (temp, mut config) = setup();
    let (_server, base) = start_http(&temp, &mut config);
    let client = reqwest::blocking::Client::new();
    assert_eq!(
        client
            .get(format!("{base}/health"))
            .body("x".repeat(1_048_577))
            .send()
            .unwrap()
            .status(),
        413
    );
    for route in ["/v1/search", "/v1/sync", "/v1/reindex"] {
        let response = client
            .post(format!("{base}{route}"))
            .body("x".repeat(1_048_577))
            .send()
            .unwrap();
        assert_eq!(response.status(), 413);
        assert!(response.json::<Value>().unwrap()["error"].is_string());
        let response = client
            .post(format!("{base}{route}"))
            .header("content-type", "application/json")
            .body("{")
            .send()
            .unwrap();
        assert_eq!(response.status(), 400);
    }
    for route in [
        "/v1/page?path=missing.md",
        "/v1/page?path=..%2Foutside.md",
        "/unknown",
    ] {
        let response = client.get(format!("{base}{route}")).send().unwrap();
        assert!(response.status().is_client_error());
        let body = response.text().unwrap();
        assert!(serde_json::from_str::<Value>(&body).unwrap()["error"].is_string());
        assert!(!body.contains(temp.path().to_str().unwrap()));
        assert!(!body.contains("os error"));
    }
    assert_eq!(
        client
            .get(format!("{base}/v1/search"))
            .send()
            .unwrap()
            .status(),
        405
    );
}
#[test]
fn http_rejects_non_loopback_at_startup_and_staged_unit_is_unprivileged() {
    let (temp, mut config) = setup();
    config.bind = "0.0.0.0:15830".parse().unwrap();
    assert!(thaladex_memory::http::router(config.clone()).is_err());
    let path = temp.path().join("bad-http.json");
    fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_thaladex-memory"))
        .arg(path)
        .arg("serve-http")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!config.state_root.exists());
    let unit = include_str!("../../../deploy/thaladex-memory-http.service");
    assert!(unit.contains("User=thaladex-memory\n"));
    assert!(unit.contains("Group=thaladex-memory\n"));
    assert!(unit.contains("serve-http"));
}
#[test]
fn hardlinked_read_pages_are_rejected() {
    let (_t, config) = setup();
    fs::hard_link(
        config.vault_root.join("rulebook.md"),
        config.vault_root.join("hard.md"),
    )
    .unwrap();
    assert!(mcp::call(&config, "read_page", &json!({"path":"hard.md"})).is_err());
    assert!(index::build(&config).is_err());
}

#[test]
fn dimension_and_model_changes_reembed_every_chunk() {
    let (_t, mut config) = setup();
    config.max_chunk_tokens = 8;
    config.chunk_overlap_tokens = 1;
    fs::write(config.vault_root.join("many.md"),"# A\none two three four five six seven eight nine ten eleven twelve\n## B\nanother section").unwrap();
    let a = Mock::vector(vec![1., 2.]);
    config.endpoints = vec![a.endpoint.clone()];
    let old = index::build(&config).unwrap();
    assert!(old.chunks.len() > old.pages.len());
    let b = Mock::vector(vec![1., 2., 3., 4.]);
    config.endpoints = vec![b.endpoint.clone()];
    let changed = index::build(&config).unwrap();
    assert_eq!(b.input_count(), changed.chunks.len() + 1);
    assert!(b.count() < changed.chunks.len() + 1, "expected batched HTTP requests");
    assert!(
        changed
            .chunks
            .iter()
            .all(|c| c.vector.as_ref().unwrap().len() == 4)
    );
    let before = b.input_count();
    config.model = "swap-again".into();
    let swapped = index::build(&config).unwrap();
    assert_eq!(b.input_count() - before, swapped.chunks.len() + 1);
}
#[test]
fn serialized_database_limit_failure_preserves_previous_generation() {
    let (_t, mut config) = setup();
    index::build(&config).unwrap();
    let bytes = fs::read(config.state_root.join("index.sqlite3")).unwrap();
    // Corpus fits this limit, but the complete SQLite database does not.
    config.max_index_bytes = 4096;
    assert!(index::build(&config).is_err());
    assert_eq!(
        bytes,
        fs::read(config.state_root.join("index.sqlite3")).unwrap()
    );
}

#[test]
fn http_config_defaults_and_validation_bounds() {
    let (temp, config) = setup();
    let mut legacy = serde_json::to_value(&config).unwrap();
    legacy.as_object_mut().unwrap().remove("api_key_env");
    legacy
        .as_object_mut()
        .unwrap()
        .remove("max_concurrent_http_requests");
    legacy
        .as_object_mut()
        .unwrap()
        .remove("http_request_timeout_secs");
    legacy
        .as_object_mut()
        .unwrap()
        .remove("max_http_connections");
    legacy.as_object_mut().unwrap().remove("max_vault_entries");
    // Both supported formats retain compatibility with older configuration files.
    for extension in ["json", "toml"] {
        let path = temp.path().join(format!("legacy.{extension}"));
        let text = if extension == "json" {
            serde_json::to_string(&legacy).unwrap()
        } else {
            toml::to_string(&legacy).unwrap()
        };
        fs::write(&path, text).unwrap();
        let loaded = Config::load(&path).unwrap();
        assert_eq!(loaded.max_concurrent_http_requests, 16);
        assert_eq!(loaded.http_request_timeout_secs, 30);
        assert_eq!(loaded.max_http_connections, 128);
        assert_eq!(loaded.max_vault_entries, 100_000);
    }
    for limit in [0, 1, 16, 256, 257, usize::MAX] {
        let mut candidate = config.clone();
        candidate.max_concurrent_http_requests = limit;
        assert_eq!(candidate.validate().is_ok(), (1..=256).contains(&limit));
        assert_eq!(
            thaladex_memory::http::router(candidate).is_ok(),
            (1..=256).contains(&limit)
        );
    }
    for limit in [0, 1, 128, 1024, 1025, usize::MAX] {
        let mut candidate = config.clone();
        candidate.max_http_connections = limit;
        assert_eq!(candidate.validate().is_ok(), (1..=1024).contains(&limit));
    }
    for limit in [0, 1, 100_000, 1_000_000, 1_000_001, usize::MAX] {
        let mut candidate = config.clone();
        candidate.max_vault_entries = limit;
        assert_eq!(
            candidate.validate().is_ok(),
            (1..=1_000_000).contains(&limit)
        );
    }
    for seconds in [0, 1, 30, 300, 301, u64::MAX] {
        let mut candidate = config.clone();
        candidate.http_request_timeout_secs = seconds;
        assert_eq!(candidate.validate().is_ok(), (1..=300).contains(&seconds));
        assert_eq!(
            thaladex_memory::http::router(candidate).is_ok(),
            (1..=300).contains(&seconds)
        );
    }
}

fn assert_http_error(response: reqwest::blocking::Response, status: u16) {
    assert_eq!(response.status(), status);
    assert_eq!(response.headers()["content-type"], "application/json");
    assert_eq!(
        response.json::<Value>().unwrap(),
        json!({"error":"Unable to complete request"})
    );
}
fn wait_http_status(client: &reqwest::blocking::Client, base: &str, status: u16) {
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    loop {
        let response = client.get(format!("{base}/health")).send().unwrap();
        if response.status() == status {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "expected HTTP {status}, got {}",
            response.status()
        );
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn search_query_length_is_enforced_before_embedding_on_http_and_mcp() {
    use thaladex_memory::search::MAX_QUERY_CHARS;
    let (temp, mut config) = setup();
    let backend = Mock::vector(vec![1., 2.]);
    config.endpoints = vec![backend.endpoint.clone()];
    let oversized = json!({"query": "界".repeat(MAX_QUERY_CHARS + 1)});
    assert!(mcp::call(&config, "search", &oversized).is_err());
    assert_eq!(backend.count(), 0);
    assert!(!config.state_root.exists());
    assert_eq!(
        mcp::tools()[0]["inputSchema"]["properties"]["query"]["maxLength"],
        MAX_QUERY_CHARS
    );

    let (_server, base) = start_http(&temp, &mut config);
    let client = reqwest::blocking::Client::new();
    let before = backend.count();
    assert_http_error(
        client
            .post(format!("{base}/v1/search"))
            .json(&oversized)
            .send()
            .unwrap(),
        400,
    );
    let response = mcp::dispatch(
        &config,
        &json!({
            "id": 1, "method": "tools/call",
            "params": {"name": "search", "arguments": oversized}
        }),
    )
    .unwrap();
    assert_eq!(response["result"]["isError"], true);
    assert_eq!(backend.count(), before);

    let boundary = json!({"query": "界".repeat(MAX_QUERY_CHARS)});
    assert!(mcp::call(&config, "search", &boundary).is_ok());
    assert_eq!(
        client
            .post(format!("{base}/v1/search"))
            .json(&boundary)
            .send()
            .unwrap()
            .status(),
        200,
    );
    assert_eq!(backend.count(), before + 2);
    assert!(
        backend
            .calls
            .lock()
            .unwrap()
            .iter()
            .rev()
            .take(2)
            .all(|call| call["input"] == boundary["query"])
    );
}

#[test]
fn embedding_query_semaphore_is_shared_by_http_and_mcp_and_survives_timeout() {
    use thaladex_memory::embedding::MAX_CONCURRENT_EMBEDDING_QUERIES;
    assert_eq!(MAX_CONCURRENT_EMBEDDING_QUERIES, 2);
    let (temp, mut config) = setup();
    let (http_entered_tx, http_entered_rx) = std::sync::mpsc::channel();
    let (http_release_tx, http_release_rx) = std::sync::mpsc::channel();
    let backend = Mock::with_gate(
        200,
        json!({"data":[{"embedding":[1.,2.]}]}),
        Some(MockGate {
            input: "held-http-query",
            entered: http_entered_tx,
            release: http_release_rx,
        }),
    );
    config.endpoints = vec![backend.endpoint.clone()];
    config.timeout_ms = 10_000;
    config.http_request_timeout_secs = 1;
    let (_server, base) = start_http(&temp, &mut config);
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let url = format!("{base}/v1/search");
    let http_client = client.clone();
    let http_url = url.clone();
    let http = thread::spawn(move || {
        http_client
            .post(http_url)
            .json(&json!({"query":"held-http-query"}))
            .send()
            .unwrap()
    });
    http_entered_rx
        .recv_timeout(Duration::from_secs(3))
        .unwrap();

    // A separate caller has its own mock endpoint but shares the same state
    // and semaphore with the HTTP child process.
    let (mcp_entered_tx, mcp_entered_rx) = std::sync::mpsc::channel();
    let (mcp_release_tx, mcp_release_rx) = std::sync::mpsc::channel();
    let mcp_backend = Mock::with_gate(
        200,
        json!({"data":[{"embedding":[1.,2.]}]}),
        Some(MockGate {
            input: "held-mcp-query",
            entered: mcp_entered_tx,
            release: mcp_release_rx,
        }),
    );
    let mut mcp_config = config.clone();
    mcp_config.endpoints = vec![mcp_backend.endpoint.clone()];
    let held_config = mcp_config.clone();
    let mcp = thread::spawn(move || {
        mcp::call(&held_config, "search", &json!({"query":"held-mcp-query"})).unwrap()
    });
    mcp_entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    let before = backend.count();
    let args = json!({"query":"Trammel"});
    assert_http_error(client.post(&url).json(&args).send().unwrap(), 503);
    assert!(mcp::call(&mcp_config, "search", &args).is_err());
    assert_http_error(http.join().unwrap(), 504);
    // The outer timeout must not release the query slot prematurely.
    assert_http_error(client.post(&url).json(&args).send().unwrap(), 503);
    assert_eq!(backend.count(), before);
    assert_eq!(mcp_backend.count(), 1);

    mcp_release_tx.send(()).unwrap();
    assert_eq!(mcp.join().unwrap()["mode"], "hybrid");
    http_release_tx.send(()).unwrap();
    // At least the MCP slot has now been returned and is usable by HTTP.
    assert_eq!(client.post(&url).json(&args).send().unwrap().status(), 200);
    assert_eq!(backend.count(), before + 1);
}

#[test]
fn http_blocking_search_timeout_retains_concurrency_slot() {
    let (temp, mut config) = setup();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let backend = Mock::with_gate(
        200,
        json!({"data":[{"embedding":[1.,2.]}]}),
        Some(MockGate {
            input: "blocked-http-search",
            entered: entered_tx,
            release: release_rx,
        }),
    );
    config.endpoints = vec![backend.endpoint.clone()];
    config.timeout_ms = 10_000;
    config.max_concurrent_http_requests = 1;
    config.http_request_timeout_secs = 1;
    let (_server, base) = start_http(&temp, &mut config);
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let url = format!("{base}/v1/search");
    let search_client = client.clone();
    let search = thread::spawn(move || {
        search_client
            .post(url)
            .json(&json!({"query":"blocked-http-search"}))
            .send()
            .unwrap()
    });
    entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    assert_http_error(
        client.post(format!("{base}/v1/reindex")).send().unwrap(),
        503,
    );
    assert_http_error(search.join().unwrap(), 504);
    // The HTTP deadline must not free a slot while its blocking worker remains active.
    assert_http_error(
        client
            .post(format!("{base}/v1/search"))
            .json(&json!({"query":"another"}))
            .send()
            .unwrap(),
        503,
    );
    release_tx.send(()).unwrap();
    wait_http_status(&client, &base, 200);
    assert_eq!(
        client
            .post(format!("{base}/v1/search"))
            .json(&json!({"query":"Trammel"}))
            .send()
            .unwrap()
            .status(),
        200
    );
}

#[test]
fn http_rebuild_routes_decline_busy_build_lock() {
    let (temp, mut config) = setup();
    config.max_concurrent_http_requests = 4;
    let (_server, base) = start_http(&temp, &mut config);
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    // An ordinary scheduled build owns the same lock used by both routes.
    let lock = fs::File::open(config.state_root.join("build.lock")).unwrap();
    fs2::FileExt::lock_exclusive(&lock).unwrap();
    for route in ["/v1/reindex", "/v1/sync"] {
        assert_http_error(client.post(format!("{base}{route}")).send().unwrap(), 503);
    }
    assert_eq!(
        client
            .get(format!("{base}/health"))
            .send()
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .get(format!("{base}/v1/recent"))
            .send()
            .unwrap()
            .status(),
        200
    );
    // A missing index uses the same admission policy through the read routes.
    let database = config.state_root.join("index.sqlite3");
    let saved = config.state_root.join("saved.sqlite3");
    fs::rename(&database, &saved).unwrap();
    assert_http_error(client.get(format!("{base}/v1/recent")).send().unwrap(), 503);
    fs::rename(saved, database).unwrap();
    fs2::FileExt::unlock(&lock).unwrap();
    for route in ["/v1/reindex", "/v1/sync"] {
        assert_eq!(
            client
                .post(format!("{base}{route}"))
                .send()
                .unwrap()
                .status(),
            200
        );
    }
}

#[test]
fn http_rebuild_retains_build_lock_until_background_work_finishes() {
    let (temp, mut config) = setup();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let backend = Mock::with_gate(
        200,
        json!({"data":[{"embedding":[1.,2.]}]}),
        Some(MockGate {
            input: "new note content",
            entered: entered_tx,
            release: release_rx,
        }),
    );
    config.endpoints = vec![backend.endpoint.clone()];
    config.timeout_ms = 10_000;
    config.http_request_timeout_secs = 1;
    let (_server, base) = start_http(&temp, &mut config);
    fs::write(config.vault_root.join("new.md"), "new note content").unwrap();
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let rebuild_client = client.clone();
    let url = format!("{base}/v1/reindex");
    let rebuild = thread::spawn(move || rebuild_client.post(url).send().unwrap());
    entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    assert_http_error(client.post(format!("{base}/v1/sync")).send().unwrap(), 503);
    assert_http_error(rebuild.join().unwrap(), 504);
    assert_http_error(client.post(format!("{base}/v1/sync")).send().unwrap(), 503);
    release_tx.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    loop {
        if index::load(&config).unwrap().pages.len() == 3 {
            break;
        }
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
    // A newly published index can become visible just before the lock drops.
    loop {
        let response = client.post(format!("{base}/v1/sync")).send().unwrap();
        if response.status() == 200 {
            break;
        }
        assert_http_error(response, 503);
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn mixed_vault_entries_respect_independent_traversal_budget() {
    let (_temp, mut config) = setup();
    fs::create_dir(config.vault_root.join("attachments")).unwrap();
    fs::write(config.vault_root.join("attachments/image.png"), b"example").unwrap();
    fs::create_dir(config.vault_root.join(".obsidian")).unwrap();
    fs::write(config.vault_root.join(".obsidian/settings.json"), b"{}").unwrap();
    config.max_snapshot_files = 2;
    config.max_vault_entries = 5;
    assert_eq!(index::build(&config).unwrap().pages.len(), 2);
    let previous = fs::read(config.state_root.join("index.sqlite3")).unwrap();
    config.max_vault_entries = 4;
    assert!(
        index::build(&config)
            .unwrap_err()
            .to_string()
            .contains("vault entry count limit")
    );
    assert_eq!(
        fs::read(config.state_root.join("index.sqlite3")).unwrap(),
        previous
    );
    assert_eq!(index::load(&config).unwrap().pages.len(), 2);
}

#[test]
fn http_idle_keepalive_releases_connection_slot() {
    let (temp, mut config) = setup();
    config.max_http_connections = 1;
    config.http_request_timeout_secs = 1;
    let (_server, base) = start_http(&temp, &mut config);
    let mut stream = std::net::TcpStream::connect(config.bind).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(4)))
        .unwrap();
    // Complete a normal request, then allow the idle keep-alive to expire.
    write!(stream, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
    let mut reader = BufReader::new(stream);
    let mut status = String::new();
    reader.read_line(&mut status).unwrap();
    assert!(status.starts_with("HTTP/1.1 200 "));
    let mut length = None;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).unwrap();
        if header == "\r\n" {
            break;
        }
        assert!(!header.is_empty());
        if let Some((key, value)) = header.split_once(':')
            && key.eq_ignore_ascii_case("content-length")
        {
            length = Some(value.trim().parse::<usize>().unwrap());
        }
    }
    let mut body = vec![0; length.unwrap()];
    reader.read_exact(&mut body).unwrap();
    let health_payload = serde_json::from_slice::<Value>(&body).unwrap();
    assert_eq!(health_payload["status"], json!("ok"));
    assert_eq!(health_payload["service"], json!("thaladex-memory"));
    assert_eq!(reader.read(&mut [0]).unwrap(), 0);
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(4))
        .build()
        .unwrap();
    assert_eq!(
        client
            .get(format!("{base}/health"))
            .send()
            .unwrap()
            .status(),
        200
    );
}

#[test]
fn http_slow_body_times_out_and_releases_slot() {
    let (temp, mut config) = setup();
    config.max_concurrent_http_requests = 1;
    config.http_request_timeout_secs = 1;
    let (_server, base) = start_http(&temp, &mut config);
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let mut stream = std::net::TcpStream::connect(config.bind).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    // Send an incomplete body and leave the connection open.
    write!(stream, "POST /v1/search HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\nExpect: 100-continue\r\nConnection: close\r\n\r\n").unwrap();
    let mut reader = BufReader::new(stream);
    // The interim response confirms body polling began with a permit held.
    let mut interim = String::new();
    reader.read_line(&mut interim).unwrap();
    assert_eq!(interim, "HTTP/1.1 100 Continue\r\n");
    interim.clear();
    reader.read_line(&mut interim).unwrap();
    assert_eq!(interim, "\r\n");
    reader.get_mut().write_all(b"{").unwrap();
    wait_http_status(&client, &base, 503);
    let mut status = String::new();
    reader.read_line(&mut status).unwrap();
    assert!(status.starts_with("HTTP/1.1 504 "), "{status}");
    let mut length = None;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).unwrap();
        if header == "\r\n" {
            break;
        }
        assert!(!header.is_empty());
        if let Some((key, value)) = header.split_once(':')
            && key.eq_ignore_ascii_case("content-length")
        {
            length = Some(value.trim().parse::<usize>().unwrap());
        }
    }
    let mut bytes = vec![0; length.unwrap()];
    reader.read_exact(&mut bytes).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap(),
        json!({"error":"Unable to complete request"})
    );
    wait_http_status(&client, &base, 200);
}

fn add_repo(temp: &tempfile::TempDir, config: &mut Config, name: &str) -> std::path::PathBuf {
    let repo = temp.path().join(name);
    fs::create_dir(&repo).unwrap();
    config.code_roots.push(repo.clone());
    repo
}

#[test]
fn code_roots_index_only_allowed_sources_with_exact_citations() {
    use thaladex_memory::chunk::Kind;
    let (temp, mut config) = setup();
    let first = add_repo(&temp, &mut config, "repo-one");
    let second = add_repo(&temp, &mut config, "repo-two");
    fs::create_dir(first.join("src")).unwrap();
    let source =
        "// preface\r\npub fn first() {\r\n    let exactneedle = 1;\r\n}\r\nfn second() {}\r\n";
    let rust_path = first.join("src/main.rs");
    fs::write(&rust_path, source).unwrap();
    for ext in ["py", "ts", "js", "md", "toml", "sh", "yml"] {
        fs::write(first.join(format!("sample.{ext}")), "allowlistedneedle\n").unwrap();
    }
    for ignored in [
        ".git",
        "target",
        "node_modules",
        ".venv",
        "__pycache__",
        ".hidden",
    ] {
        let dir = first.join("src").join(ignored);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("ignore.rs"), "ignoredneedle").unwrap();
    }
    // An ignored generated-directory symlink is pruned, not followed.
    std::os::unix::fs::symlink(first.join("src"), second.join("node_modules")).unwrap();
    for name in ["unsupported.txt", "unsupported.yaml", ".hidden.rs"] {
        fs::write(first.join(name), "ignoredneedle").unwrap();
    }
    fs::write(
        second.join("sample.md"),
        "---\nstatus: retired\n---\nallowlistedneedle\n[[rulebook]]",
    )
    .unwrap();
    let loaded = index::build(&config).unwrap();
    assert_eq!(
        loaded.pages.iter().filter(|p| p.kind == Kind::Code).count(),
        9
    );
    assert_eq!(
        loaded
            .pages
            .iter()
            .filter(|p| p.kind == Kind::Vault)
            .count(),
        2
    );
    assert!(
        loaded
            .edges
            .iter()
            .all(|edge| !edge.source.starts_with('/'))
    );
    let hits = mcp::call(
        &config,
        "search",
        &json!({"query":"exactneedle","kind":"code"}),
    )
    .unwrap();
    let hit = &hits["results"][0];
    assert_eq!(hit["path"], rust_path.to_str().unwrap());
    assert_eq!(hit["kind"], "code");
    assert_eq!(hit["citation"], format!("{}:2-4", rust_path.display()));
    assert_eq!(
        hit["excerpt"],
        "pub fn first() {\r\n    let exactneedle = 1;\r\n}"
    );
    assert_eq!(hit["heading_path"], "pub fn first() {");
    assert_eq!(hit["metadata"], Value::Null);
    let allowed = mcp::call(
        &config,
        "search",
        &json!({"query":"allowlistedneedle","kind":"code"}),
    )
    .unwrap();
    assert_eq!(allowed["results"].as_array().unwrap().len(), 8);
    let ignored = mcp::call(&config, "search", &json!({"query":"ignoredneedle"})).unwrap();
    assert_eq!(ignored["results"], json!([]));
    let recent = mcp::call(&config, "recent_changes", &json!({})).unwrap();
    assert_eq!(recent["results"].as_array().unwrap().len(), 2);
    assert!(mcp::call(&config, "read_page", &json!({"path":rust_path})).is_err());
}

#[test]
fn code_roots_skip_sensitive_files_before_snapshot_and_embedding() {
    let (temp, mut config) = setup();
    let repo = add_repo(&temp, &mut config, "repo");
    let backend = Mock::vector(vec![1., 2.]);
    config.endpoints = vec![backend.endpoint.clone()];
    let ordinary = repo.join("config.toml");
    fs::write(&ordinary, "ordinaryfixture").unwrap();
    for name in [
        ".env.sh",
        "app-secrets.toml",
        "SECRET.yml",
        "credentials-prod.md",
        "Credentials.yml",
        "id_rsa.sh",
        "id_ed25519.md",
        "client.key",
        "client.KEY.toml",
        "cert.pem",
        "cert.pem.md",
        "access.token",
        "access.token.sh",
    ] {
        fs::write(repo.join(name), "excludedfixture").unwrap();
    }
    let dir = repo.join("secrets");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("otherwise-allowed.rs"), "excludedfixture").unwrap();
    let loaded = index::build(&config).unwrap();
    assert_eq!(
        loaded
            .pages
            .iter()
            .filter(|p| p.kind == thaladex_memory::chunk::Kind::Code)
            .count(),
        1
    );
    assert!(
        loaded
            .pages
            .iter()
            .any(|p| p.path == ordinary.to_str().unwrap())
    );
    assert!(
        loaded
            .chunks
            .iter()
            .all(|chunk| !chunk.text.contains("excludedfixture"))
    );
    assert!(
        backend
            .calls
            .lock()
            .unwrap()
            .iter()
            .all(|call| !call["input"].as_str().unwrap().contains("excludedfixture"))
    );
    config.endpoints.clear();
    assert_eq!(
        mcp::call(
            &config,
            "search",
            &json!({"query":"excludedfixture","kind":"code"})
        )
        .unwrap()["results"],
        json!([])
    );
}

#[test]
fn old_code_root_generation_requires_rebuild_before_search() {
    let (temp, mut config) = setup();
    let repo = add_repo(&temp, &mut config, "repo");
    let old = repo.join("config.toml");
    fs::write(&old, "oldfixture").unwrap();
    index::build(&config).unwrap();
    let db = rusqlite::Connection::open(config.state_root.join("index.sqlite3")).unwrap();
    db.execute("DELETE FROM metadata WHERE key = 'code_root_policy'", [])
        .unwrap();
    drop(db);
    fs::rename(&old, repo.join("credentials.toml")).unwrap();
    assert!(index::load(&config).is_err());
    assert_eq!(
        mcp::call(
            &config,
            "search",
            &json!({"query":"oldfixture","kind":"code"})
        )
        .unwrap()["results"],
        json!([])
    );
    assert!(index::load(&config).is_ok());
}

#[test]
fn code_bm25_and_cosine_fuse_filtered_ranks_with_keyword_fallback() {
    let (temp, mut config) = setup();
    let repo = add_repo(&temp, &mut config, "repo");
    for (name, content) in [
        ("a-semantic.sh", "semantic only"),
        ("b-both.sh", "needle some other words"),
        ("c-lexical.sh", "needle needle needle needle"),
    ] {
        fs::write(repo.join(name), content).unwrap();
    }
    fs::write(
        config.vault_root.join("extra.md"),
        "needle needle needle needle needle",
    )
    .unwrap();
    let backend = Mock::vector(vec![1., 0.]);
    config.endpoints = vec![backend.endpoint.clone()];
    index::build(&config).unwrap();
    // Deterministic vectors give independent semantic and keyword rankings.
    let db = rusqlite::Connection::open(config.state_root.join("index.sqlite3")).unwrap();
    for (name, vector) in [("b-both.sh", [0.8_f32, 0.6]), ("c-lexical.sh", [0., 1.])] {
        let blob: Vec<_> = vector.into_iter().flat_map(f32::to_le_bytes).collect();
        db.execute(
            "UPDATE chunks SET vector=?1 WHERE path=?2",
            rusqlite::params![blob, repo.join(name).to_str().unwrap()],
        )
        .unwrap();
    }
    drop(db);
    let loaded = index::load(&config).unwrap();
    let lexical = thaladex_memory::store::lexical(&loaded, "needle").unwrap();
    let code_ranks: Vec<_> = lexical
        .iter()
        .filter_map(|(i, _)| {
            let c = &loaded.chunks[*i];
            (c.kind == thaladex_memory::chunk::Kind::Code).then(|| c.path.rsplit('/').next().unwrap())
        })
        .collect();
    assert_eq!(code_ranks, ["c-lexical.sh", "b-both.sh"]);
    let args = json!({"query":"needle", "kind":"code"});
    let result = mcp::call(&config, "search", &args).unwrap();
    assert_eq!(result["mode"], "hybrid");
    let hits = result["results"].as_array().unwrap();
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0]["path"], repo.join("b-both.sh").to_str().unwrap());
    assert!((hits[0]["score"].as_f64().unwrap() - 2.0 / 62.0).abs() < 1e-12);
    assert!(
        hits[1..]
            .iter()
            .all(|h| (h["score"].as_f64().unwrap() - 1.0 / 61.0).abs() < 1e-12)
    );
    assert!(
        hits.iter()
            .all(|h| h["kind"] == "code" && h["graph_expanded"] == false)
    );
    let lexical_only = mcp::call(&config, "search", &json!({"query":"needle", "kind":"code", "mode":"lexical"})).unwrap();
    assert_eq!(lexical_only["mode"], "keyword-only");
    assert_eq!(lexical_only["results"].as_array().unwrap().len(), 2);
    assert_eq!(lexical_only["results"][0]["path"], repo.join("c-lexical.sh").to_str().unwrap());
    config.endpoints.clear();
    let keyword = mcp::call(&config, "search", &args).unwrap();
    assert_eq!(keyword["mode"], "keyword-only");
    assert_eq!(
        keyword["results"][0]["path"],
        repo.join("c-lexical.sh").to_str().unwrap()
    );
    assert_eq!(keyword["results"].as_array().unwrap().len(), 2);
    // Raw FTS syntax is treated as plain search terms, not executable syntax.
    assert!(
        mcp::call(
            &config,
            "search",
            &json!({"query":"needle OR \"* (", "kind":"code"})
        )
        .is_ok()
    );
}

#[test]
fn kind_filter_http_and_mcp_default_all_and_validate_inputs() {
    let (temp, mut config) = setup();
    let repo = add_repo(&temp, &mut config, "repo");
    fs::write(repo.join("policy.py"), "def Trammel():\n    return 1\n").unwrap();
    let (_server, base) = start_http(&temp, &mut config);
    let client = reqwest::blocking::Client::new();
    for kind in [None, Some("all"), Some("vault"), Some("code")] {
        let mut args = json!({"query":"Trammel"});
        if let Some(kind) = kind {
            args["kind"] = json!(kind);
        }
        let mcp = mcp::call(&config, "search", &args).unwrap();
        let http: Value = client
            .post(format!("{base}/v1/search"))
            .json(&args)
            .send()
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .unwrap();
        // Recency weighting uses wall time, so compare result identity rather
        // than requiring scores computed in different seconds to be identical.
        assert_eq!(http["mode"], mcp["mode"]);
        let identities = |result: &Value| {
            result["results"]
                .as_array()
                .unwrap()
                .iter()
                .map(|hit| {
                    (
                        hit["citation"].clone(),
                        hit["kind"].clone(),
                        hit["graph_expanded"].clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(identities(&http), identities(&mcp));
        let hits = http["results"].as_array().unwrap();
        let vault = hits.iter().any(|h| h["kind"] == "vault");
        let code = hits.iter().any(|h| h["kind"] == "code");
        assert_eq!(vault, kind != Some("code"));
        assert_eq!(code, kind != Some("vault"));
        if kind == Some("vault") {
            assert!(hits.iter().any(|h| h["graph_expanded"] == true));
        }
    }
    for kind in [json!("unknown"), json!(null), json!(1)] {
        let args = json!({"query":"Trammel", "kind":kind});
        assert!(mcp::call(&config, "search", &args).is_err());
        assert_http_error(
            client
                .post(format!("{base}/v1/search"))
                .json(&args)
                .send()
                .unwrap(),
            400,
        );
    }
    let tools = mcp::tools();
    assert_eq!(
        tools[0]["inputSchema"]["properties"]["kind"]["enum"],
        json!(["all", "vault", "code"])
    );
}

#[test]
fn code_traversal_limits_share_budget_and_preserve_generation() {
    let (temp, mut config) = setup();
    let repo = add_repo(&temp, &mut config, "repo");
    let other = add_repo(&temp, &mut config, "repo-two");
    fs::write(repo.join("one.rs"), "fn one() {}").unwrap();
    fs::write(other.join("two.py"), "def two(): pass").unwrap();
    fs::create_dir(repo.join("target")).unwrap();
    for i in 0..10 {
        fs::write(repo.join(format!("target/{i}.rs")), "ignored").unwrap();
    }
    config.max_vault_entries = 7; // 2 Vault files, 2 repo roots, 2 source files, 1 pruned directory
    assert_eq!(index::build(&config).unwrap().pages.len(), 4);
    let db = config.state_root.join("index.sqlite3");
    let previous = fs::read(&db).unwrap();
    fs::write(other.join("attachment.bin"), "counted even if unsupported").unwrap();
    assert!(
        index::build(&config)
            .unwrap_err()
            .to_string()
            .contains("entry count limit")
    );
    assert_eq!(fs::read(&db).unwrap(), previous);
    fs::remove_file(other.join("attachment.bin")).unwrap();
    config.max_vault_entries = 100_000;
    config.max_snapshot_files = 3;
    assert!(
        index::build(&config)
            .unwrap_err()
            .to_string()
            .contains("snapshot file count limit")
    );
    assert_eq!(fs::read(&db).unwrap(), previous);
    config.max_snapshot_files = 10_000;
    let deep = (0..127).fold(repo.clone(), |p, _| p.join("d"));
    fs::create_dir_all(&deep).unwrap();
    fs::write(deep.join("boundary.rs"), "fn boundary() {}").unwrap();
    assert_eq!(index::build(&config).unwrap().pages.len(), 5);
    let previous = fs::read(&db).unwrap();
    fs::create_dir(deep.join("d")).unwrap();
    fs::write(deep.join("d/exceeds.rs"), "fn exceeds() {}").unwrap();
    assert!(
        index::build(&config)
            .unwrap_err()
            .to_string()
            .contains("depth limit")
    );
    assert_eq!(fs::read(&db).unwrap(), previous);
}

#[test]
fn code_roots_reject_links_and_overlaps_without_publishing() {
    use std::os::unix::fs::symlink;
    let (temp, mut config) = setup();
    let repo = add_repo(&temp, &mut config, "repo");
    fs::write(repo.join("file.rs"), "fn safe() {}").unwrap();
    index::build(&config).unwrap();
    let db = config.state_root.join("index.sqlite3");
    let previous = fs::read(&db).unwrap();
    let unrelated = temp.path().join("unrelated.rs");
    fs::write(&unrelated, "fn elsewhere() {}").unwrap();
    let link = repo.join("link.rs");
    symlink(&unrelated, &link).unwrap();
    assert!(index::build(&config).is_err());
    fs::remove_file(&link).unwrap();
    fs::hard_link(&unrelated, &link).unwrap();
    assert!(index::build(&config).is_err());
    fs::remove_file(&link).unwrap();
    let linked_root = temp.path().join("linked-repo");
    symlink(&repo, &linked_root).unwrap();
    config.code_roots.push(linked_root);
    assert!(index::build(&config).is_err());
    config.code_roots.pop();
    config.code_roots.push(config.state_root.clone());
    assert!(index::build(&config).is_err());
    config.code_roots.pop();
    config.code_roots.push(repo.clone());
    assert!(index::build(&config).is_err());
    assert_eq!(fs::read(&db).unwrap(), previous);
}

#[test]
fn legacy_schema_and_config_load_and_code_root_changes_rebuild_safely() {
    use thaladex_memory::chunk::Kind;
    let (temp, mut config) = setup();
    let mut legacy = serde_json::to_value(&config).unwrap();
    legacy.as_object_mut().unwrap().remove("code_roots");
    let legacy_config = temp.path().join("legacy.json");
    fs::write(&legacy_config, legacy.to_string()).unwrap();
    assert!(Config::load(&legacy_config).unwrap().code_roots.is_empty());
    let backend = Mock::vector(vec![1., 2.]);
    config.endpoints = vec![backend.endpoint.clone()];
    index::build(&config).unwrap();
    let db = rusqlite::Connection::open(config.state_root.join("index.sqlite3")).unwrap();
    db.execute_batch("ALTER TABLE pages DROP COLUMN kind; ALTER TABLE chunks DROP COLUMN kind; DELETE FROM metadata WHERE key='code_roots'; UPDATE metadata SET value='2' WHERE key='schema';").unwrap();
    drop(db);
    let old = index::load(&config).unwrap();
    assert_eq!(old.schema, 2);
    assert!(old.chunks.iter().all(|c| c.kind == Kind::Vault));
    assert_eq!(
        mcp::call(&config, "search", &json!({"query":"Trammel"})).unwrap()["results"][0]["path"],
        "rulebook.md"
    );
    let repo = add_repo(&temp, &mut config, "repo");
    fs::write(repo.join("file.rs"), "fn onlycode() {}").unwrap();
    assert!(index::load(&config).is_err());
    let before = backend.count();
    let next = index::build(&config).unwrap();
    assert_eq!(next.schema, 3);
    assert_eq!(backend.count() - before, 2); // dimension probe and new code chunk only
    assert!(next.chunks.iter().any(|c| c.kind == Kind::Code));
    config.code_roots.clear();
    assert!(index::load(&config).is_err());
    let result = mcp::call(
        &config,
        "search",
        &json!({"query":"onlycode", "kind":"code"}),
    )
    .unwrap();
    assert_eq!(result["results"], json!([]));
    assert!(
        index::load(&config)
            .unwrap()
            .chunks
            .iter()
            .all(|c| c.kind == Kind::Vault)
    );
}

#[test]
fn code_snapshot_byte_limits_fail_closed() {
    let (temp, mut config) = setup();
    let repo = add_repo(&temp, &mut config, "repo");
    fs::write(repo.join("file.sh"), "echo safe").unwrap();
    index::build(&config).unwrap();
    let db = config.state_root.join("index.sqlite3");
    let previous = fs::read(&db).unwrap();
    config.max_page_bytes = 256;
    fs::write(repo.join("large.rs"), "x".repeat(257)).unwrap();
    assert!(
        index::build(&config)
            .unwrap_err()
            .to_string()
            .contains("byte limit")
    );
    assert_eq!(fs::read(&db).unwrap(), previous);
    fs::remove_file(repo.join("large.rs")).unwrap();
    config.max_page_bytes = 1024;
    config.max_index_bytes = 1024;
    fs::write(repo.join("large.rs"), "x".repeat(1024)).unwrap();
    assert!(
        index::build(&config)
            .unwrap_err()
            .to_string()
            .contains("snapshot total byte limit")
    );
    assert_eq!(fs::read(&db).unwrap(), previous);
}

#[test]
fn missing_or_empty_fts_uses_vectors_without_breaking_search() {
    let (temp, mut config) = setup();
    let repo = add_repo(&temp, &mut config, "repo");
    fs::write(repo.join("file.rs"), "fn source() {}").unwrap();
    let backend = Mock::vector(vec![1., 0.]);
    config.endpoints = vec![backend.endpoint.clone()];
    index::build(&config).unwrap();
    let args = json!({"query":"unmatchedword","kind":"code"});
    let result = mcp::call(&config, "search", &args).unwrap();
    assert_eq!(result["mode"], "hybrid");
    assert_eq!(result["results"].as_array().unwrap().len(), 1);
    for sql in ["DELETE FROM chunks_fts", "DROP TABLE chunks_fts"] {
        let db = rusqlite::Connection::open(config.state_root.join("index.sqlite3")).unwrap();
        db.execute_batch(sql).unwrap();
        drop(db);
        let result = mcp::call(&config, "search", &args).unwrap();
        assert_eq!(result["mode"], "vector-only");
        assert_eq!(
            result["results"][0]["path"],
            repo.join("file.rs").to_str().unwrap()
        );
    }
}


#[test]
fn http_health_reports_service_and_sidecar_states() {
    let (temp, mut config) = setup();
    let (_server, base) = start_http(&temp, &mut config);
    let client = reqwest::blocking::Client::new();
    let body: Value = client
        .get(format!("{base}/health"))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(body["status"], json!("ok"));
    assert_eq!(body["service"], json!("thaladex-memory"));
    assert_eq!(body["version"], json!(env!("CARGO_PKG_VERSION")));
    assert_eq!(body["degraded"], json!(false));
    assert_eq!(body["sidecars"]["embeddings"], json!("unconfigured"));
    assert_eq!(body["sidecars"]["rerank"], json!("unconfigured"));
    assert_eq!(body["sidecars"]["llm"], json!("unconfigured"));

    // Configure an unreachable loopback embedding endpoint and verify degraded state
    let (temp_deg, mut cfg_deg) = setup();
    let dead_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_addr = dead_listener.local_addr().unwrap();
    drop(dead_listener);
    cfg_deg.endpoints = vec![format!("http://{dead_addr}/v1/embeddings")];
    cfg_deg.timeout_ms = 250;
    let (_server_deg, base_deg) = start_http(&temp_deg, &mut cfg_deg);
    let deg_body: Value = client
        .get(format!("{base_deg}/health"))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(deg_body["status"], json!("ok"));
    assert_eq!(deg_body["degraded"], json!(true));
    assert_eq!(deg_body["sidecars"]["embeddings"], json!("degraded"));

    // Configure a healthy mock embedding endpoint and verify healthy state
    let (temp_ok, mut cfg_ok) = setup();
    let mock = Mock::vector(vec![1.0, 0.0, 0.0]);
    cfg_ok.endpoints = vec![mock.endpoint.clone()];
    let (_server_ok, base_ok) = start_http(&temp_ok, &mut cfg_ok);
    let ok_body: Value = client
        .get(format!("{base_ok}/health"))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(ok_body["status"], json!("ok"));
    assert_eq!(ok_body["degraded"], json!(false));
    assert_eq!(ok_body["sidecars"]["embeddings"], json!("healthy"));
}
