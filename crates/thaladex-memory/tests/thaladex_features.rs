use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};
use tempfile::TempDir;
use thaladex_memory::{chunk, config::Config, http, index, mcp, memory};

fn spawn_server() -> (TempDir, String) {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let cfg = Config {
        vault_root: vault,
        state_root: state,
        endpoints: vec![],
        bind: addr,
        ..Config::default()
    };
    index::build(&cfg).unwrap();
    thread::spawn(move || {
        let _ = http::serve(cfg);
    });
    let base = format!("http://{addr}");
    let client = reqwest::blocking::Client::builder().no_proxy().build().unwrap();
    for _ in 0..40 {
        if client.get(format!("{base}/health")).send().is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    (dir, base)
}

#[test]
fn viewer_folio_bitemporal_redaction_and_why_empty_end_to_end() {
    let (_d, base) = spawn_server();
    let client = reqwest::blocking::Client::builder().no_proxy().build().unwrap();

    // 1. Embedded zero-CDN /viewer and /folio UIs
    for path in ["/", "/viewer", "/folio"] {
        let r = client.get(format!("{base}{path}")).send().unwrap();
        assert_eq!(r.status(), 200);
        let html = r.text().unwrap();
        assert!(!html.contains("https://cdn."));
        assert!(!html.contains("unpkg.com"));
    }

    // 2. Default cognitive layers (5 tiers)
    let layers: Value = client
        .get(format!("{base}/v1/memory/layers"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(layers["layers"].as_array().unwrap().len(), 5);

    // 3. Record episode + bi-temporal facts with supersession
    let ep: Value = client
        .post(format!("{base}/v1/memory/episodes"))
        .json(&json!({
            "layer": "knowledge_base",
            "corpus": "handbook",
            "title": "Overtime clause",
            "content": "Article 14 guarantees double time after 12 hours."
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let ep_id = ep["id"].as_i64().unwrap();

    let f1: Value = client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ep_id,
            "statement": "Overtime threshold is 10 hours.",
            "valid_from": "2025-01-01T00:00:00Z"
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let f1_id = f1["id"].as_i64().unwrap();

    let f2: Value = client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ep_id,
            "statement": "Double time applies after 12 hours under Article 14.",
            "valid_from": "2026-01-01T00:00:00Z",
            "supersedes_fact_id": f1_id
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert!(f2["citation"].as_str().unwrap().starts_with(&format!("episode:{ep_id}#fact:")));

    // Point-in-time query (as_of 2025) sees only f1
    let past: Value = client
        .get(format!("{base}/v1/memory/facts?layer=knowledge_base&as_of=2025-06-01T00:00:00Z"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(past["facts"].as_array().unwrap().len(), 1);
    assert_eq!(past["facts"][0]["id"].as_i64().unwrap(), f1_id);

    // 4. Pre-write secret redaction guard returns HTTP 422 REDACTION_BLOCKED
    let fake_key = format!("{}{}", "sk-", "9876543210abcdefghijklmno");
    let blocked = client
        .post(format!("{base}/v1/memory/episodes"))
        .json(&json!({
            "layer": "episodic",
            "corpus": "ops",
            "title": "Blocked secret",
            "content": format!("using {fake_key}")
        }))
        .send()
        .unwrap();
    assert_eq!(blocked.status(), 422);
    let bjson: Value = blocked.json().unwrap();
    assert_eq!(bjson["code"], "REDACTION_BLOCKED");

    // 5. Search with corpus boundary returns memory_records + cite_chips + null why_empty
    let sr: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "Article 14 double time",
            "layer": "knowledge_base",
            "corpus": "handbook"
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert!(sr["why_empty"].is_null());
    assert!(!sr["memory_records"].as_array().unwrap().is_empty());
    assert!(!sr["cite_chips"].as_array().unwrap().is_empty());

    // 6. Empty search returns explicit non-silent why_empty
    let er: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({"query": "nonexistent_entity_xyz", "corpus": "other_book"}))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(er["why_empty"], "empty_corpus");

    // 7. Folio audit ledger recorded writes, redaction_blocked, and searches
    let folio: Value = client
        .get(format!("{base}/v1/folio"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let actions: Vec<&str> = folio["entries"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["action"].as_str())
        .collect();
    assert!(actions.contains(&"episode_write"));
    assert!(actions.contains(&"fact_write"));
    assert!(actions.contains(&"redaction_blocked"));
    assert!(actions.contains(&"search"));

    // 8. Contextual breadcrumb helper preserves source + section header
    let bc = chunk::contextual_breadcrumb("docs/guide.md", "Setup > GPU", "body text");
    assert!(bc.starts_with("[source: docs/guide.md | section: Setup > GPU]\n"));
}

#[test]
fn security_audit_headers_xss_protection_and_ssrf_guards() {
    let cfg = Config::default();

    // 1. SSRF guards: cloud metadata must be rejected
    assert!(cfg.validate_endpoint("http://169.254.169.254/v1/embeddings").is_err());
    assert!(cfg.validate_rerank_endpoint("http://169.254.169.254/v1/rerank").is_err());
    assert!(cfg.validate_rerank_endpoint("http://metadata.google.internal/v1/rerank").is_err());
    assert!(cfg.validate_rerank_endpoint("http://127.0.0.1:5820/v1/rerank").is_ok());
    assert!(cfg.validate_endpoint("http://127.0.0.1:5820/v1/embeddings").is_ok());

    // 2. Secret in query parameter is rejected
    let secret_url = format!("https://service.local/callback?api_key={}{}", "sk-", "1234567890abcdefghijklmno");
    assert!(thaladex_memory::redaction::check_secrets(&secret_url).is_err());

    // 3. UI serves security headers
    let (_dir, base) = spawn_server();
    let client = reqwest::blocking::Client::builder().no_proxy().build().unwrap();

    let resp = client.get(format!("{base}/viewer")).send().unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    assert_eq!(resp.headers().get("x-frame-options").unwrap(), "DENY");
    assert_eq!(resp.headers().get("x-content-type-options").unwrap(), "nosniff");
    let csp = resp.headers().get("content-security-policy").unwrap().to_str().unwrap();
    assert!(csp.contains("default-src") && csp.contains("self"));
    let body = resp.text().unwrap();
    assert!(body.contains("function esc(s)"));
}

struct MockEmbedServer {
    endpoint: String,
    stop: Arc<AtomicBool>,
}

impl MockEmbedServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = stop.clone();

        thread::spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = Vec::new();
                        let mut tmp = [0u8; 4096];
                        let mut content_len = 0usize;
                        let mut header_end = None;
                        while let Ok(n) = stream.read(&mut tmp) {
                            if n == 0 {
                                break;
                            }
                            buf.extend_from_slice(&tmp[..n]);
                            if header_end.is_none()
                                && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                            {
                                header_end = Some(pos + 4);
                                let headers = String::from_utf8_lossy(&buf[..pos]);
                                for line in headers.lines() {
                                    if let Some(rest) = line.strip_prefix("Content-Length:")
                                        .or_else(|| line.strip_prefix("content-length:"))
                                    {
                                        content_len = rest.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                            if let Some(h) = header_end
                                && buf.len() >= h + content_len
                            {
                                break;
                            }
                        }
                        let body_slice = header_end
                            .map(|h| &buf[h..buf.len().min(h + content_len)])
                            .unwrap_or(&[]);
                        let req_json: Value =
                            serde_json::from_slice(body_slice).unwrap_or_else(|_| json!({}));
                        let input = req_json["input"]
                            .as_str()
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let model = req_json["model"]
                            .as_str()
                            .unwrap_or("nomic-embed-text");
                        let vec = if input.contains("thermal")
                            || input.contains("overheat")
                            || input.contains("cooling")
                        {
                            vec![0.98_f32, 0.10, 0.05]
                        } else if input.contains("network") || input.contains("firewall") {
                            vec![0.05_f32, 0.98, 0.10]
                        } else {
                            vec![0.10_f32, 0.10, 0.98]
                        };
                        let payload = json!({
                            "model": model,
                            "data": [{"embedding": vec}]
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            payload.len(),
                            payload
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            endpoint: format!("http://{addr}/v1/embeddings"),
            stop,
        }
    }
}

impl Drop for MockEmbedServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[test]
fn mcp_memory_tools_unified_search_and_redaction() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    fs::write(vault.join("guide.md"), "# Guide\nVault baseline doc.\n").unwrap();

    let cfg = Config {
        vault_root: vault,
        state_root: state,
        endpoints: vec![],
        ..Config::default()
    };
    index::build(&cfg).unwrap();

    // 1. Tool schema exposes search filters and all 4 memory tools
    let tool_list = mcp::tools();
    let tools = tool_list.as_array().unwrap();
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert!(names.contains(&"search"));
    assert!(names.contains(&"memory_add_episode"));
    assert!(names.contains(&"memory_add_fact"));
    assert!(names.contains(&"memory_consolidate"));
    assert!(names.contains(&"memory_layers"));
    let search_props = &tools[0]["inputSchema"]["properties"];
    assert!(search_props.get("layer").is_some());
    assert!(search_props.get("corpus").is_some());
    assert!(search_props.get("as_of").is_some());

    // 2. memory_layers
    let layers = mcp::call(&cfg, "memory_layers", &json!({})).unwrap();
    assert_eq!(layers["layers"].as_array().unwrap().len(), 5);

    // 3. memory_add_episode & memory_add_fact
    let ep = mcp::call(
        &cfg,
        "memory_add_episode",
        &json!({
            "layer": "semantic",
            "corpus": "ops",
            "title": "Echo tuning",
            "content": "Recorded Echo GPU settings."
        }),
    )
    .unwrap();
    let ep_id = ep["id"].as_i64().unwrap();
    assert_eq!(ep["source"], "mcp");

    let f1 = mcp::call(
        &cfg,
        "memory_add_fact",
        &json!({
            "episode_id": ep_id,
            "statement": "Echo power cap is 120W.",
            "valid_from": "2026-01-01T00:00:00Z"
        }),
    )
    .unwrap();
    let f1_id = f1["id"].as_i64().unwrap();

    let f2 = mcp::call(
        &cfg,
        "memory_add_fact",
        &json!({
            "episode_id": ep_id,
            "statement": "Echo host power cap is 130W.",
            "valid_from": "2026-06-01T00:00:00Z"
        }),
    )
    .unwrap();
    let f2_id = f2["id"].as_i64().unwrap();

    // 4. memory_consolidate dry-run then apply
    let dry = mcp::call(
        &cfg,
        "memory_consolidate",
        &json!({"layer": "semantic", "corpus": "ops", "apply": false}),
    )
    .unwrap();
    assert_eq!(dry["conflicts_detected"], 1);
    assert_eq!(dry["supersessions_applied"], 0);

    let applied = mcp::call(
        &cfg,
        "memory_consolidate",
        &json!({"layer": "semantic", "corpus": "ops", "apply": true}),
    )
    .unwrap();
    assert_eq!(applied["supersessions_applied"], 1);

    // 5. MCP search attaches memory_records and respects as_of history
    let march = mcp::call(
        &cfg,
        "search",
        &json!({
            "query": "Echo power cap",
            "layer": "semantic",
            "corpus": "ops",
            "as_of": "2026-03-01T00:00:00Z"
        }),
    )
    .unwrap();
    let march_facts: Vec<i64> = march["memory_records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["record_type"] == "fact")
        .filter_map(|r| r["id"].as_i64())
        .collect();
    assert_eq!(march_facts, vec![f1_id]);
    assert!(march["why_empty"].is_null());

    let july = mcp::call(
        &cfg,
        "search",
        &json!({
            "query": "Echo power cap",
            "layer": "semantic",
            "corpus": "ops",
            "as_of": "2026-07-01T00:00:00Z"
        }),
    )
    .unwrap();
    let july_facts: Vec<i64> = july["memory_records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["record_type"] == "fact")
        .filter_map(|r| r["id"].as_i64())
        .collect();
    assert_eq!(july_facts, vec![f2_id]);

    // 6. Redaction guard blocks secrets via MCP tools
    let fake_key = format!("{}{}", "sk-", "1234567890abcdefghijklmno");
    let blocked_call = mcp::call(
        &cfg,
        "memory_add_fact",
        &json!({
            "episode_id": ep_id,
            "statement": format!("API token is {fake_key}")
        }),
    );
    assert!(memory::is_redaction_blocked(&blocked_call.unwrap_err()).is_some());

    let dispatch_resp = mcp::dispatch(
        &cfg,
        &json!({
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "memory_add_episode",
                "arguments": {
                    "title": "Secret",
                    "content": format!("leak {fake_key}")
                }
            }
        }),
    )
    .unwrap();
    assert_eq!(dispatch_resp["result"]["isError"], true);
    assert!(
        dispatch_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("REDACTION_BLOCKED")
    );
}

#[test]
fn http_consolidate_hybrid_embedding_and_reindex_backfill() {
    let embed_mock = MockEmbedServer::start();
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let cfg = Config {
        vault_root: vault,
        state_root: state.clone(),
        endpoints: vec![embed_mock.endpoint.clone()],
        bind: addr,
        ..Config::default()
    };
    index::build(&cfg).unwrap();

    // Seed an un-embedded episode + fact directly to verify /v1/reindex backfill.
    {
        let store = memory::MemoryStore::open(&state).unwrap();
        let ep = store
            .add_episode(&memory::NewEpisode {
                layer: "knowledge_base".into(),
                corpus: "ops".into(),
                title: "Firewall baseline".into(),
                content: "Network firewall rules deny raw LAN ports.".into(),
                source: "seed".into(),
            })
            .unwrap();
        store
            .add_fact(&memory::NewFact {
                episode_id: ep.id,
                statement: "Network firewall blocks unproxied LAN ports.".into(),
                ..Default::default()
            })
            .unwrap();
    }

    thread::spawn(move || {
        let _ = http::serve(cfg);
    });
    let base = format!("http://{addr}");
    let client = reqwest::blocking::Client::builder().no_proxy().build().unwrap();
    for _ in 0..40 {
        if client.get(format!("{base}/health")).send().is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }

    // 1. /v1/reindex backfills missing memory vectors
    let reindex: Value = client
        .post(format!("{base}/v1/reindex"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(reindex["ok"], true);
    assert!(reindex["memory_embedded"].as_u64().unwrap() >= 2);

    // 2. Write episode & facts via HTTP (auto-embedded)
    let ep: Value = client
        .post(format!("{base}/v1/memory/episodes"))
        .json(&json!({
            "layer": "procedural",
            "corpus": "gpu",
            "title": "Cooling notes",
            "content": "Thermal guardrails for blower cards."
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let ep_id = ep["id"].as_i64().unwrap();

    let f1: Value = client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ep_id,
            "statement": "Warp thermal ceiling is 78C.",
            "valid_from": "2026-01-01T00:00:00Z"
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let f2: Value = client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ep_id,
            "statement": "Warp node thermal ceiling is 82C.",
            "valid_from": "2026-06-01T00:00:00Z"
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let f1_id = f1["id"].as_i64().unwrap();
    let f2_id = f2["id"].as_i64().unwrap();

    // 3. POST /v1/memory/consolidate detects & applies contradiction supersession
    let report: Value = client
        .post(format!("{base}/v1/memory/consolidate"))
        .json(&json!({"layer": "procedural", "corpus": "gpu", "apply": true}))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(report["conflicts_detected"], 1);
    assert_eq!(report["supersessions_applied"], 1);
    assert_eq!(report["conflicts"][0]["older_fact_id"], f1_id);
    assert_eq!(report["conflicts"][0]["newer_fact_id"], f2_id);

    // 4. POST /v1/search executes hybrid memory search with query vector (zero lexical overlap!)
    let search_resp: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "overheat protection",
            "layer": "procedural",
            "corpus": "gpu"
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let mems = search_resp["memory_records"].as_array().unwrap();
    assert!(!mems.is_empty());
    assert_eq!(mems[0]["retrieval_mode"], "hybrid");
    assert_eq!(mems[0]["id"].as_i64().unwrap(), f2_id);

    // 5. GET /v1/memory/graph returns entity nodes and mentions/triple edges
    let graph: Value = client
        .get(format!("{base}/v1/memory/graph?layer=procedural&corpus=gpu"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert!(
        graph["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n["kind"] == "entity" && n["canonical_name"] == "warp")
    );
    assert!(
        graph["edges"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "triple")
    );
}

