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



fn spawn_server_with_config(mut cfg: Config) -> (String, Config) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    cfg.bind = addr;
    index::build(&cfg).unwrap();
    let server_cfg = cfg.clone();
    thread::spawn(move || {
        let _ = http::serve(server_cfg);
    });
    let base = format!("http://{addr}");
    let client = reqwest::blocking::Client::builder().no_proxy().build().unwrap();
    for _ in 0..40 {
        if client.get(format!("{base}/health")).send().is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    (base, cfg)
}

fn spawn_mock_rerank_server(
    mode: &'static str,
    max_requests: usize,
) -> (
    String,
    std::sync::Arc<std::sync::Mutex<Vec<Value>>>,
    thread::JoinHandle<()>,
) {
    use std::io::{BufRead, BufReader, Read, Write};

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let cap_clone = captured.clone();
    let handle = thread::spawn(move || {
        for _ in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut content_len = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_len = rest.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0u8; content_len];
            let _ = reader.read_exact(&mut body);
            let req_json: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            cap_clone.lock().unwrap().push(req_json.clone());

            let (status, payload) = match mode {
                "reorder" => {
                    let docs = req_json["documents"]
                        .as_array()
                        .cloned()
                        .unwrap_or_default();
                    let mut scored = Vec::new();
                    for (idx, doc) in docs.iter().enumerate() {
                        let text = doc.as_str().unwrap_or("");
                        let score = if text.contains("delta_doc_marker") {
                            0.98
                        } else if text.contains("gamma_doc_marker") {
                            0.85
                        } else if text.contains("beta_doc_marker") {
                            0.40
                        } else {
                            0.10
                        };
                        scored.push(json!({"index": idx, "relevance_score": score}));
                    }
                    ("200 OK", json!({"results": scored}).to_string())
                }
                "malformed" => ("200 OK", "{not valid json".to_string()),
                _ => ("500 Internal Server Error", "internal error".to_string()),
            };
            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    (format!("http://{addr}/v1/rerank"), captured, handle)
}

#[test]
fn multi_hop_ppr_retrieves_two_and_three_hop_pages_over_http_and_mcp() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    fs::write(vault.join("a.md"), "# Origin\nquasar_chain_anchor [[b]]").unwrap();
    fs::write(vault.join("b.md"), "# Hop One\nlinks onward to [[c]]").unwrap();
    fs::write(vault.join("c.md"), "# Hop Two\nlinks onward to [[d]]").unwrap();
    fs::write(vault.join("d.md"), "# Hop Three\ndeep target leaf").unwrap();
    fs::write(vault.join("island.md"), "# Island\ndisconnected note").unwrap();

    let cfg = Config {
        vault_root: vault,
        state_root: state,
        ..Config::default()
    };
    let (base, cfg) = spawn_server_with_config(cfg);

    let mcp_res = thaladex_memory::mcp::call(
        &cfg,
        "search",
        &json!({"query": "quasar_chain_anchor", "limit": 10}),
    )
    .unwrap();
    let client = reqwest::blocking::Client::builder().no_proxy().build().unwrap();
    let http_res: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({"query": "quasar_chain_anchor", "limit": 10}))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();

    for res in [&mcp_res, &http_res] {
        assert_eq!(res["reranked"], false);
        let hits = res["results"].as_array().unwrap();
        assert_eq!(hits[0]["path"], "a.md");
        assert_eq!(hits[0]["graph_expanded"], false);

        let b = hits.iter().find(|h| h["path"] == "b.md").expect("1-hop b.md");
        let c = hits.iter().find(|h| h["path"] == "c.md").expect("2-hop c.md");
        let d = hits.iter().find(|h| h["path"] == "d.md").expect("3-hop d.md");
        assert!(hits.iter().all(|h| h["path"] != "island.md"));

        assert_eq!(b["hop_distance"], 1);
        assert_eq!(b["graph_path"], json!(["a.md", "b.md"]));
        assert_eq!(c["hop_distance"], 2);
        assert_eq!(c["graph_path"], json!(["a.md", "b.md", "c.md"]));
        assert_eq!(d["hop_distance"], 3);
        assert_eq!(d["graph_path"], json!(["a.md", "b.md", "c.md", "d.md"]));
        assert!(b["score"].as_f64().unwrap() > c["score"].as_f64().unwrap());
        assert!(c["score"].as_f64().unwrap() > d["score"].as_f64().unwrap());
        assert!(d["score"].as_f64().unwrap() > 0.0);
    }

    let limited = thaladex_memory::mcp::call(
        &cfg,
        "search",
        &json!({"query": "quasar_chain_anchor", "limit": 2}),
    )
    .unwrap();
    let expanded: Vec<&Value> = limited["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|h| h["graph_expanded"] == true)
        .collect();
    assert_eq!(expanded.len(), 2);
    assert_eq!(expanded[0]["path"], "b.md");
    assert_eq!(expanded[1]["path"], "c.md");
}

#[test]
fn stage2_cross_encoder_reranker_reorders_and_fails_open() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    // Give alpha and beta higher salience so Stage-1 RRF ranks alpha > beta > gamma > delta.
    fs::write(
        vault.join("alpha.md"),
        "---\nsalience: 4.5\n---\n# Alpha\nrerank_shared_term alpha_doc_marker",
    )
    .unwrap();
    fs::write(
        vault.join("beta.md"),
        "---\nsalience: 3.0\n---\n# Beta\nrerank_shared_term beta_doc_marker",
    )
    .unwrap();
    fs::write(
        vault.join("gamma.md"),
        "---\nsalience: 1.5\n---\n# Gamma\nrerank_shared_term gamma_doc_marker",
    )
    .unwrap();
    fs::write(
        vault.join("delta.md"),
        "---\nsalience: 0.5\n---\n# Delta\nrerank_shared_term delta_doc_marker",
    )
    .unwrap();

    // Baseline without reranker: Stage-1 order must put alpha first, beta second.
    let base_cfg = Config {
        vault_root: vault.clone(),
        state_root: state.clone(),
        ..Config::default()
    };
    index::build(&base_cfg).unwrap();
    let baseline = thaladex_memory::mcp::call(
        &base_cfg,
        "search",
        &json!({"query": "rerank_shared_term", "limit": 2}),
    )
    .unwrap();
    assert_eq!(baseline["reranked"], false);
    let baseline_paths: Vec<&str> = baseline["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["path"].as_str().unwrap())
        .collect();
    assert_eq!(baseline_paths, vec!["alpha.md", "beta.md"]);
    assert!(baseline["results"][0].get("rerank_score").is_none());

    // (a) Active loopback mock /v1/rerank server over-fetches all 4 candidates and reorders delta, gamma to top 2.
    let (rerank_ep, captured, handle) = spawn_mock_rerank_server("reorder", 2);
    let rerank_cfg = Config {
        vault_root: vault.clone(),
        state_root: state.clone(),
        rerank_endpoint: Some(rerank_ep),
        rerank_model: None,
        ..Config::default()
    };
    let (http_base, rerank_cfg) = spawn_server_with_config(rerank_cfg);

    let mcp_reranked = thaladex_memory::mcp::call(
        &rerank_cfg,
        "search",
        &json!({"query": "rerank_shared_term", "limit": 2}),
    )
    .unwrap();
    let client = reqwest::blocking::Client::builder().no_proxy().build().unwrap();
    let http_reranked: Value = client
        .post(format!("{http_base}/v1/search"))
        .json(&json!({"query": "rerank_shared_term", "limit": 2}))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    handle.join().unwrap();

    for res in [&mcp_reranked, &http_reranked] {
        assert_eq!(res["reranked"], true);
        let hits = res["results"].as_array().unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0]["path"], "delta.md");
        assert_eq!(hits[0]["rerank_score"], 0.98);
        assert_eq!(hits[1]["path"], "gamma.md");
        assert_eq!(hits[1]["rerank_score"], 0.85);
    }
    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0]["model"], "bge-reranker");
    assert_eq!(reqs[0]["documents"].as_array().unwrap().len(), 4);
    assert_eq!(reqs[0]["top_n"], 2);

    // (b) Fail-open cases: SSRF metadata, untrusted host, unreachable loopback port, and malformed server.
    let closed_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let closed_addr = closed_listener.local_addr().unwrap();
    drop(closed_listener);
    let (bad_ep, _bad_cap, bad_handle) = spawn_mock_rerank_server("malformed", 1);

    // SSRF metadata and untrusted rerank hosts fail closed at Config::validate() in mcp::call,
    // while search_with_config still fails open defensively if called directly.
    let loaded_idx = index::load(&base_cfg).unwrap();
    for ep in [
        "http://169.254.169.254/v1/rerank",
        "https://untrusted.example/v1/rerank",
    ] {
        let cfg = Config {
            vault_root: vault.clone(),
            state_root: state.clone(),
            rerank_endpoint: Some(ep.to_string()),
            timeout_ms: 500,
            ..Config::default()
        };
        assert!(
            thaladex_memory::mcp::call(
                &cfg,
                "search",
                &json!({"query": "rerank_shared_term", "limit": 2}),
            )
            .is_err()
        );
        let direct = thaladex_memory::search::search_with_config(
            &loaded_idx,
            &cfg,
            &thaladex_memory::embedding::Embedder::new(&base_cfg).unwrap(),
            "rerank_shared_term",
            2,
            &thaladex_memory::search::SearchOptions::default(),
        )
        .unwrap();
        assert_eq!(direct["reranked"], false);
        let paths: Vec<&str> = direct["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| h["path"].as_str().unwrap())
            .collect();
        assert_eq!(paths, baseline_paths);
        assert!(direct["results"][0].get("rerank_score").is_none());
    }

    // Reachable/valid loopback rerank endpoints that are offline or return malformed payloads fail open.
    for ep in [format!("http://{closed_addr}/v1/rerank"), bad_ep] {
        let cfg = Config {
            vault_root: vault.clone(),
            state_root: state.clone(),
            rerank_endpoint: Some(ep),
            timeout_ms: 500,
            ..Config::default()
        };
        let res = thaladex_memory::mcp::call(
            &cfg,
            "search",
            &json!({"query": "rerank_shared_term", "limit": 2}),
        )
        .unwrap();
        assert_eq!(res["reranked"], false);
        let paths: Vec<&str> = res["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| h["path"].as_str().unwrap())
            .collect();
        assert_eq!(paths, baseline_paths);
        assert!(res["results"][0].get("rerank_score").is_none());
    }
    bad_handle.join().unwrap();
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


#[test]
fn memory_records_stage2_reranker_reorders_and_fails_open() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    // Local loopback mock /v1/rerank that prefers documents mentioning "TARGET_WINNER".
    let rerank_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let rerank_addr = rerank_listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_clone = stop.clone();
    let rerank_thread = thread::spawn(move || {
        rerank_listener.set_nonblocking(true).unwrap();
        while !stop_clone.load(Ordering::Relaxed) {
            match rerank_listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = vec![0u8; 65536];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let body_str = req_str.split("\r\n\r\n").nth(1).unwrap_or("{}");
                    let req_json: Value = serde_json::from_str(body_str).unwrap_or(json!({}));
                    let docs = req_json["documents"]
                        .as_array()
                        .cloned()
                        .unwrap_or_default();
                    let mut results = Vec::new();
                    for (idx, doc) in docs.iter().enumerate() {
                        let text = doc.as_str().unwrap_or("");
                        let score = if text.contains("TARGET_WINNER") {
                            0.99
                        } else {
                            0.10 + (idx as f64) * 0.001
                        };
                        results.push(json!({"index": idx, "relevance_score": score}));
                    }
                    let resp_body = json!({"results": results}).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    let cfg = Config {
        vault_root: vault.clone(),
        state_root: state.clone(),
        endpoints: vec![],
        rerank_endpoint: Some(format!("http://{rerank_addr}/v1/rerank")),
        rerank_model: Some("bge-reranker-v2".into()),
        bind: addr,
        ..Config::default()
    };
    index::build(&cfg).unwrap();

    let store = memory::MemoryStore::open(&state).unwrap();
    let ep = store
        .add_episode(&memory::NewEpisode {
            layer: "semantic".into(),
            corpus: "rerank_mem".into(),
            title: "Telemetry notes".into(),
            content: "Baseline container.".into(),
            source: "test".into(),
        })
        .unwrap();
    let _f_decoy = store
        .add_fact(&memory::NewFact {
            episode_id: ep.id,
            statement: "Zephyr cluster latency latency latency metrics baseline.".into(),
            confidence: 0.99,
            ..Default::default()
        })
        .unwrap();
    let f_winner = store
        .add_fact(&memory::NewFact {
            episode_id: ep.id,
            statement: "Zephyr TARGET_WINNER latency root cause fix.".into(),
            confidence: 0.50,
            ..Default::default()
        })
        .unwrap();
    drop(store);

    let cfg_clone = cfg.clone();
    thread::spawn(move || {
        let _ = http::serve(cfg_clone);
    });
    let base = format!("http://{addr}");
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    for _ in 0..40 {
        if client.get(format!("{base}/health")).send().is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }

    // 1. Online reranker promotes f_winner to rank #1 with rerank_score and memory_reranked: true.
    let resp: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "Zephyr latency",
            "layer": "semantic",
            "corpus": "rerank_mem",
            "limit": 2
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(resp["memory_reranked"], true);
    let mems = resp["memory_records"].as_array().unwrap();
    assert!(!mems.is_empty());
    assert_eq!(mems[0]["id"].as_i64().unwrap(), f_winner.id);
    assert!((mems[0]["rerank_score"].as_f64().unwrap() - 0.99).abs() < 1e-6);

    // 2. Stop mock reranker -> fails open gracefully preserving Stage-1 order with memory_reranked: false.
    stop.store(true, Ordering::Relaxed);
    let _ = rerank_thread.join();

    let fallback: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "Zephyr latency",
            "layer": "semantic",
            "corpus": "rerank_mem",
            "limit": 2
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(fallback["memory_reranked"], false);
    assert!(!fallback["memory_records"].as_array().unwrap().is_empty());
    assert!(fallback["memory_records"][0].get("rerank_score").is_none());
}

#[test]
fn cognitive_llm_extract_sleep_blocks_batch_and_temporal_hints_end_to_end() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    // Local loopback mock /v1/chat/completions handling both OpenIE extraction and sleep reflection.
    let llm_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let llm_addr = llm_listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_clone = stop.clone();
    let fake_leaked = format!("{}{}", "sk-", "9999999999abcdefghijklmnop");
    let fake_leaked_srv = fake_leaked.clone();

    let llm_thread = thread::spawn(move || {
        llm_listener.set_nonblocking(true).unwrap();
        while !stop_clone.load(Ordering::Relaxed) {
            match llm_listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = vec![0u8; 65536];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let body_str = req_str.split("\r\n\r\n").nth(1).unwrap_or("{}");
                    let req_json: Value = serde_json::from_str(body_str).unwrap_or(json!({}));
                    let sys = req_json["messages"][0]["content"].as_str().unwrap_or("");
                    let usr = req_json["messages"][1]["content"].as_str().unwrap_or("");

                    let content = if sys.contains("OpenIE") {
                        // Return one valid fact and one secret-tainted fact (which MUST be redacted).
                        json!({
                            "facts": [
                                {
                                    "statement": "Orion gateway routes TLS traffic on port 443.",
                                    "subject": "Orion",
                                    "predicate": "tls_port",
                                    "object": "443",
                                    "aliases": ["orion-edge"],
                                    "layer": "semantic",
                                    "confidence": 0.93
                                },
                                {
                                    "statement": format!("Orion token is {}", fake_leaked_srv),
                                    "subject": "Orion",
                                    "predicate": "token",
                                    "object": "secret",
                                    "confidence": 0.9
                                }
                            ]
                        })
                        .to_string()
                    } else {
                        // Sleep consolidation reflection: detect paraphrased contradiction between oldest two active facts.
                        let facts: Vec<Value> = serde_json::from_str(usr).unwrap_or_default();
                        let mut contradictions = Vec::new();
                        let mut reflections = Vec::new();
                        let old_f = facts
                            .iter()
                            .find(|f| f["statement"].as_str().unwrap_or("").contains("legacy_512"));
                        let new_f = facts
                            .iter()
                            .find(|f| f["statement"].as_str().unwrap_or("").contains("upgraded_1024"));
                        if let (Some(o), Some(n)) = (old_f, new_f) {
                            let oid = o["id"].as_i64().unwrap();
                            let nid = n["id"].as_i64().unwrap();
                            contradictions.push(json!({
                                "older_fact_id": oid,
                                "newer_fact_id": nid,
                                "reason": "Paraphrased buffer ceiling increased from 512 to 1024"
                            }));
                            reflections.push(json!({
                                "statement": "Orion buffer capacity has doubled to 1024 slots.",
                                "layer": "procedural",
                                "source_fact_ids": [nid],
                                "confidence": 0.92
                            }));
                        }
                        json!({
                            "contradictions": contradictions,
                            "reflections": reflections
                        })
                        .to_string()
                    };

                    let resp_body = json!({
                        "choices": [{"message": {"content": content}}]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    let cfg = Config {
        vault_root: vault.clone(),
        state_root: state.clone(),
        endpoints: vec![],
        llm_endpoint: Some(format!("http://{llm_addr}/v1/chat/completions")),
        llm_model: Some("local-llm".into()),
        bind: addr,
        ..Config::default()
    };
    index::build(&cfg).unwrap();

    let cfg_srv = cfg.clone();
    thread::spawn(move || {
        let _ = http::serve(cfg_srv);
    });
    let base = format!("http://{addr}");
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    for _ in 0..40 {
        if client.get(format!("{base}/health")).send().is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }

    // 1. POST /v1/memory/episodes with extract: true persists clean fact and blocks secret fact.
    let ep_resp: Value = client
        .post(format!("{base}/v1/memory/episodes"))
        .json(&json!({
            "layer": "semantic",
            "corpus": "cog_e2e",
            "title": "Orion TLS config",
            "content": "Orion gateway handles TLS on 443.",
            "extract": true
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let extracted = ep_resp["extracted_facts"].as_array().unwrap();
    assert_eq!(extracted.len(), 1);
    assert!(
        extracted[0]["statement"]
            .as_str()
            .unwrap()
            .contains("port 443")
    );

    // 2. Transactional Batch Ingest (POST /v1/memory/ingest/batch) with bi-temporal facts
    //    using differing phrasings for paraphrased contradiction + temporal hint test.
    let batch_resp = client
        .post(format!("{base}/v1/memory/ingest/batch"))
        .json(&json!({
            "episodes": [{
                "layer": "semantic",
                "corpus": "cog_e2e",
                "title": "Buffer timeline",
                "content": "Historical buffer sizing.",
                "facts": [
                    {
                        "statement": "Orion queue cap is legacy_512 slots.",
                        "valid_from": "2025-01-01T00:00:00Z"
                    },
                    {
                        "statement": "Maximum Orion ring capacity became upgraded_1024 slots.",
                        "valid_from": "2025-07-01T00:00:00Z"
                    }
                ]
            }]
        }))
        .send()
        .unwrap();
    assert_eq!(batch_resp.status(), 201);
    let batch_json: Value = batch_resp.json().unwrap();
    assert_eq!(batch_json["episodes_created"], 1);
    assert_eq!(batch_json["facts_created"], 2);
    let old_fact_id = batch_json["facts"][0]["id"].as_i64().unwrap();
    let new_fact_id = batch_json["facts"][1]["id"].as_i64().unwrap();

    // 3. POST /v1/memory/sleep resolves paraphrased contradiction + records cited reflection!
    let sleep_json: Value = client
        .post(format!("{base}/v1/memory/sleep"))
        .json(&json!({
            "layer": "semantic",
            "corpus": "cog_e2e",
            "apply": true
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(sleep_json["llm_used"], true);
    assert_eq!(sleep_json["semantic_supersessions_applied"], 1);
    assert_eq!(sleep_json["reflections_created"].as_array().unwrap().len(), 1);

    // 4. Natural-language temporal query hinting:
    //    - Without auto_temporal: inferred_as_of is populated, does NOT restrict results.
    let no_auto: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "Orion capacity in March 2025",
            "layer": "semantic",
            "corpus": "cog_e2e"
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(no_auto["inferred_as_of"], "2025-03-31T23:59:59.000000000Z");
    let no_auto_ids: Vec<i64> = no_auto["memory_records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|h| h["record_type"] == "fact")
        .filter_map(|h| h["id"].as_i64())
        .collect();
    assert!(no_auto_ids.contains(&new_fact_id));

    //    - With auto_temporal: true -> automatically applies inferred_as_of (March 2025 sees old_fact_id only!).
    let with_auto: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "Orion capacity in March 2025",
            "layer": "semantic",
            "corpus": "cog_e2e",
            "auto_temporal": true
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(with_auto["inferred_as_of"], "2025-03-31T23:59:59.000000000Z");
    let auto_fact_ids: Vec<i64> = with_auto["memory_records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|h| h["record_type"] == "fact")
        .filter_map(|h| h["id"].as_i64())
        .collect();
    assert!(auto_fact_ids.contains(&old_fact_id));
    assert!(!auto_fact_ids.contains(&new_fact_id));

    // 5. Core Memory Blocks HTTP PUT/GET + 409 Conflict + 422 Redaction + MCP tools
    let b1: Value = client
        .put(format!("{base}/v1/memory/blocks"))
        .json(&json!({
            "namespace": "fleet",
            "block_key": "operator_rules",
            "content": "Always bind dashboards to loopback behind Beacon.",
            "max_chars": 1024,
            "expected_version": 0
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(b1["version"], 1);

    // Stale version returns HTTP 409 CONFLICT
    let conflict_resp = client
        .put(format!("{base}/v1/memory/blocks"))
        .json(&json!({
            "namespace": "fleet",
            "block_key": "operator_rules",
            "content": "Conflicting write.",
            "expected_version": 0
        }))
        .send()
        .unwrap();
    assert_eq!(conflict_resp.status(), 409);

    // Secret in block returns HTTP 422 REDACTION_BLOCKED
    let red_resp = client
        .put(format!("{base}/v1/memory/blocks"))
        .json(&json!({
            "namespace": "fleet",
            "block_key": "bad_block",
            "content": format!("leaked={fake_leaked}")
        }))
        .send()
        .unwrap();
    assert_eq!(red_resp.status(), 422);

    let blocks_get: Value = client
        .get(format!("{base}/v1/memory/blocks?namespace=fleet"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(blocks_get["blocks"].as_array().unwrap().len(), 1);

    // MCP tools list includes all new cognitive tools & dispatch works
    let tools_list = mcp::dispatch(
        &cfg,
        &json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
    )
    .unwrap();
    let tool_names: Vec<&str> = tools_list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for expected in [
        "memory_block_get",
        "memory_block_set",
        "memory_sleep",
        "memory_ingest_batch",
    ] {
        assert!(tool_names.contains(&expected), "missing MCP tool {expected}");
    }

    let mcp_get = mcp::dispatch(
        &cfg,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_block_get",
                "arguments": {"namespace": "fleet", "block_key": "operator_rules"}
            }
        }),
    )
    .unwrap();
    assert_eq!(mcp_get["result"]["isError"], false);
    assert!(
        mcp_get["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Beacon")
    );

    stop.store(true, Ordering::Relaxed);
    let _ = llm_thread.join();
}


#[test]
fn v03_ui_observatory_and_folio_security_and_wiring() {
    let (_dir, base) = spawn_server();
    let client = reqwest::blocking::Client::builder().no_proxy().build().unwrap();

    // 1. Security headers, zero-CDN, zero em/en dash, and zero unsafe DOM sinks on all UI routes
    for path in ["/", "/viewer", "/folio"] {
        let resp = client.get(format!("{base}{path}")).send().unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK, "path {path}");
        assert_eq!(
            resp.headers().get("x-frame-options").unwrap(),
            "DENY",
            "x-frame-options on {path}"
        );
        assert_eq!(
            resp.headers().get("x-content-type-options").unwrap(),
            "nosniff",
            "x-content-type-options on {path}"
        );
        let csp = resp
            .headers()
            .get("content-security-policy")
            .unwrap()
            .to_str()
            .unwrap();
        assert_eq!(
            csp,
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none';",
            "CSP mismatch on {path}"
        );

        let html = resp.text().unwrap();
        assert!(html.contains("function esc(s)"), "esc helper missing on {path}");
        for forbidden_cdn in [
            "https://cdn.",
            "unpkg.com",
            "jsdelivr.net",
            "cdnjs.cloudflare.com",
            "fonts.googleapis.com",
            "<script src=",
        ] {
            assert!(
                !html.contains(forbidden_cdn),
                "external CDN marker {forbidden_cdn} found on {path}"
            );
        }
        assert!(!html.contains('\u{2014}'), "em dash found on {path}");
        assert!(!html.contains('\u{2013}'), "en dash found on {path}");
        for unsafe_sink in [
            ".innerHTML",
            ".outerHTML",
            "insertAdjacentHTML",
            "document.write(",
        ] {
            assert!(
                !html.contains(unsafe_sink),
                "unsafe DOM sink {unsafe_sink} found on {path}"
            );
        }
    }

    // 2. /viewer wires all v0.3 Observatory controls, tabs, endpoints, and JSON CSRF header
    let viewer = client
        .get(format!("{base}/viewer"))
        .send()
        .unwrap()
        .text()
        .unwrap();
    for expected in [
        "Thaladex Memory Observatory",
        "/v1/context/compile",
        "token_budget",
        "pack_format",
        "include_core_blocks",
        "include_foresight",
        "include_scenes",
        "include_trajectories",
        "include_vault",
        "why_dropped",
        "compiled_text",
        "/v1/search",
        "/v1/memory/episodes",
        "REDACTION_BLOCKED",
        "/v1/memory/graph",
        "/v1/memory/scenes",
        "/v1/memory/scenes/rebuild",
        "/v1/memory/foresight",
        "/v1/memory/foresight/expire",
        "/resolve",
        "/v1/memory/trajectories",
        "/health",
        "/folio",
        "application/json",
    ] {
        assert!(
            viewer.contains(expected),
            "/viewer missing expected v0.3 control/endpoint: {expected}"
        );
    }
    assert!(
        !viewer.contains("auto_expire"),
        "/viewer must never send auto_expire on GET /v1/memory/foresight"
    );

    // 3. /folio wires SHA-256 Chain Integrity Banner and audit table
    let folio = client
        .get(format!("{base}/folio"))
        .send()
        .unwrap()
        .text()
        .unwrap();
    for expected in [
        "Folio Audit Ledger",
        "/v1/ledger/verify",
        "/v1/folio",
        "Re-Verify Chain",
        "CHAIN VERIFIED",
        "TAMPER DETECTED",
        "first_broken_seq",
    ] {
        assert!(
            folio.contains(expected),
            "/folio missing expected ledger control/marker: {expected}"
        );
    }

    // 4. Live end-to-end verification of endpoints used by /viewer and /folio
    let verify: Value = client
        .get(format!("{base}/v1/ledger/verify"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(verify["ok"], false);
    assert_eq!(verify["status"], "empty");

    let ep = client
        .post(format!("{base}/v1/memory/episodes"))
        .header("Content-Type", "application/json")
        .json(&json!({
            "layer": "agent_memory",
            "corpus": "ui_test",
            "title": "XSS check <img src=x onerror=alert(1)>",
            "content": "Context compiler test payload for Thaladex v0.3 observatory."
        }))
        .send()
        .unwrap();
    assert_eq!(ep.status(), 201);

    let compiled: Value = client
        .post(format!("{base}/v1/context/compile"))
        .header("Content-Type", "application/json")
        .json(&json!({
            "query": "Thaladex v0.3 observatory",
            "token_budget": 1024,
            "pack_format": "markdown",
            "corpus": "ui_test",
            "include_core_blocks": true,
            "include_foresight": true,
            "include_scenes": true,
            "include_trajectories": true,
            "include_vault": true
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert!(compiled["tokens_used"].as_u64().unwrap() <= 1024);
    assert!(compiled["compiled_text"].is_string());

    let verify_after: Value = client
        .get(format!("{base}/v1/ledger/verify"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(verify_after["ok"], true);
    assert!(verify_after["chained_entries"].as_u64().unwrap() >= 1);
}
