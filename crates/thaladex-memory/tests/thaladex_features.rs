use serde_json::{Value, json};
use std::{fs, net::TcpListener, thread, time::Duration};
use tempfile::TempDir;
use thaladex_memory::{chunk, config::Config, http, index};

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

    let fail_endpoints = [
        "http://169.254.169.254/v1/rerank".to_string(),
        "https://untrusted.example/v1/rerank".to_string(),
        format!("http://{closed_addr}/v1/rerank"),
        bad_ep,
    ];
    for ep in fail_endpoints {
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
