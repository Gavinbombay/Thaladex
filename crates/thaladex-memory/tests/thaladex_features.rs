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
