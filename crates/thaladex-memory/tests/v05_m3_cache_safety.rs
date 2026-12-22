//! M3 compile-cache safety tests:
//! - Preserves proven safe cache hits.
//! - Bypasses compile-cache reuse for degraded (reranker failure), time-sensitive
//!   (explicit `as_of`, relative-time query, or deadline-bound foresight), and
//!   changed-generation requests.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

use tempfile::TempDir;
use thaladex_memory::compiler::{CompileRequest, clear_compile_cache, compile_context};
use thaladex_memory::config::{Config, RerankMode};
use thaladex_memory::memory::{MemoryStore, NewEpisode, NewFact};
use thaladex_memory::scenes::{self, NewForesightState};

fn make_config(tmp: &TempDir, rerank_url: String) -> Config {
    let vault = tmp.path().join("vault");
    let state = tmp.path().join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    let cfg_path = tmp.path().join("config.toml");
    std::fs::write(
        &cfg_path,
        format!(
            r#"vault_root = "{vault}"
state_root = "{state}"
model = "bge-small-en-v1.5"
endpoints = []
bind = "127.0.0.1:0"
timeout_ms = 2000
hourly_seconds = 3600
max_chunk_tokens = 200
chunk_overlap_tokens = 20
rerank_endpoint = "{rerank_url}"
rerank_model = "mock-m3"
rerank_mode = "external"
compile_cache_entries = 16
"#,
            vault = vault.display(),
            state = state.display(),
        ),
    )
    .unwrap();
    Config::load(&cfg_path).unwrap()
}

fn spawn_toggle_reranker() -> (String, Arc<AtomicUsize>, Arc<AtomicBool>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let fail_mode = Arc::new(AtomicBool::new(false));
    let calls_bg = Arc::clone(&calls);
    let fail_bg = Arc::clone(&fail_mode);

    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf);
            calls_bg.fetch_add(1, Ordering::SeqCst);
            let resp = if fail_bg.load(Ordering::SeqCst) {
                let body = r#"{"error":"upstream_overloaded"}"#;
                format!(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            } else {
                let body = r#"{"results":[{"index":0,"relevance_score":0.95},{"index":1,"relevance_score":0.70},{"index":2,"relevance_score":0.50}]}"#;
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            };
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    (format!("http://{addr}/v1/rerank"), calls, fail_mode)
}

fn seed_store(cfg: &Config) -> i64 {
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "m3_cache".to_string(),
            title: "Turbine specs".to_string(),
            content: "Turbine bearing limits and maintenance rules.".to_string(),
            source: "m3-test".to_string(),
        })
        .unwrap();
    for stmt in [
        "Primary turbine bearing limit is 140 bar under steady load.",
        "Secondary turbine bearing bypass opens at 155 bar.",
    ] {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: stmt.to_string(),
                confidence: 0.95,
                status: "active".to_string(),
                valid_from: Some("2026-12-01T00:00:00Z".to_string()),
                valid_until: None,
                supersedes_fact_id: None,
                subject: None,
                predicate: None,
                object: None,
                aliases: Vec::new(),
                auto_supersede: false,
            })
            .unwrap();
    }
    ep.id
}

#[test]
fn m3_degraded_reranker_response_is_not_cached_and_safe_hit_recovers() {
    clear_compile_cache();
    let tmp = TempDir::new().unwrap();
    let (url, calls, fail_mode) = spawn_toggle_reranker();
    let cfg = make_config(&tmp, url);
    seed_store(&cfg);

    let req = CompileRequest {
        query: "turbine bearing limit".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("m3_cache".to_string()),
        include_vault: false,
        include_core_blocks: false,
        include_foresight: false,
        expand_neighbors: false,
        rerank_mode: Some(RerankMode::External),
        ..Default::default()
    };

    // 1. Degraded call (503 from external reranker): fails open, MUST NOT populate compile cache.
    fail_mode.store(true, Ordering::SeqCst);
    let r_degraded = compile_context(&cfg, &req).unwrap();
    assert!(!r_degraded.compiled_text.is_empty());
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // 2. Reranker recovers (200 OK): because degraded result was not cached, call 2 MUST invoke reranker.
    fail_mode.store(false, Ordering::SeqCst);
    let r_healthy = compile_context(&cfg, &req).unwrap();
    assert!(!r_healthy.compiled_text.is_empty());
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "degraded compile response must never be served from compile cache"
    );

    // 3. Proven safe cache hit: call 3 MUST reuse the healthy cached response with 0 extra rerank calls.
    let r_cached = compile_context(&cfg, &req).unwrap();
    assert_eq!(r_cached.compiled_text, r_healthy.compiled_text);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "healthy non-time-sensitive compile response must still hit compile cache"
    );
}

#[test]
fn m3_time_sensitive_requests_bypass_compile_cache() {
    clear_compile_cache();
    let tmp = TempDir::new().unwrap();
    let (url, calls, _fail_mode) = spawn_toggle_reranker();
    let cfg = make_config(&tmp, url);
    let ep_id = seed_store(&cfg);

    // A. Explicit as_of cutoff bypasses compile cache.
    let req_as_of = CompileRequest {
        query: "turbine bearing limit".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("m3_cache".to_string()),
        as_of: Some("2026-12-10T00:00:00Z".to_string()),
        include_vault: false,
        include_core_blocks: false,
        include_foresight: false,
        expand_neighbors: false,
        rerank_mode: Some(RerankMode::External),
        ..Default::default()
    };
    let _ = compile_context(&cfg, &req_as_of).unwrap();
    let _ = compile_context(&cfg, &req_as_of).unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "explicit as_of request must bypass compile cache"
    );

    // B. Relative-time query bypasses compile cache.
    let req_rel = CompileRequest {
        query: "what is the latest turbine bearing limit today".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("m3_cache".to_string()),
        include_vault: false,
        include_core_blocks: false,
        include_foresight: false,
        expand_neighbors: false,
        rerank_mode: Some(RerankMode::External),
        ..Default::default()
    };
    let _ = compile_context(&cfg, &req_rel).unwrap();
    let _ = compile_context(&cfg, &req_rel).unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        4,
        "relative-time query must bypass compile cache"
    );

    // C. Deadline-bound foresight reminder (due_at present) bypasses compile cache insert.
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: "m3_cache".to_string(),
            title: "Inspect turbine bearing seal".to_string(),
            description: "Check turbine bearing limit before shutdown.".to_string(),
            trigger_entities: vec!["turbine".to_string()],
            due_at: Some("2026-12-20T00:00:00Z".to_string()),
            priority: 1,
            source_episode_id: Some(ep_id),
        },
    )
    .unwrap();

    let req_foresight = CompileRequest {
        query: "turbine bearing seal".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("m3_cache".to_string()),
        include_vault: false,
        include_core_blocks: false,
        include_foresight: true,
        expand_neighbors: false,
        rerank_mode: Some(RerankMode::External),
        ..Default::default()
    };
    let _ = compile_context(&cfg, &req_foresight).unwrap();
    let _ = compile_context(&cfg, &req_foresight).unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        6,
        "compile response containing due_at foresight must bypass compile cache"
    );
}

#[test]
fn m3_changed_store_generation_invalidates_compile_cache() {
    clear_compile_cache();
    let tmp = TempDir::new().unwrap();
    let (url, calls, _fail_mode) = spawn_toggle_reranker();
    let cfg = make_config(&tmp, url);
    let ep_id = seed_store(&cfg);

    let req = CompileRequest {
        query: "turbine bearing limit".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("m3_cache".to_string()),
        include_vault: false,
        include_core_blocks: false,
        include_foresight: false,
        expand_neighbors: false,
        rerank_mode: Some(RerankMode::External),
        ..Default::default()
    };

    let _ = compile_context(&cfg, &req).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Mutate store -> bumps store_gen -> must miss cache and re-compile.
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_id,
            statement: "Emergency turbine bearing cutoff triggers at 170 bar.".to_string(),
            confidence: 0.99,
            status: "active".to_string(),
            valid_from: Some("2026-12-02T00:00:00Z".to_string()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: Vec::new(),
            auto_supersede: false,
        })
        .unwrap();

    let r_after = compile_context(&cfg, &req).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(r_after.compiled_text.contains("170 bar"));
}
