//! Tests for A7a / V05-R02: Mandatory 4-Arm Stage-2 Rust vs. External Reranker Architecture.

use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::Duration,
};
use tempfile::TempDir;
use thaladex_memory::{
    compiler::{self, CompileRequest},
    config::{Config, RerankMode},
    http, index, mcp,
    memory::{MemoryStore, NewEpisode, NewFact},
    rerank::{self, rust_heuristic_rerank},
};

fn spawn_stop_flag_reranker(
    scorer: fn(usize, &str) -> f64,
) -> (
    String,
    Arc<AtomicUsize>,
    Arc<AtomicBool>,
    thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let cnt_bg = Arc::clone(&count);
    let stop_bg = Arc::clone(&stop);

    let handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut content_len = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0
                            || line == "\r\n"
                            || line == "\n"
                        {
                            break;
                        }
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                        {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                    let mut body_bytes = vec![0u8; content_len];
                    if reader.read_exact(&mut body_bytes).is_err() {
                        continue;
                    }
                    let Ok(req_json) = serde_json::from_slice::<Value>(&body_bytes) else {
                        continue;
                    };
                    cnt_bg.fetch_add(1, Ordering::SeqCst);
                    let docs = req_json["documents"].as_array().cloned().unwrap_or_default();
                    let top_n = req_json["top_n"]
                        .as_u64()
                        .map(|v| v as usize)
                        .unwrap_or(docs.len());
                    let mut scored: Vec<(usize, f64)> = docs
                        .iter()
                        .enumerate()
                        .map(|(i, d)| (i, scorer(i, d.as_str().unwrap_or(""))))
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    scored.truncate(top_n);
                    let results: Vec<Value> = scored
                        .into_iter()
                        .map(|(index, relevance_score)| {
                            json!({"index": index, "relevance_score": relevance_score})
                        })
                        .collect();
                    let payload = json!({"results": results}).to_string();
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

    (format!("http://{addr}/v1/rerank"), count, stop, handle)
}

#[test]
fn a7a_rust_heuristic_scores_phrase_rare_idf_entities_and_temporal_anchors() {
    // 1. Exact quoted phrase + contiguous span beats scattered words.
    let docs_phrase = vec![
        "cache eviction policy handles general memory rotation over time".to_string(),
        "sticky prefix epoch cache protects GPU KV reuse cleanly".to_string(),
        "prefix sticky cache epoch tokens scattered far apart in notes".to_string(),
    ];
    let r_phrase = rust_heuristic_rerank("\"sticky prefix epoch\" cache", &docs_phrase, 3);
    assert_eq!(r_phrase[0].index, 1);
    assert!(r_phrase[0].score > r_phrase[1].score);

    // 2. Rare discriminative IDF term beats repeated common terms across candidate pool.
    let docs_idf = vec![
        "server cluster latency server cluster latency".to_string(),
        "server cluster latency baseline metrics".to_string(),
        "server cluster latency metrics overview".to_string(),
        "server cluster latency caused by zram_compaction_stall".to_string(),
    ];
    let r_idf = rust_heuristic_rerank("server cluster zram_compaction_stall", &docs_idf, 4);
    assert_eq!(r_idf[0].index, 3);

    // 3. Entity, uppercase/acronym, code-identifier, and numeric anchor overlap.
    let docs_anchor = vec![
        "The local service listens on a loopback port for neural inference.".to_string(),
        "Cadence NPU service on port 18629 runs llama-echo-3060 benchmarks.".to_string(),
        "Background service runs CPU inference on port 5820.".to_string(),
    ];
    let r_anchor = rust_heuristic_rerank("Cadence NPU port 18629 llama-echo-3060", &docs_anchor, 3);
    assert_eq!(r_anchor[0].index, 1);

    // 4. Temporal / date anchor alignment.
    let docs_time = vec![
        "Alice talked about relocating to Seattle someday.".to_string(),
        "Alice moved to Seattle in May 2025 after finishing her contract.".to_string(),
        "Alice visited Seattle in October 2022 for a workshop.".to_string(),
    ];
    let r_time = rust_heuristic_rerank("When did Alice move to Seattle in May 2025?", &docs_time, 3);
    assert_eq!(r_time[0].index, 1);
    assert!(r_time[0].score > r_time[1].score + 0.15);

    // Temporal intent without explicit date rewards dated evidence over dateless note.
    let docs_when = vec![
        "Alice moved to Seattle for her new job.".to_string(),
        "Alice moved to Seattle in May 2025 for her new job.".to_string(),
    ];
    let r_when = rust_heuristic_rerank("When did Alice move to Seattle?", &docs_when, 2);
    assert_eq!(r_when[0].index, 1);
    assert!(r_when[0].score > r_when[1].score);

    // 5. Determinism across repeated runs.
    let r_repeat =
        rust_heuristic_rerank("When did Alice move to Seattle in May 2025?", &docs_time, 3);
    for (a, b) in r_time.iter().zip(r_repeat.iter()) {
        assert_eq!(a.index, b.index);
        assert!((a.score - b.score).abs() < 1e-12);
    }
}

#[test]
fn a7a_off_and_zero_blend_weight_short_circuit_http_completely() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    let store = MemoryStore::open(&state).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "sc_test".into(),
            title: "Notes".into(),
            content: "Container".into(),
            source: "test".into(),
        })
        .unwrap();
    for i in 0..4 {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!("Shortcircuit probe item {i} with shared_key_sc."),
                confidence: 0.9,
                ..Default::default()
            })
            .unwrap();
    }
    drop(store);

    let (ep_url, http_count, stop, handle) =
        spawn_stop_flag_reranker(|i, _| 1.0 - (i as f64) * 0.1);

    // Case A: Config.rerank_mode = Off even though rerank_endpoint is configured.
    let cfg_off = Config {
        vault_root: vault.clone(),
        state_root: state.clone(),
        rerank_endpoint: Some(ep_url.clone()),
        rerank_mode: Some(RerankMode::Off),
        ..Config::default()
    };
    index::build(&cfg_off).unwrap();
    let res_off = mcp::call(
        &cfg_off,
        "search",
        &json!({"query": "shared_key_sc", "corpus": "sc_test", "limit": 4}),
    )
    .unwrap();
    assert_eq!(res_off["memory_reranked"], false);

    // Case B: Config has External endpoint, but per-request override is Off.
    let cfg_ext = Config {
        vault_root: vault.clone(),
        state_root: state.clone(),
        rerank_endpoint: Some(ep_url.clone()),
        rerank_mode: Some(RerankMode::External),
        ..Config::default()
    };
    let req_off = CompileRequest {
        query: "shared_key_sc".into(),
        corpus: Some("sc_test".into()),
        include_vault: false,
        rerank_mode: Some(RerankMode::Off),
        ..CompileRequest::default()
    };
    let _ = compiler::compile_context(&cfg_ext, &req_off).unwrap();

    // Case C: rerank_blend_weight == 0.0 short-circuits External HTTP completely.
    let cfg_w0 = Config {
        vault_root: vault,
        state_root: state,
        rerank_endpoint: Some(ep_url),
        rerank_mode: Some(RerankMode::External),
        rerank_blend_weight: Some(0.0),
        ..Config::default()
    };
    let res_w0 = mcp::call(
        &cfg_w0,
        "search",
        &json!({"query": "shared_key_sc", "corpus": "sc_test", "limit": 4}),
    )
    .unwrap();
    assert_eq!(res_w0["memory_reranked"], false);

    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap();
    assert_eq!(
        http_count.load(Ordering::SeqCst),
        0,
        "Off and rerank_blend_weight=0.0 must never issue HTTP rerank requests"
    );
}

#[test]
fn a7a_four_arms_combined_fusion_conditional_margin_and_fail_open() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    let (ep_url, http_count, stop, handle) = spawn_stop_flag_reranker(|_i, doc| {
        if doc.contains("EXTERNAL_STAR") {
            9.5
        } else if doc.contains("RUST_EXACT") {
            6.0
        } else {
            -2.0
        }
    });

    let docs = vec![
        "generic background discussion about latency".to_string(),
        "Cadence NPU port 18629 exact match RUST_EXACT 2025".to_string(),
        "latency note mentioning EXTERNAL_STAR candidate".to_string(),
    ];

    // Arm 1: Off -> None, 0 HTTP calls
    let cfg_base = Config {
        vault_root: vault.clone(),
        state_root: state.clone(),
        rerank_endpoint: Some(ep_url.clone()),
        ..Config::default()
    };
    assert!(
        rerank::rerank_documents_with_mode(
            &cfg_base,
            "Cadence NPU port 18629 RUST_EXACT 2025",
            &docs,
            3,
            Some(RerankMode::Off)
        )
        .is_none()
    );
    assert_eq!(http_count.load(Ordering::SeqCst), 0);

    // Arm 2: RustHeuristic -> promotes doc 1 with 0 HTTP calls
    let arm2 = rerank::rerank_documents_with_mode(
        &cfg_base,
        "Cadence NPU port 18629 RUST_EXACT 2025",
        &docs,
        3,
        Some(RerankMode::RustHeuristic),
    )
    .unwrap();
    assert_eq!(arm2[0].index, 1);
    assert_eq!(http_count.load(Ordering::SeqCst), 0);

    // Arm 3: External -> promotes doc 2 (EXTERNAL_STAR), 1 HTTP call
    let arm3 = rerank::rerank_documents_with_mode(
        &cfg_base,
        "Cadence NPU port 18629 RUST_EXACT 2025",
        &docs,
        3,
        Some(RerankMode::External),
    )
    .unwrap();
    assert_eq!(arm3[0].index, 2);
    assert_eq!(http_count.load(Ordering::SeqCst), 1);

    // Arm 4a: Combined (no margin) -> fuses Rust (doc 1) + External (doc 2), 1 HTTP call
    let arm4_fused = rerank::rerank_documents_with_mode(
        &cfg_base,
        "Cadence NPU port 18629 RUST_EXACT 2025",
        &docs,
        3,
        Some(RerankMode::Combined),
    )
    .unwrap();
    assert_eq!(http_count.load(Ordering::SeqCst), 2);
    // Doc 1 has strong Rust (1.0) + strong External (~0.70) -> beats doc 2 (0.0 Rust + 1.0 Ext = 0.65)!
    assert_eq!(
        arm4_fused[0].index, 1,
        "Combined fusion should rank doc 1 (strong in both Rust and External) first"
    );

    // Arm 4b: Combined with conditional margin skips external HTTP when Rust top1-top2 is decisive
    let cfg_gated = Config {
        rerank_conditional_margin: Some(0.25),
        ..cfg_base.clone()
    };
    let arm4_gated = rerank::rerank_documents_with_mode(
        &cfg_gated,
        "Cadence NPU port 18629 RUST_EXACT 2025",
        &docs,
        3,
        Some(RerankMode::Combined),
    )
    .unwrap();
    assert_eq!(arm4_gated[0].index, 1);
    assert_eq!(
        http_count.load(Ordering::SeqCst),
        2,
        "decisive RustHeuristic margin must skip external HTTP in Combined mode"
    );

    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap();

    // Fail-open: Combined against closed loopback port falls back cleanly to RustHeuristic!
    let closed_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let closed_addr = closed_listener.local_addr().unwrap();
    drop(closed_listener);
    let cfg_down = Config {
        vault_root: vault,
        state_root: state,
        rerank_endpoint: Some(format!("http://{closed_addr}/v1/rerank")),
        rerank_mode: Some(RerankMode::Combined),
        ..Config::default()
    };
    let arm4_fallback = rerank::rerank_documents_with_mode(
        &cfg_down,
        "Cadence NPU port 18629 RUST_EXACT 2025",
        &docs,
        3,
        None,
    )
    .expect("Combined mode must fail open to RustHeuristic when external sidecar is down");
    assert_eq!(arm4_fallback[0].index, 1);
}

#[test]
fn a7a_config_toml_validation_and_http_mcp_per_request_mode_overrides() {
    assert_eq!(RerankMode::parse_label("off"), Some(RerankMode::Off));
    assert_eq!(
        RerankMode::parse_label("RUST_HEURISTIC"),
        Some(RerankMode::RustHeuristic)
    );
    assert_eq!(
        RerankMode::parse_label("cadence"),
        Some(RerankMode::External)
    );
    assert_eq!(
        RerankMode::parse_label("combined"),
        Some(RerankMode::Combined)
    );
    assert_eq!(RerankMode::parse_label("bogus"), None);

    let base_toml = r#"
vault_root = "./vault"
state_root = "./state"
model = "bge-small-en-v1.5"
endpoints = []
timeout_ms = 2000
hourly_seconds = 3600
bind = "127.0.0.1:5890"
"#;
    let parsed_base: Config = toml::from_str(base_toml).unwrap();
    assert_eq!(parsed_base.effective_rerank_mode(None), RerankMode::Off);

    let ext_toml = format!(
        "{base_toml}\nrerank_mode = \"combined\"\nrerank_conditional_margin = 0.25\n"
    );
    let parsed_ext: Config = toml::from_str(&ext_toml).unwrap();
    assert!(parsed_ext.validate().is_ok());
    assert_eq!(parsed_ext.rerank_mode, Some(RerankMode::Combined));
    assert_eq!(parsed_ext.rerank_conditional_margin, Some(0.25));

    let mut bad = parsed_ext.clone();
    for bad_m in [-0.1, 1.1, f64::NAN] {
        bad.rerank_conditional_margin = Some(bad_m);
        assert!(bad.validate().is_err());
    }

    // End-to-end HTTP /v1/search & /v1/context/compile with per-request rerank_mode="rust_heuristic"
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    let store = MemoryStore::open(&state).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "a7_http".into(),
            title: "Logs".into(),
            content: "Log body".into(),
            source: "test".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Cluster latency cluster latency generic note.".into(),
            confidence: 0.99,
            ..Default::default()
        })
        .unwrap();
    let winner = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Cluster latency fixed by Cadence 18629 exact patch in May 2025.".into(),
            confidence: 0.70,
            ..Default::default()
        })
        .unwrap();
    drop(store);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    // No external rerank_endpoint configured at all; per-request rust_heuristic still works!
    let cfg = Config {
        vault_root: vault,
        state_root: state,
        bind: addr,
        ..Config::default()
    };
    index::build(&cfg).unwrap();

    let cfg_bg = cfg.clone();
    thread::spawn(move || {
        let _ = http::serve(cfg_bg);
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

    let search_resp: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "Cluster latency Cadence 18629 May 2025",
            "corpus": "a7_http",
            "limit": 2,
            "rerank_mode": "rust_heuristic"
        }))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(search_resp["memory_reranked"], true);
    let mems = search_resp["memory_records"].as_array().unwrap();
    assert_eq!(mems[0]["id"].as_i64().unwrap(), winner.id);

    let compile_resp: Value = client
        .post(format!("{base}/v1/context/compile"))
        .json(&json!({
            "query": "Cluster latency Cadence 18629 May 2025",
            "corpus": "a7_http",
            "include_vault": false,
            "rerank_mode": "rust_heuristic"
        }))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    let sel = compile_resp["selected"].as_array().unwrap();
    assert!(sel[0]["text"].as_str().unwrap().contains("18629"));
}
