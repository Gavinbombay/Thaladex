use chrono::Utc;
use tempfile::TempDir;
use thaladex_memory::compiler::{
    CompileRequest, LengthPenaltyMode, PackFormat, compile_context, normalized_text_sha256_hex,
};
use thaladex_memory::config::{Config, RerankMode};
use thaladex_memory::memory::{
    BatchEpisodeInput, BatchFactInput, BatchIngestRequest, MemoryStore, NewEpisode, NewFact,
};

fn test_config(tmp: &TempDir) -> Config {
    let vault = tmp.path().join("vault");
    let state = tmp.path().join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        ..Config::default()
    }
}

#[test]
fn w1_stack_omitted_valid_from_uses_inline_date_and_never_stamps_wall_clock() {
    let tmp = TempDir::new().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // 1. Batch ingest with valid_from=None and inline historical date "8 May, 2023".
    let batch = BatchIngestRequest {
        episodes: vec![BatchEpisodeInput {
            layer: "project".to_string(),
            corpus: "conv26".to_string(),
            title: "Session 1".to_string(),
            content: "Dialogue session".to_string(),
            source: "test".to_string(),
            facts: vec![
                BatchFactInput {
                    statement: "[1:56 pm on 8 May, 2023] Caroline: I went to a support group yesterday."
                        .to_string(),
                    confidence: 0.95,
                    status: "active".to_string(),
                    valid_from: None,
                    valid_until: None,
                    supersedes_fact_id: None,
                    subject: None,
                    predicate: None,
                    object: None,
                    aliases: Vec::new(),
                    auto_supersede: false,
                },
                BatchFactInput {
                    statement: "Melanie: That sounds wonderful, I went hiking yesterday too."
                        .to_string(),
                    confidence: 0.95,
                    status: "active".to_string(),
                    valid_from: None,
                    valid_until: None,
                    supersedes_fact_id: None,
                    subject: None,
                    predicate: None,
                    object: None,
                    aliases: Vec::new(),
                    auto_supersede: false,
                },
            ],
        }],
        facts: Vec::new(),
    };
    store.ingest_batch(&batch, None, &cfg.model).unwrap();

    // 2. Single add_fact with valid_from=None and NO inline date.
    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "conv26".to_string(),
            title: "Dateless Note".to_string(),
            content: "No date anywhere".to_string(),
            source: "test".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Alex bought ceramic glaze yesterday at the craft studio.".to_string(),
            confidence: 0.95,
            status: "active".to_string(),
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: Vec::new(),
            auto_supersede: false,
        })
        .unwrap();

    let today_yesterday = (Utc::now().date_naive() - chrono::Duration::days(1))
        .format("%Y-%m-%d")
        .to_string();

    // Search for the inline-dated turn: must resolve yesterday = May 7, 2023 (2023-05-07).
    let res_inline = compile_context(
        &cfg,
        &CompileRequest {
            query: "When did Caroline go to the support group May 7 2023?".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("conv26".to_string()),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: true,
            rerank_mode: Some(RerankMode::RustHeuristic),
            length_penalty_mode: Some(LengthPenaltyMode::LegacyV032),
            pack_format: PackFormat::Markdown,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        res_inline.compiled_text.contains("yesterday = May 7, 2023 (2023-05-07)"),
        "expected inline-date resolution 2023-05-07, got:\n{}",
        res_inline.compiled_text
    );
    assert!(
        !res_inline.compiled_text.contains(&today_yesterday),
        "must NEVER stamp wall-clock yesterday ({today_yesterday}) onto neighbor or matched facts:\n{}",
        res_inline.compiled_text
    );

    // Search for the dateless fact: must NOT stamp synthetic wall-clock [resolved dates: ...].
    let res_dateless = compile_context(
        &cfg,
        &CompileRequest {
            query: "What did Alex buy at the craft studio?".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("conv26".to_string()),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        res_dateless.compiled_text.contains("ceramic glaze"),
        "expected dateless fact to be retrieved:\n{}",
        res_dateless.compiled_text
    );
    assert!(
        !res_dateless.compiled_text.contains("[resolved dates:"),
        "dateless valid_from=None fact must NOT receive synthetic resolved dates:\n{}",
        res_dateless.compiled_text
    );
    assert!(
        !res_dateless.compiled_text.contains(&today_yesterday),
        "dateless fact must NOT contain wall-clock date {today_yesterday}:\n{}",
        res_dateless.compiled_text
    );
}

#[test]
fn w2_a2a_active_tail_exclusion_by_text_hash_prefix_and_jaccard() {
    let tmp = TempDir::new().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "tailtest".to_string(),
            title: "Active Session".to_string(),
            content: "Session turns".to_string(),
            source: "test".to_string(),
        })
        .unwrap();

    let stmt_exact = "Deploy canary build alpha-42 to staging cluster north with rollback guard.";
    let stmt_hash = "Benchmark latency target is 85ms p50 on NUC Arc 140T iGPU yesterday.";
    let stmt_jaccard = "Configure postgres connection pool timeout to 15 seconds for payment worker.";
    let stmt_keep = "Historical decision: keep sqlite WAL mode enabled for crash safe memory writes.";

    for (stmt, vf) in [
        (stmt_exact, None),
        (stmt_hash, Some("2025-05-08T10:00:00Z".to_string())),
        (stmt_jaccard, None),
        (stmt_keep, None),
    ] {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: stmt.to_string(),
                confidence: 0.95,
                status: "active".to_string(),
                valid_from: vf,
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

    // Hash prefix of raw stmt_hash (even though search appends [resolved dates: ...]).
    let hash_prefix = normalized_text_sha256_hex(stmt_hash)[..16].to_string();
    // Near-duplicate of stmt_jaccard (Jaccard >= 0.80).
    let near_dup = "Configure postgres connection pool timeout to 15 seconds for payment worker now!";

    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "canary staging latency postgres sqlite WAL memory".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("tailtest".to_string()),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            exclude_hashes: vec![hash_prefix],
            exclude_texts: vec![
                "  DEPLOY   canary build alpha-42 to staging cluster north with rollback guard. "
                    .to_string(),
                near_dup.to_string(),
            ],
            ..Default::default()
        },
    )
    .unwrap();

    assert!(
        resp.compiled_text.contains("sqlite WAL mode"),
        "historical non-excluded fact must survive:\n{}",
        resp.compiled_text
    );
    assert!(
        !resp.compiled_text.contains("alpha-42"),
        "normalized exact exclude_texts match must be dropped:\n{}",
        resp.compiled_text
    );
    assert!(
        !resp.compiled_text.contains("85ms p50"),
        "SHA-256 prefix match (with resolved dates suffix) must be dropped:\n{}",
        resp.compiled_text
    );
    assert!(
        !resp.compiled_text.contains("postgres connection pool"),
        "Jaccard >= 0.80 exclude_texts match must be dropped:\n{}",
        resp.compiled_text
    );

    let dropped_excluded: Vec<_> = resp
        .dropped
        .iter()
        .filter(|d| d.why_dropped == "excluded_active_tail")
        .collect();
    assert_eq!(
        dropped_excluded.len(),
        3,
        "expected 3 dropped active-tail items, got: {:?}",
        resp.dropped
    );

    // Invalid short hash prefix must be rejected cleanly.
    let bad = compile_context(
        &cfg,
        &CompileRequest {
            query: "sqlite WAL".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("tailtest".to_string()),
            include_vault: false,
            include_core_blocks: false,
            exclude_hashes: vec!["abc".to_string()],
            ..Default::default()
        },
    );
    assert!(bad.is_err(), "short exclude_hashes prefix must fail validation");
}

#[test]
fn w2_a2a_http_and_mcp_active_tail_exclusion() {
    use serde_json::{Value, json};
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    let tmp = TempDir::new().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let mut cfg = test_config(&tmp);
    cfg.bind = addr;

    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "http_tail".to_string(),
            title: "HTTP Tail".to_string(),
            content: "Turns".to_string(),
            source: "test".to_string(),
        })
        .unwrap();
    let tail_turn = "Recent turn discussing blue widget shipment schedule for Friday.";
    let old_turn = "Earlier record discussing blue widget warranty terms and serial numbers.";
    for stmt in [tail_turn, old_turn] {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: stmt.to_string(),
                confidence: 0.95,
                status: "active".to_string(),
                valid_from: None,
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

    // MCP memory_compile_context accepts exclude_texts.
    let mcp_out = thaladex_memory::mcp::call(
        &cfg,
        "memory_compile_context",
        &json!({
            "query": "blue widget shipment warranty",
            "layer": "project",
            "corpus": "http_tail",
            "include_vault": false,
            "include_core_blocks": false,
            "expand_neighbors": false,
            "exclude_texts": [tail_turn]
        }),
    )
    .unwrap();
    let mcp_text = mcp_out["compiled_text"].as_str().unwrap();
    assert!(mcp_text.contains("warranty terms"), "MCP kept old_turn: {mcp_text}");
    assert!(!mcp_text.contains("shipment schedule"), "MCP excluded tail_turn: {mcp_text}");

    // HTTP /v1/context/compile accepts exclude_hashes and rejects malformed hashes with 400.
    let cfg_bg = cfg.clone();
    thread::spawn(move || {
        let _ = thaladex_memory::http::serve(cfg_bg);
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

    let parsed: Value = client
        .post(format!("{base}/v1/context/compile"))
        .json(&json!({
            "query": "blue widget shipment warranty",
            "layer": "project",
            "corpus": "http_tail",
            "include_vault": false,
            "include_core_blocks": false,
            "expand_neighbors": false,
            "exclude_hashes": [normalized_text_sha256_hex(tail_turn)]
        }))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    let text = parsed["compiled_text"].as_str().unwrap();
    assert!(text.contains("warranty terms"), "expected old_turn, got: {text}");
    assert!(!text.contains("shipment schedule"), "expected tail_turn excluded, got: {text}");

    let bad_resp = client
        .post(format!("{base}/v1/context/compile"))
        .json(&json!({
            "query": "blue widget",
            "include_vault": false,
            "exclude_hashes": ["zzzzzzzzzzzz"]
        }))
        .send()
        .unwrap();
    assert_eq!(bad_resp.status().as_u16(), 400);
}
