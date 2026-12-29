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
            ..Default::default()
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

    // Search for the inline-dated turn: must resolve yesterday=2023-05-07 from anchor 2023-05-08.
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
        res_inline.compiled_text.contains("@2023-05-08")
            && res_inline.compiled_text.contains("yesterday=May 7, 2023 (2023-05-07)"),
        "expected inline-date resolution 2023-05-07, got:\n{}",
        res_inline.compiled_text
    );
    assert!(
        !res_inline.compiled_text.contains(&today_yesterday),
        "must NEVER stamp wall-clock yesterday ({today_yesterday}) onto neighbor or matched facts:\n{}",
        res_inline.compiled_text
    );

    // Search for the dateless fact: must NOT stamp a synthetic wall-clock [dates ...] tag.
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
        !res_dateless.compiled_text.contains("[dates")
            && !res_dateless.compiled_text.contains("[resolved dates"),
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

    // Hash prefix of raw stmt_hash (even though search appends a [dates ...] suffix).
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

#[test]
fn w2_a4_max_core_block_tokens_bounds_working_state_without_starving_mmr() {
    use thaladex_memory::memory::UpsertMemoryBlock;

    let tmp = TempDir::new().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Upsert version 1 then version 2 (latest-wins working state) plus a second oversized block.
    let small_state_v1 = "Working state v1: old goal alpha.";
    let small_state_v2 = "Working state v2: ship Thaladex v0.5 Wave 2 core bounded memory slots cleanly.";
    store
        .set_memory_block(&UpsertMemoryBlock {
            namespace: "workstate".to_string(),
            block_key: "active_plan".to_string(),
            content: small_state_v1.to_string(),
            max_chars: Some(4096),
            expected_version: None,
        })
        .unwrap();
    store
        .set_memory_block(&UpsertMemoryBlock {
            namespace: "workstate".to_string(),
            block_key: "active_plan".to_string(),
            content: small_state_v2.to_string(),
            max_chars: Some(4096),
            expected_version: None,
        })
        .unwrap();

    // Large secondary core block (~600 tokens) that would fit under default 75% of 1000 (= 750)
    // but must be capped when max_core_block_tokens = Some(150).
    let huge_block = (0..90)
        .map(|i| format!("inventory_slot_{i}_detail"))
        .collect::<Vec<_>>()
        .join(" ");
    store
        .set_memory_block(&UpsertMemoryBlock {
            namespace: "workstate".to_string(),
            block_key: "z_overflow_notes".to_string(),
            content: huge_block,
            max_chars: Some(8192),
            expected_version: None,
        })
        .unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "workstate".to_string(),
            title: "Architecture".to_string(),
            content: "Specs".to_string(),
            source: "test".to_string(),
        })
        .unwrap();
    let distinct_facts = [
        "Thaladex v0.5 Wave 2 core slot architecture caps working state memory blocks cleanly.",
        "Thaladex v0.5 Wave 2 active tail dedup removes duplicate turns before MMR packing.",
        "Thaladex v0.5 Wave 2 store_gen triggers invalidate compile LRU cache on non-vector writes.",
        "Thaladex v0.5 Wave 2 rust heuristic reranker delivers nine times faster latency on NPU.",
    ];
    for stmt in distinct_facts {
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

    // 1. Default (None) preserves 75% core-block cap (allows both blocks under 1200 budget).
    let resp_default = compile_context(
        &cfg,
        &CompileRequest {
            query: "Thaladex v0.5 Wave 2 core slot architecture".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("workstate".to_string()),
            token_budget: 1200,
            include_vault: false,
            include_core_blocks: true,
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap();
    let default_core_tokens: usize = resp_default
        .selected
        .iter()
        .filter(|s| s.kind == "core_block")
        .map(|s| s.tokens)
        .sum();
    assert!(
        default_core_tokens > 150,
        "default None cap should preserve 75% behavior and pack oversized block, got {default_core_tokens}"
    );

    // 2. Bounded max_core_block_tokens = Some(150) pins latest-wins active_plan and protects MMR budget.
    let resp_capped = compile_context(
        &cfg,
        &CompileRequest {
            query: "Thaladex v0.5 Wave 2 core slot architecture".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("workstate".to_string()),
            token_budget: 1200,
            include_vault: false,
            include_core_blocks: true,
            expand_neighbors: false,
            max_core_block_tokens: Some(150),
            ..Default::default()
        },
    )
    .unwrap();
    let capped_core_tokens: usize = resp_capped
        .selected
        .iter()
        .filter(|s| s.kind == "core_block")
        .map(|s| s.tokens)
        .sum();
    assert!(
        capped_core_tokens > 0 && capped_core_tokens <= 150,
        "core blocks must stay within 150-token cap, got {capped_core_tokens}"
    );
    assert!(
        resp_capped.compiled_text.contains("Working state v2"),
        "latest-wins working state must be pinned:\n{}",
        resp_capped.compiled_text
    );
    assert!(
        !resp_capped.compiled_text.contains("Working state v1"),
        "superseded working state v1 must not appear"
    );
    assert!(
        !resp_capped.compiled_text.contains("inventory_slot_0_detail"),
        "overflowing core block must be dropped when exceeding max_core_block_tokens"
    );
    let mmr_selected = resp_capped
        .selected
        .iter()
        .filter(|s| s.kind != "core_block")
        .count();
    assert_eq!(mmr_selected, 4, "all 4 MMR facts must pack without starvation");

    // 3. Explicit Some(0) drops all core blocks cleanly via budget_exceeded.
    let resp_zero = compile_context(
        &cfg,
        &CompileRequest {
            query: "Thaladex v0.5 Wave 2 core slot architecture".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("workstate".to_string()),
            token_budget: 1200,
            include_vault: false,
            include_core_blocks: true,
            expand_neighbors: false,
            max_core_block_tokens: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        resp_zero.selected.iter().filter(|s| s.kind == "core_block").count(),
        0,
        "max_core_block_tokens=0 must select zero core blocks"
    );
}

#[test]
fn w2_a5a_store_gen_compile_lru_cache_hit_speedup_and_non_vector_invalidation() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Instant;
    use thaladex_memory::memory::UpsertMemoryBlock;
    use thaladex_memory::scenes::{self, NewForesightState};

    let tmp = TempDir::new().unwrap();

    // Local mock external reranker with 35ms delay & call counter so cache HIT vs MISS
    // proves both 0 HTTP calls and measurable latency speedup.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let rerank_calls = Arc::new(AtomicUsize::new(0));
    let calls_bg = Arc::clone(&rerank_calls);
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf);
            calls_bg.fetch_add(1, Ordering::SeqCst);
            thread::sleep(std::time::Duration::from_millis(35));
            let body = r#"{"results":[{"index":0,"relevance_score":0.9},{"index":1,"relevance_score":0.8},{"index":2,"relevance_score":0.7},{"index":3,"relevance_score":0.6}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let mut cfg = test_config(&tmp);
    cfg.rerank_endpoint = Some(format!("http://{addr}/v1/rerank"));
    cfg.rerank_model = Some("mock-slow".to_string());
    cfg.rerank_mode = Some(RerankMode::External);
    cfg.compile_cache_entries = Some(4);

    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "cache_corp".to_string(),
            title: "Cache Episode".to_string(),
            content: "Cache tests".to_string(),
            source: "test".to_string(),
        })
        .unwrap();
    let f1 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Primary reactor coolant pressure limit is 140 bar.".to_string(),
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
    let _f2 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Secondary reactor coolant valve opens at 155 bar.".to_string(),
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

    let req = CompileRequest {
        query: "reactor coolant pressure limit".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("cache_corp".to_string()),
        include_vault: false,
        include_core_blocks: true,
        include_foresight: true,
        expand_neighbors: false,
        ..Default::default()
    };

    // 1. Cold MISS calls mock reranker once (>= 35ms).
    let gen0 = store.store_gen().unwrap();
    let t_miss = Instant::now();
    let r1 = compile_context(&cfg, &req).unwrap();
    let miss_us = t_miss.elapsed().as_micros();
    assert_eq!(rerank_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        store.store_gen().unwrap(),
        gen0,
        "read-only touch_facts must not bump store_gen"
    );

    // 2. Warm HIT returns identical response with 0 reranker calls and dramatic speedup.
    let t_hit = Instant::now();
    let r2 = compile_context(&cfg, &req).unwrap();
    let hit_us = t_hit.elapsed().as_micros();
    assert_eq!(rerank_calls.load(Ordering::SeqCst), 1, "expected cache HIT with 0 rerank calls");
    assert_eq!(r1.compiled_text, r2.compiled_text);
    assert!(
        hit_us * 5 < miss_us,
        "expected >=5x compile cache HIT speedup (hit={hit_us}us, miss={miss_us}us)"
    );

    // 3. Invalidation on non-vector add_fact (NO embedding written!).
    let f3 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Emergency reactor coolant bypass activates at 165 bar.".to_string(),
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
    assert!(store.store_gen().unwrap() > gen0);
    let r3 = compile_context(&cfg, &req).unwrap();
    assert_eq!(rerank_calls.load(Ordering::SeqCst), 2, "add_fact must invalidate compile cache");
    assert!(r3.compiled_text.contains("165 bar"));

    // 4. Invalidation on set_memory_block.
    let gen_before_blk = store.store_gen().unwrap();
    store
        .set_memory_block(&UpsertMemoryBlock {
            namespace: "cache_corp".to_string(),
            block_key: "safety".to_string(),
            content: "Pin safety rule: inspect reactor coolant seal daily.".to_string(),
            max_chars: Some(1024),
            expected_version: None,
        })
        .unwrap();
    assert!(store.store_gen().unwrap() > gen_before_blk);
    let r4 = compile_context(&cfg, &req).unwrap();
    assert_eq!(
        rerank_calls.load(Ordering::SeqCst),
        3,
        "set_memory_block must invalidate compile cache"
    );
    assert!(r4.compiled_text.contains("inspect reactor coolant seal daily"));

    // 5. Invalidation on supersession (fact UPDATE status='superseded').
    let gen_before_sup = store.store_gen().unwrap();
    let _f4 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Primary reactor coolant pressure limit updated to 145 bar.".to_string(),
            confidence: 0.98,
            status: "active".to_string(),
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: Some(f1.id),
            subject: None,
            predicate: None,
            object: None,
            aliases: Vec::new(),
            auto_supersede: false,
        })
        .unwrap();
    assert!(store.store_gen().unwrap() > gen_before_sup);
    let r5 = compile_context(&cfg, &req).unwrap();
    assert_eq!(rerank_calls.load(Ordering::SeqCst), 4, "supersession must invalidate compile cache");
    assert!(r5.compiled_text.contains("145 bar"));
    assert!(
        !r5.compiled_text.contains("limit is 140 bar"),
        "superseded fact must be dropped after invalidation"
    );

    // 6. Invalidation on foresight write (non-vector table).
    let gen_before_fs = store.store_gen().unwrap();
    scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: "cache_corp".to_string(),
            title: "Reactor coolant pressure audit".to_string(),
            description: "Schedule annual pressure audit next quarter.".to_string(),
            trigger_entities: vec!["reactor".to_string(), "coolant".to_string()],
            due_at: None,
            priority: 4,
            source_episode_id: Some(ep.id),
        },
    )
    .unwrap();
    assert!(store.store_gen().unwrap() > gen_before_fs);
    let _r6 = compile_context(&cfg, &req).unwrap();
    assert_eq!(rerank_calls.load(Ordering::SeqCst), 5, "foresight write must invalidate compile cache");

    // 7. Invalidation on deletion (DELETE FROM facts).
    let gen_before_del = store.store_gen().unwrap();
    assert!(store.delete_fact(f3.id).unwrap());
    assert!(store.store_gen().unwrap() > gen_before_del);
    let r7 = compile_context(&cfg, &req).unwrap();
    assert_eq!(rerank_calls.load(Ordering::SeqCst), 6, "delete_fact must invalidate compile cache");
    assert!(!r7.compiled_text.contains("165 bar"), "deleted fact must vanish after invalidation");

    // 8. Default compile_cache_entries = None (0) disables caching cleanly (v0.4.0 compat).
    let mut cfg_off = cfg.clone();
    cfg_off.compile_cache_entries = None;
    let _ = compile_context(&cfg_off, &req).unwrap();
    let _ = compile_context(&cfg_off, &req).unwrap();
    assert_eq!(
        rerank_calls.load(Ordering::SeqCst),
        8,
        "compile_cache_entries=0 must bypass cache on every call"
    );
}

#[test]
fn w2_a5a_vault_fingerprint_invalidates_compile_cache_on_index_rebuild() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = test_config(&tmp);
    cfg.compile_cache_entries = Some(8);

    std::fs::write(
        cfg.vault_root.join("ops.md"),
        "# Operations\n\nPrimary failover runbook uses token alpha_v1_marker.\n",
    )
    .unwrap();
    thaladex_memory::index::build(&cfg).unwrap();

    let req = CompileRequest {
        query: "failover runbook token".to_string(),
        include_vault: true,
        include_core_blocks: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        ..Default::default()
    };

    let r1 = compile_context(&cfg, &req).unwrap();
    assert!(r1.compiled_text.contains("alpha_v1_marker"));

    // Modify vault page and rebuild index.sqlite3 (store_gen in memory.sqlite3 stays unchanged,
    // so vault (mtime, len, ino) fingerprint must invalidate the cache!).
    std::fs::write(
        cfg.vault_root.join("ops.md"),
        "# Operations\n\nPrimary failover runbook upgraded to token beta_v2_marker with extra checks.\n",
    )
    .unwrap();
    thaladex_memory::index::build(&cfg).unwrap();

    let r2 = compile_context(&cfg, &req).unwrap();
    assert!(
        r2.compiled_text.contains("beta_v2_marker"),
        "rebuilding vault index must invalidate compile cache via (mtime, len, ino):\n{}",
        r2.compiled_text
    );
    assert!(!r2.compiled_text.contains("alpha_v1_marker"));
}
