use serde_json::json;
use thaladex_memory::ann::{quantize_int8, quantize_int8_le_bytes};
use thaladex_memory::config::Config;
use thaladex_memory::mcp::{parse_json_i64_tolerant, parse_json_u64_tolerant};
use thaladex_memory::rerank::rerank_documents;

#[test]
fn v04_mcp_float_form_integers_accepted_and_fractions_rejected() {
    assert_eq!(parse_json_u64_tolerant(&json!(25)), Some(25));
    assert_eq!(parse_json_u64_tolerant(&json!(1000.0)), Some(1000));
    assert_eq!(parse_json_u64_tolerant(&json!(0.0)), Some(0));
    assert_eq!(parse_json_u64_tolerant(&json!(10.5)), None);
    assert_eq!(parse_json_u64_tolerant(&json!(-1.0)), None);
    assert_eq!(parse_json_u64_tolerant(&json!("10")), None);

    assert_eq!(parse_json_i64_tolerant(&json!(-42)), Some(-42));
    assert_eq!(parse_json_i64_tolerant(&json!(3600.0)), Some(3600));
    assert_eq!(parse_json_i64_tolerant(&json!(-5.0)), Some(-5));
    assert_eq!(parse_json_i64_tolerant(&json!(12.5)), None);
}

#[test]
fn v04_quantize_int8_rounding_and_non_finite_guards() {
    // Empty input
    let (q_empty, s_empty) = quantize_int8(&[]);
    assert!(q_empty.is_empty());
    assert_eq!(s_empty, 0.0);

    // Non-finite values rejected cleanly (zeroed + scale 0.0)
    let (q_nan, s_nan) = quantize_int8(&[1.0, f32::NAN, -0.5]);
    assert_eq!(q_nan, vec![0, 0, 0]);
    assert_eq!(s_nan, 0.0);
    let (q_inf, s_inf) = quantize_int8(&[f32::INFINITY, 0.25]);
    assert_eq!(q_inf, vec![0, 0]);
    assert_eq!(s_inf, 0.0);

    // Rounding (not truncation) preserves unit precision: 0.504 * 127 = 64.008 -> 64, 0.996 * 127 = 126.492 -> 126
    let (q_round, scale) = quantize_int8(&[1.0, 0.504, -0.504, 0.0]);
    assert!((scale - (1.0 / 127.0)).abs() < 1e-6);
    assert_eq!(q_round, vec![127, 64, -64, 0]);

    // Little-endian byte quantization rejects mismatched lengths and non-finite bytes
    assert!(quantize_int8_le_bytes(&[0u8; 3], 1).is_none());
    let mut nan_bytes = Vec::new();
    nan_bytes.extend_from_slice(&1.0f32.to_le_bytes());
    nan_bytes.extend_from_slice(&f32::NAN.to_le_bytes());
    assert!(quantize_int8_le_bytes(&nan_bytes, 2).is_none());
}

#[test]
fn v04_reranker_guards_empty_and_whitespace_queries() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = Config {
        state_root: dir.path().to_path_buf(),
        ..Config::default()
    };
    let docs = vec!["doc one".to_string(), "doc two".to_string()];
    assert!(rerank_documents(&cfg, Some("http://127.0.0.1:18629/v1/rerank"), "m", "   ", &docs, 2).is_none());
    assert!(rerank_documents(&cfg, Some("http://127.0.0.1:18629/v1/rerank"), "m", "query", &[], 2).is_none());
    assert!(rerank_documents(&cfg, Some("http://127.0.0.1:18629/v1/rerank"), "m", "query", &docs, 0).is_none());
}

#[test]
fn v04_sqlite_inline_12_byte_text_range_boundary() {
    // Regression guard inspired by sqlite-vec 12-byte inline text metadata boundary (11, 12, 13 bytes)
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute(
        "CREATE TABLE meta_range (id INTEGER PRIMARY KEY, tag TEXT NOT NULL)",
        [],
    )
    .unwrap();
    let k11 = "abcdefghijk";      // 11 bytes
    let k12 = "abcdefghijkl";     // 12 bytes (inline boundary)
    let k13 = "abcdefghijklm";    // 13 bytes (overflow boundary)
    for (i, k) in [(1i64, k11), (2, k12), (3, k13)] {
        conn.execute("INSERT INTO meta_range VALUES (?1, ?2)", (i, k))
            .unwrap();
    }
    let gt12: Vec<i64> = conn
        .prepare("SELECT id FROM meta_range WHERE tag > ?1 ORDER BY id")
        .unwrap()
        .query_map([k12], |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(gt12, vec![3]);

    let lt12: Vec<i64> = conn
        .prepare("SELECT id FROM meta_range WHERE tag < ?1 ORDER BY id")
        .unwrap()
        .query_map([k12], |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(lt12, vec![1]);

    let btw: Vec<i64> = conn
        .prepare("SELECT id FROM meta_range WHERE tag BETWEEN ?1 AND ?2 ORDER BY id")
        .unwrap()
        .query_map((k11, k13), |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(btw, vec![1, 2, 3]);
}

#[test]
fn sanitize_fts5_query_filters_stopwords_only_on_long_queries() {
    let short_q = thaladex_memory::memory::sanitize_fts5_query(
        "How long is my daily commute to work?",
    )
    .expect("short query should preserve all terms");
    assert!(short_q.contains("\"How\""));
    assert!(short_q.contains("\"my\""));
    assert!(short_q.contains("\"commute\""));

    let long_q = thaladex_memory::memory::sanitize_fts5_query(
        "I am planning to examine the items that were bought in the month before January 14 for my home decor          and compare those purchases with my kitchenware orders, furniture receipts, lighting invoices, paint supplies,          garden tools, shelving brackets, carpet pads, curtain rods, ceramic vases, and framing hardware.",
    )
    .expect("long query should filter stop words");
    assert!(long_q.contains("\"January\""));
    assert!(long_q.contains("\"framing\""));
    assert!(long_q.contains("\"hardware\""));
    assert!(!long_q.contains("\"the\""));
    assert!(!long_q.contains("\"my\""));
}

#[test]
fn long_query_up_to_8192_chars_is_accepted() {
    assert_eq!(thaladex_memory::search::MAX_QUERY_CHARS, 8192);
    assert!(thaladex_memory::search::validate_query(&"a".repeat(4000)).is_ok());
    assert!(thaladex_memory::search::validate_query(&"a".repeat(8192)).is_ok());
    assert!(thaladex_memory::search::validate_query(&"a".repeat(8193)).is_err());
}

#[test]
fn compile_context_emits_session_and_token_savings_telemetry() {
    let dir = tempfile::tempdir().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();

    let cfg = thaladex_memory::config::Config {
        vault_root: vault,
        state_root: state.clone(),
        ..Default::default()
    };

    let store = thaladex_memory::memory::MemoryStore::open(&state).unwrap();
    let topics = [
        ("Session 1", "Alice planned a winter hiking trip to Banff with detailed gear lists, insulated boots, avalanche beacons, stove fuel canisters, and multi-day route checkpoints."),
        ("Session 2", "Bob rebuilt his espresso grinder burrs, calibrated the PID boiler temperature to 93 degrees Celsius, and logged extraction yields across twelve light roast Ethiopian lots."),
        ("Session 3", "Carol tuned the SQLite WAL checkpoint interval, benchmarked FTS5 query latency on 100k documents, and documented memory footprint reductions for embedded Rust services."),
        ("Session 4", "Dave organized quarterly tax receipts, vehicle maintenance logs, home insurance renewals, and municipal utility statements into separate archival folders for audit review."),
    ];
    for (title, body) in topics {
        let ep = store
            .add_episode(&thaladex_memory::memory::NewEpisode {
                layer: "semantic".into(),
                corpus: "bench".into(),
                title: title.into(),
                content: body.into(),
                source: "test".into(),
            })
            .unwrap();
        store
            .add_fact(&thaladex_memory::memory::NewFact {
                episode_id: ep.id,
                statement: body.into(),
                ..Default::default()
            })
            .unwrap();
    }

    let req = thaladex_memory::compiler::CompileRequest {
        query: "What did Alice pack for the winter hiking trip to Banff?".to_string(),
        token_budget: 128,
        corpus: Some("bench".to_string()),
        include_vault: false,
        ..Default::default()
    };
    let resp = thaladex_memory::compiler::compile_context(&cfg, &req).unwrap();
    assert_eq!(resp.sessions_total, 4);
    assert!(resp.sessions_used >= 1 && resp.sessions_used <= resp.sessions_total);
    assert!(resp.corpus_tokens_est > resp.tokens_used);
    assert!(resp.tokens_saved_pct > 0.0 && resp.tokens_saved_pct <= 100.0);
}
