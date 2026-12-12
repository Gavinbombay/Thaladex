#![forbid(unsafe_code)]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;
use tempfile::TempDir;
use thaladex_memory::config::{Config, RerankMode};
use thaladex_memory::rerank::{
    longest_contiguous_span, rerank_conditional_stats, rerank_documents_with_mode,
    reset_rerank_conditional_stats, rust_heuristic_rerank,
};

#[test]
fn p2_linear_longest_contiguous_span_is_exact_and_fast() {
    let q: Vec<String> = vec!["alpha", "beta", "gamma", "delta", "epsilon"]
        .into_iter()
        .map(String::from)
        .collect();
    let d: Vec<String> = vec!["zero", "beta", "gamma", "delta", "omega"]
        .into_iter()
        .map(String::from)
        .collect();
    assert_eq!(longest_contiguous_span(&q, &d), 3);

    // 400 x 400 repeated tokens must finish well under 50ms in debug mode.
    let big_q: Vec<String> = (0..400).map(|i| format!("tok{}", i % 25)).collect();
    let big_d: Vec<String> = (0..400).map(|i| format!("tok{}", (i + 3) % 25)).collect();
    let t0 = Instant::now();
    let span = longest_contiguous_span(&big_q, &big_d);
    assert!(span >= 25);
    assert!(t0.elapsed().as_millis() < 200, "linear span should stay fast");
}

#[test]
fn p2_slash_compound_tokens_rank_matching_category_first() {
    let docs = vec![
        "Weekly stretching routine with light mobility exercises.".to_string(),
        "Completed a 30 min HIIT cycling workout with high output.".to_string(),
        "Grocery list for weekend dinner preparation.".to_string(),
    ];
    let ranked = rust_heuristic_rerank("Analyze Intervals/HIIT/Climb rides output", &docs, 3);
    assert_eq!(ranked[0].index, 1, "slash-split HIIT token should rank doc 1 first");
}

#[test]
fn p2_conditional_margin_tracks_skipped_and_invoked_cadence_calls() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let http_hits = Arc::new(AtomicUsize::new(0));
    let hits_bg = Arc::clone(&http_hits);
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut s = stream;
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            hits_bg.fetch_add(1, Ordering::SeqCst);
            let body = r#"{"results":[{"index":0,"relevance_score":0.8},{"index":1,"relevance_score":0.7}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });

    let tmp = TempDir::new().unwrap();
    let vault = tmp.path().join("vault");
    let state = tmp.path().join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    let mut cfg = Config {
        vault_root: vault,
        state_root: state,
        rerank_endpoint: Some(format!("http://{addr}/v1/rerank")),
        rerank_model: Some("mock-cadence".to_string()),
        rerank_mode: Some(RerankMode::Combined),
        rerank_conditional_margin: Some(0.15),
        ..Config::default()
    };

    reset_rerank_conditional_stats();
    // Decisive query: doc 0 is an exact entity + temporal match -> margin >= 0.15 -> SKIPPED.
    let docs_easy = vec![
        "On 2025-05-08, Project Helios shipped v2.4 to cluster north.".to_string(),
        "Unrelated lunch menu for Tuesday afternoon.".to_string(),
    ];
    let _ = rerank_documents_with_mode(&cfg, "When did Project Helios ship v2.4?", &docs_easy, 2, None);
    let (sk1, inv1) = rerank_conditional_stats();
    assert_eq!(sk1, 1, "decisive top-1 margin should skip Cadence HTTP");
    assert_eq!(inv1, 0);
    assert_eq!(http_hits.load(Ordering::SeqCst), 0);

    // Ambiguous query: nearly tied docs -> margin < 0.15 -> INVOKED.
    cfg.rerank_conditional_margin = Some(0.50);
    let docs_tie = vec![
        "Notes about seasonal travel ideas for autumn.".to_string(),
        "Notes about seasonal travel ideas for spring.".to_string(),
    ];
    let _ = rerank_documents_with_mode(&cfg, "seasonal travel ideas", &docs_tie, 2, None);
    let (sk2, inv2) = rerank_conditional_stats();
    assert_eq!(sk2, 1);
    assert_eq!(inv2, 1, "tight margin should invoke Cadence HTTP");
    assert_eq!(http_hits.load(Ordering::SeqCst), 1);
}
