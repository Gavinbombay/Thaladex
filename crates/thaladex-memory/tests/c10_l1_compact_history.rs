//! Cycle 10 L1: compact date tags, history score units, and neighbor eligibility.

use std::fs;
use tempfile::TempDir;
use thaladex_memory::cognitive::{
    ResolvedRelativeDate, format_resolved_date_note, format_resolved_dates,
    resolve_relative_dates_opt,
};
use thaladex_memory::compiler::{CompileRequest, PackFormat, compile_context};
use thaladex_memory::config::{Config, RerankMode};
use thaladex_memory::memory::{MemoryStore, NewEpisode, NewFact};

fn test_config(dir: &TempDir) -> Config {
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        rerank_endpoint: None,
        llm_endpoint: None,
        ..Config::default()
    }
}

fn add_episode(store: &MemoryStore, corpus: &str, title: &str, content: &str) -> i64 {
    store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: corpus.into(),
            title: title.into(),
            content: content.into(),
            source: "c10-l1".into(),
        })
        .unwrap()
        .id
}

fn add_fact(
    store: &MemoryStore,
    episode_id: i64,
    statement: &str,
    confidence: f64,
    valid_from: Option<&str>,
    supersedes: Option<i64>,
) -> i64 {
    store
        .add_fact(&NewFact {
            episode_id,
            statement: statement.into(),
            confidence,
            valid_from: valid_from.map(str::to_string),
            supersedes_fact_id: supersedes,
            status: "active".into(),
            ..NewFact::default()
        })
        .unwrap()
        .id
}

fn compile_query(
    cfg: &Config,
    query: &str,
    corpus: &str,
    rerank: bool,
) -> thaladex_memory::compiler::CompileResponse {
    compile_context(
        cfg,
        &CompileRequest {
            query: query.into(),
            corpus: Some(corpus.into()),
            layer: Some("project".into()),
            token_budget: 1600,
            max_candidates: 24,
            diversity_lambda: 0.9,
            min_score_ratio: Some(0.0),
            min_items: Some(1),
            pack_format: PackFormat::Markdown,
            include_core_blocks: false,
            include_vault: false,
            include_foresight: false,
            include_scenes: false,
            include_trajectories: false,
            expand_neighbors: true,
            rerank_mode: rerank.then_some(RerankMode::RustHeuristic),
            ..CompileRequest::default()
        },
    )
    .unwrap()
}

#[test]
fn compact_date_annotation_keeps_anchor_and_iso_and_shrinks_tag() {
    let verbose = "[resolved dates (anchor 2025-07-20): yesterday = July 19, 2025 (2025-07-19)]";
    let note =
        format_resolved_date_note("The prototype shipped yesterday.", "2025-07-20T12:00:00Z")
            .expect("explicit anchor must resolve yesterday");
    assert_eq!(
        note,
        "[dates @2025-07-20: yesterday=July 19, 2025 (2025-07-19)]"
    );
    assert!(note.contains("@2025-07-20"), "anchor dropped: {note}");
    assert!(note.contains("July 19, 2025"), "readable prose dropped: {note}");
    assert!(note.contains("(2025-07-19)"), "iso dropped: {note}");
    let saved_bytes = verbose.len().saturating_sub(note.len());
    assert!(
        saved_bytes >= 16,
        "expected >= 16 fewer tag bytes while keeping readable prose, saved {saved_bytes} (verbose {}, compact {})",
        verbose.len(),
        note.len()
    );

    let bare = format_resolved_dates(&[ResolvedRelativeDate {
        phrase: "yesterday".into(),
        iso_date: "2025-07-19".into(),
        readable: "July 19, 2025".into(),
        anchor_date: None,
    }])
    .unwrap();
    assert_eq!(bare, "[dates: yesterday=July 19, 2025 (2025-07-19)]");

    let switched = format_resolved_dates(
        &resolve_relative_dates_opt(
            "On 2025-07-20 the gauge calibrated yesterday. On 2024-03-02 the lens was cleaned yesterday.",
            None,
        ),
    )
    .unwrap();
    assert_eq!(
        switched,
        "[dates @2025-07-20: yesterday=July 19, 2025 (2025-07-19), @2024-03-02: yesterday=March 1, 2024 (2024-03-01)]"
    );
    assert!(switched.contains("@2025-07-20") && switched.contains("@2024-03-02"));
    assert!(switched.contains("2025-07-19") && switched.contains("2024-03-01"));
}

#[test]
fn restored_predecessor_stays_near_active_blended_score() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let corpus = "c10l1_hist";
    let depth_ep = add_episode(&store, corpus, "Depth log", "Pier gauge notebook.");
    let sensor_ep = add_episode(&store, corpus, "Sensor log", "Calibration notebook.");
    let old_id = add_fact(
        &store,
        depth_ep,
        "Harbor depth was twelve meters.",
        1.0,
        Some("2026-01-10T00:00:00Z"),
        None,
    );
    add_fact(
        &store,
        depth_ep,
        "Harbor depth is forty meters.",
        1.0,
        Some("2026-06-01T00:00:00Z"),
        Some(old_id),
    );
    add_fact(
        &store,
        sensor_ep,
        "Harbor depth sensor logged calibration drift on the east pier.",
        1.0,
        Some("2026-06-02T00:00:00Z"),
        None,
    );
    drop(store);

    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "What was the previous harbor depth before the reading was replaced?".into(),
            corpus: Some(corpus.into()),
            layer: Some("project".into()),
            token_budget: 1600,
            max_candidates: 24,
            diversity_lambda: 0.9,
            min_score_ratio: Some(0.0),
            min_items: Some(1),
            pack_format: PackFormat::Markdown,
            include_core_blocks: false,
            include_vault: false,
            include_foresight: false,
            include_scenes: false,
            include_trajectories: false,
            expand_neighbors: false,
            rerank_mode: Some(RerankMode::RustHeuristic),
            ..CompileRequest::default()
        },
    )
    .unwrap();

    let active = resp
        .selected
        .iter()
        .find(|item| item.kind == "fact" && item.text.contains("forty meters"))
        .unwrap_or_else(|| panic!("active successor missing: {:?}", resp.selected));
    let pred = resp
        .selected
        .iter()
        .find(|item| item.kind == "fact" && item.text.contains("twelve meters"))
        .unwrap_or_else(|| panic!("restored predecessor missing: {:?}", resp.selected));
    let ratio = pred.score / active.score;
    assert!(
        (ratio - 0.99).abs() < 0.02,
        "predecessor score {} should be ~0.99x active blended {}, ratio {ratio}",
        pred.score,
        active.score
    );
    assert!(
        ratio > 0.5,
        "raw-RRF restoration would be ~0.03x, got {ratio}"
    );
}

#[test]
fn historical_date_restore_skips_unrelated_global_match() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let corpus = "c10l1_scope";
    let depth_ep = add_episode(&store, corpus, "Gauge notebook", "Sounding notes.");
    let paint_ep = add_episode(&store, corpus, "Pigment notebook", "Color chips only.");
    let old_depth = add_fact(
        &store,
        depth_ep,
        "Harbor depth was twelve meters.",
        1.0,
        Some("2026-01-10T00:00:00Z"),
        None,
    );
    add_fact(
        &store,
        depth_ep,
        "Harbor depth is forty meters.",
        1.0,
        Some("2026-03-05T00:00:00Z"),
        Some(old_depth),
    );
    let old_paint = add_fact(
        &store,
        paint_ep,
        "Lighthouse paint was cobalt.",
        1.0,
        Some("2026-01-12T00:00:00Z"),
        None,
    );
    add_fact(
        &store,
        paint_ep,
        "Lighthouse paint is white.",
        1.0,
        Some("2026-04-01T00:00:00Z"),
        Some(old_paint),
    );
    drop(store);

    let resp = compile_query(
        &cfg,
        "What harbor depth was recorded in January 2026?",
        corpus,
        false,
    );
    assert!(
        resp.compiled_text.contains("twelve meters"),
        "linked January predecessor must stay: {}",
        resp.compiled_text
    );
    assert!(
        !resp.compiled_text.contains("cobalt"),
        "unrelated January chain must not be promoted: {}",
        resp.compiled_text
    );
}

#[test]
fn disqualified_anchor_does_not_steal_neighbor_slot() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let corpus = "c10l1_nbr";
    for (idx, color) in ["red", "blue", "green", "amber"].iter().enumerate() {
        let ep = add_episode(
            &store,
            corpus,
            &format!("Kayak note {idx}"),
            "Wishlist paddle notes.",
        );
        add_fact(
            &store,
            ep,
            &format!(
                "I did not purchase the {color} kayak and I am considering buying a spare paddle."
            ),
            1.0,
            None,
            None,
        );
    }
    let bought_ep = add_episode(&store, corpus, "Canoe note", "Shop receipt notes.");
    add_fact(
        &store,
        bought_ep,
        "I purchased a cedar canoe and completed the purchase at the harbor shop.",
        0.15,
        None,
        None,
    );
    add_fact(
        &store,
        bought_ep,
        "The cedar canoe included a brass compass in the bow locker.",
        0.15,
        None,
        None,
    );
    drop(store);

    let resp = compile_query(&cfg, "What did I purchase?", corpus, false);
    assert!(
        resp.compiled_text.contains("cedar canoe"),
        "eligible purchase must remain: {}",
        resp.compiled_text
    );
    assert!(
        resp.compiled_text.contains("brass compass"),
        "disqualified anchors must not consume the expansion slot: {}",
        resp.compiled_text
    );
    assert!(
        resp.dropped
            .iter()
            .any(|item| item.why_dropped == "ineligible_condition"),
        "expected disqualified kayaks to be dropped, got {:?}",
        resp.dropped
            .iter()
            .map(|item| item.why_dropped.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        !resp.compiled_text.contains("spare paddle"),
        "disqualified kayak text must stay out: {}",
        resp.compiled_text
    );
}

#[test]
fn compact_date_annotation_preserves_month_and_weekend_prose() {
    let weekend = format_resolved_dates(&[ResolvedRelativeDate {
        phrase: "last weekend".into(),
        iso_date: "2023-07-15".into(),
        readable: "weekend of July 15-16, 2023".into(),
        anchor_date: Some("2023-07-17".into()),
    }])
    .unwrap();
    assert_eq!(
        weekend,
        "[dates @2023-07-17: last weekend=weekend of July 15-16, 2023 (2023-07-15)]"
    );
    let iso_only = format_resolved_dates(&[ResolvedRelativeDate {
        phrase: "yesterday".into(),
        iso_date: "2023-07-16".into(),
        readable: "2023-07-16".into(),
        anchor_date: Some("2023-07-17".into()),
    }])
    .unwrap();
    assert_eq!(iso_only, "[dates @2023-07-17: yesterday=2023-07-16]");
}

#[test]
fn post_rerank_stage1_pool_widening_truncates_to_max_candidates() {
    let dir = TempDir::new().unwrap();
    let mut cfg = test_config(&dir);
    cfg.rerank_candidates = Some(32);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let corpus = "c10_trunc";
    for i in 0..10 {
        let ep = add_episode(&store, corpus, &format!("Log {i}"), &format!("sensor reading entry {i}"));
        add_fact(
            &store,
            ep,
            &format!("sensor reading calibration value {i} at pier station"),
            0.9,
            None,
            None,
        );
    }
    let res = compile_context(
        &cfg,
        &CompileRequest {
            query: "sensor reading calibration pier station".into(),
            corpus: Some(corpus.into()),
            max_candidates: 4,
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            rerank_mode: Some(RerankMode::Combined),
            ..Default::default()
        },
    )
    .unwrap();
    let mem_items = res
        .selected
        .iter()
        .filter(|it| it.kind == "fact" || it.kind == "episode")
        .count();
    assert!(
        mem_items <= 4,
        "expected <= 4 memory items after post-rerank truncation, got {mem_items}"
    );
}
