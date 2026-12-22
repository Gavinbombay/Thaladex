use std::collections::BTreeMap;
use serde_json::json;
use tempfile::TempDir;
use thaladex_memory::compiler::{
    self, CandidateItem, CompileRequest, PackFormat, estimate_tokens,
};
use thaladex_memory::config::Config;
use thaladex_memory::memory::{MemoryStore, NewEpisode, NewFact};
use thaladex_memory::mcp;

#[test]
fn bpe_calibrated_estimator_accounts_for_timestamps_digits_and_punctuation() {
    // Conversational dialogue with timestamps/colons/parens must NOT suffer prose overcharging.
    let dialogue = "[Session 14 | 1:56 pm on 8 May, 2023] Elena (D14:23): Hey Marcus! Did you book flight #4821 on 2023-05-19?";
    let est = estimate_tokens(dialogue);
    assert!(
        (24..=34).contains(&est),
        "expected prose-calibrated estimate in [24, 34] for conversational dialogue, got {est}"
    );

    let prose = "The aurora warranty covers every residential refrigerator motor for ten years.";
    let prose_est = estimate_tokens(prose);
    assert!(
        (12..=30).contains(&prose_est),
        "unexpected prose estimate {prose_est}"
    );

    // Dense structured timestamped/tabular/JSON/CJK payloads must preserve BPE-safe bounds.
    let dense_tsv = "Date\tWorkout\tOutput\tCadence\tResistance\tCalories\n                     2025-01-01\t30m HIIT\t312\t88\t46\t410\n                     2025-01-02\t45m PZ\t468\t84\t49\t590\n                     2025-01-03\t20m Climb\t225\t72\t58\t295";
    let tsv_est = estimate_tokens(dense_tsv);
    assert!(
        tsv_est >= 95,
        "expected dense BPE estimate >= 95 for TSV tabular payload, got {tsv_est}"
    );

    let dense_csv = "2025-05-19T13:56:01Z,node-01,latency_ms=48.2,status=200,bytes=1024\n                     2025-05-19T13:56:02Z,node-02,latency_ms=51.7,status=200,bytes=2048\n                     2025-05-19T13:56:03Z,node-03,latency_ms=63.4,status=503,bytes=512\n                     2025-05-19T13:56:04Z,node-04,latency_ms=44.9,status=200,bytes=4096";
    let csv_est = estimate_tokens(dense_csv);
    assert!(
        csv_est >= 165,
        "expected dense BPE estimate >= 165 for dense timestamped log, got {csv_est}"
    );
}

#[test]
fn whole_item_fitting_drops_whole_items_rebuilds_citations_and_reports_omitted_support() {
    let cands = vec![
        CandidateItem {
            id: "fact:1".into(),
            kind: "fact".into(),
            citation: "episode:1#fact:1".into(),
            text: "[Session 1 | 2025-03-01] Elena: Primary telemetry checkpoint alpha_01 confirmed.".into(),
            raw_score: 0.98,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:2".into(),
            kind: "fact".into(),
            citation: "episode:2#fact:2".into(),
            text: "[Session 2 | 2025-03-02] Marcus: Secondary telemetry checkpoint beta_02 confirmed.".into(),
            raw_score: 0.90,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:3".into(),
            kind: "fact".into(),
            citation: "episode:3#fact:3".into(),
            text: "[Session 3 | 2025-03-03] Priya: Tertiary telemetry checkpoint gamma_03 confirmed.".into(),
            raw_score: 0.80,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
    ];

    let mut resp = compiler::compile_candidates("telemetry checkpoint", cands, 1024, 0.72, PackFormat::Compact);
    assert_eq!(resp.selected.len(), 3);
    assert_eq!(resp.citation_map.len(), 3);
    assert_eq!(resp.omitted_support.count, 0);
    assert_eq!(resp.omitted_support.reason, "none");

    // Supply exact caller token counts: 50 + 50 + 50, max_reader_tokens=160, reserved_output_tokens=40 => effective=120
    // Only 2 whole items fit (50 + 50 + small wrapper <= 120); 3rd item must be dropped whole, never mid-cut.
    let mut exact_counts = BTreeMap::new();
    exact_counts.insert("fact:1".to_string(), 50);
    exact_counts.insert("fact:2".to_string(), 50);
    exact_counts.insert("fact:3".to_string(), 50);

    compiler::fit_whole_items(&mut resp, Some(160), Some(40), Some(&exact_counts));
    assert_eq!(resp.selected.len(), 2);
    assert_eq!(resp.citation_map.len(), 2);
    assert_eq!(resp.citation_map[0].index, 1);
    assert_eq!(resp.citation_map[0].id, resp.selected[0].id);
    assert_eq!(resp.citation_map[1].index, 2);
    assert_eq!(resp.citation_map[1].id, resp.selected[1].id);
    assert!(!resp.compiled_text.contains("[3]"));
    assert_eq!(resp.omitted_support.count, 1);
    assert_eq!(resp.omitted_support.reason, "budget_exceeded");
    assert_eq!(resp.omitted_support.effective_budget, 120);
    assert_eq!(resp.omitted_support.reserved_output_tokens, 40);
    assert!(resp.omitted_support.rendered_tokens_est <= 120);

    // Insufficient capacity: reserved leaves only 20 tokens -> 0 items fit, honest insufficient_capacity
    compiler::fit_whole_items(&mut resp, Some(60), Some(40), Some(&exact_counts));
    assert!(resp.selected.is_empty());
    assert!(resp.citation_map.is_empty());
    assert_eq!(resp.omitted_support.reason, "insufficient_capacity");
    assert_eq!(resp.why_empty.as_deref(), Some("insufficient_capacity"));
}

#[test]
fn compile_context_and_mcp_envelope_enforce_reader_budget_and_disclose_omissions() {
    let tmp = TempDir::new().unwrap();
    let vault = tmp.path().join("vault");
    let state = tmp.path().join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();

    let store = MemoryStore::open(&state).unwrap();
    for i in 1..=6 {
        let ep = store
            .add_episode(&NewEpisode {
                layer: "agent_memory".into(),
                corpus: "budget_test".into(),
                title: format!("Session {i}"),
                content: format!(
                    "[Session {i} | 10:{:02} am on {i} March, 2025] Elena (D{i}:12): Checked telemetry sensor node_{i:03} value=9.{i}V.",
                    10 + i
                ),
                source: "chat".into(),
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!(
                    "Telemetry sensor node_{i:03} reported nominal voltage 9.{i}V on 2025-03-{:02}.",
                    i
                ),
                confidence: 0.9,
                status: "active".into(),
                ..Default::default()
            })
            .unwrap();
    }

    let cfg = Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        ..Default::default()
    };

    // Tight reader budget via CompileRequest: max_reader_tokens=160, reserved_output_tokens=60 => effective=100
    let req = CompileRequest {
        query: "telemetry sensor nominal voltage".into(),
        corpus: Some("budget_test".into()),
        token_budget: 512,
        max_reader_tokens: Some(160),
        reserved_output_tokens: Some(60),
        include_vault: false,
        include_core_blocks: false,
        pack_format: PackFormat::Compact,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    assert_eq!(resp.token_budget, 100);
    assert!(resp.omitted_support.rendered_tokens_est <= 100);
    assert_eq!(resp.citation_map.len(), resp.selected.len());
    assert!(resp.omitted_support.count >= 1);
    assert_eq!(resp.omitted_support.reason, "budget_exceeded");
    assert_eq!(
        resp.resolved_policy["budget_basis"].as_str(),
        Some("calibrated_bpe_rendered_tokens")
    );

    // MCP delivery_envelope exposes rebuilt citation_map and omitted_support
    let args = json!({
        "query": "telemetry sensor nominal voltage",
        "corpus": "budget_test",
        "token_budget": 512,
        "max_reader_tokens": 160,
        "reserved_output_tokens": 60,
        "include_vault": false,
        "include_core_blocks": false,
        "delivery_envelope": true
    });
    let env = mcp::call(&cfg, "memory_compile_context", &args).unwrap();
    assert!(env["omitted_support"]["count"].as_u64().unwrap() >= 1);
    assert_eq!(env["omitted_support"]["effective_budget"].as_u64(), Some(100));
    assert!(!env["citation_map"].as_array().unwrap().is_empty());
}
