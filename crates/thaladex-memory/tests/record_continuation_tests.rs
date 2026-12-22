use std::path::Path;
use tempfile::tempdir;
use thaladex_memory::compiler::{self, CompileRequest, PackFormat};
use thaladex_memory::config::Config;
use thaladex_memory::memory::{MemoryStore, NewEpisode, NewFact};

fn test_config(root: &Path) -> Config {
    let vault = root.join("vault");
    let state = root.join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        compile_cache_entries: Some(64),
        ..Default::default()
    }
}

fn add_ep(store: &MemoryStore, layer: &str, corpus: &str, title: &str, source: &str) -> i64 {
    store
        .add_episode(&NewEpisode {
            layer: layer.to_string(),
            corpus: corpus.to_string(),
            title: title.to_string(),
            content: title.to_string(),
            source: source.to_string(),
        })
        .unwrap()
        .id
}

fn add_f(store: &MemoryStore, ep_id: i64, stmt: &str, status: &str) -> i64 {
    store
        .add_fact(&NewFact {
            episode_id: ep_id,
            statement: stmt.to_string(),
            confidence: 0.9,
            status: status.to_string(),
            valid_from: Some("2026-01-01T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap()
        .id
}

fn compile_q(
    cfg: &Config,
    layer: &str,
    corpus: &str,
    query: &str,
    budget: usize,
) -> thaladex_memory::compiler::CompileResponse {
    compiler::compile_context(
        cfg,
        &CompileRequest {
            query: query.to_string(),
            layer: Some(layer.to_string()),
            corpus: Some(corpus.to_string()),
            token_budget: budget,
            pack_format: PackFormat::Markdown,
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn verified_overlap_restores_mid_token_outcome_and_records_joined_ref() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = add_ep(&store, "ops", "run", "audit-log", "unit-src");
    let f1 = add_f(
        &store,
        ep,
        "[Chunk 1/3] Inspection job #7788 started for node Alpha-09 at 10:00 UTC.\nStage check: payload digest prefix [sha256:9f8a",
        "active",
    );
    let f2 = add_f(
        &store,
        ep,
        "[Chunk 2/3] Stage check: payload digest prefix [sha256:9f8a22bc] FAILED verification against reference marker ZETA-OUTCOME-LOST.",
        "active",
    );
    let _f3 = add_f(
        &store,
        ep,
        "[Chunk 3/3] reference marker ZETA-OUTCOME-LOST.\n\nInspection job #7799 unrelated clean run completed OK.",
        "active",
    );
    let resp = compile_q(&cfg, "ops", "run", "Inspection job #7788 digest outcome", 2048);
    assert!(
        resp.compiled_text
            .contains("FAILED verification against reference marker ZETA-OUTCOME-LOST"),
        "expected restored outcome in compiled_text:\n{}",
        resp.compiled_text
    );
    let f2_selected = resp.selected.iter().any(|s| s.id == format!("fact:{f2}"));
    assert!(
        f2_selected || resp.joined_refs.get(&format!("fact:{f1}")) == Some(&vec![format!("fact:{f2}")]),
        "expected either f2 selected or joined_refs provenance for stitched continuation"
    );
}

#[test]
fn stops_at_blank_line_record_boundary_without_gluing_next_record() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = add_ep(&store, "ops", "bnd", "batch", "unit-src");
    let f1 = add_f(
        &store,
        ep,
        "[Chunk 1/2] Record A-101 checkpoint: reading sensor channel beta value [14.",
        "active",
    );
    let f2 = add_f(
        &store,
        ep,
        "[Chunk 2/2] sensor channel beta value [14.72 kPa] status=ALERT.\n\nRecord B-202 separate unrelated entry marker=NEVER_GLUE_THIS.",
        "active",
    );
    add_f(&store, ep, "Record A-101 sensor channel beta baseline calibration verified clean at morning shift start omega psi chi phi.", "active");
    add_f(&store, ep, "Record A-101 sensor channel beta temperature voltage pressure drift nominal afternoon check sigma tau upsilon.", "active");
    add_f(&store, ep, "Record A-101 sensor channel beta maintenance replacement gasket torque seal evening log lambda kappa mu.", "active");
    let resp = compile_q(&cfg, "ops", "bnd", "Record A-101 sensor channel beta", 96);
    assert!(resp.tokens_used <= 96, "exceeded budget: {}", resp.tokens_used);
    let item1 = resp
        .selected
        .iter()
        .find(|s| s.id == format!("fact:{f1}"))
        .expect("fact:f1 selected");
    assert!(!resp.selected.iter().any(|s| s.id == format!("fact:{f2}")), "test setup: f2 should have been dropped");
    assert!(
        item1.text.contains("status=ALERT."),
        "missing cut record tail: {} | selected={:?} dropped={:?} joined={:?}",
        item1.text, resp.selected.iter().map(|x| (&x.id, x.tokens, x.score)).collect::<Vec<_>>(), resp.dropped.iter().map(|x| (&x.id, x.tokens, &x.why_dropped)).collect::<Vec<_>>(), resp.joined_refs
    );
    assert!(
        !item1.text.contains("NEVER_GLUE_THIS"),
        "glued next record into f1: {}",
        item1.text
    );
}

#[test]
fn withdrawn_source_continuation_never_stitches_or_leaks() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    // Same-episode retracted continuation fact
    let ep = add_ep(&store, "ops", "wd", "batch-wd", "src-wd-keep");
    let f1 = add_f(
        &store,
        ep,
        "[Chunk 1/2] Entry Q-550 verification status: awaiting final seal token [SEAL-",
        "active",
    );
    let f2 = add_f(
        &store,
        ep,
        "[Chunk 2/2] awaiting final seal token [SEAL-9911] SECRET_WITHDRAWN_RESULT.",
        "active",
    );
    store
        .connection()
        .execute("UPDATE facts SET status='retracted' WHERE id=?1", [f2])
        .unwrap();
    let resp = compile_q(&cfg, "ops", "wd", "Entry Q-550 verification status", 2048);
    assert!(
        !resp.compiled_text.contains("SECRET_WITHDRAWN_RESULT"),
        "retracted continuation leaked:\n{}",
        resp.compiled_text
    );
    assert!(!resp.joined_refs.contains_key(&format!("fact:{f1}")));

    // Real MemoryStore::withdraw_source_scoped path on separate continuation episode
    let ep_a = add_ep(&store, "ops", "wds", "entry-part-1", "src-active-a");
    let ep_b = add_ep(&store, "ops", "wds", "entry-part-2", "src-withdraw-b");
    let fa = add_f(
        &store,
        ep_a,
        "[Chunk 1/2] Entry W-880 inspection trace: pending result code [CODE-",
        "active",
    );
    let _fb = add_f(
        &store,
        ep_b,
        "[Chunk 2/2] pending result code [CODE-777] SECRET_SCOPED_WITHDRAWN.",
        "active",
    );
    store
        .withdraw_source_scoped(
            Some("src-withdraw-b"),
            None,
            None,
            Some("unit-test"),
            Some("ops"),
            Some("wds"),
        )
        .unwrap();
    let r2 = compile_q(&cfg, "ops", "wds", "Entry W-880 inspection trace", 2048);
    assert!(
        !r2.compiled_text.contains("SECRET_SCOPED_WITHDRAWN"),
        "scoped withdrawn continuation leaked:\n{}",
        r2.compiled_text
    );
    assert!(!r2.joined_refs.contains_key(&format!("fact:{fa}")));
}

#[test]
fn excluded_continuation_never_stitches_or_leaks() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = add_ep(&store, "ops", "exc", "batch-exc", "unit-src");
    let f1 = add_f(
        &store,
        ep,
        "[Chunk 1/2] Ticket T-300 diagnostic line: waiting for final verdict code [VERD-",
        "active",
    );
    let _f2 = add_f(
        &store,
        ep,
        "[Chunk 2/2] waiting for final verdict code [VERD-404] DO_NOT_EMIT_EXCLUDED.",
        "active",
    );
    let resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Ticket T-300 diagnostic verdict".to_string(),
            layer: Some("ops".to_string()),
            corpus: Some("exc".to_string()),
            token_budget: 2048,
            pack_format: PackFormat::Markdown,
            expand_neighbors: false,
            exclude_texts: vec!["[Chunk 2/2] waiting for final verdict code [VERD-404] DO_NOT_EMIT_EXCLUDED.".to_string()],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !resp.compiled_text.contains("DO_NOT_EMIT_EXCLUDED"),
        "excluded continuation leaked:\n{}",
        resp.compiled_text
    );
    assert!(!resp.joined_refs.contains_key(&format!("fact:{f1}")));
}

#[test]
fn superseded_continuation_never_stitches() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = add_ep(&store, "ops", "sup", "batch-sup", "unit-src");
    let f1 = add_f(
        &store,
        ep,
        "[Chunk 1/2] Ticket S-120 audit line: waiting on final clearance [CLR-",
        "active",
    );
    let f2 = add_f(
        &store,
        ep,
        "[Chunk 2/2] waiting on final clearance [CLR-88] OLD_SUPERSEDED_VERDICT.",
        "active",
    );
    store
        .connection()
        .execute("UPDATE facts SET status='superseded' WHERE id=?1", [f2])
        .unwrap();
    let resp = compile_q(&cfg, "ops", "sup", "Ticket S-120 audit clearance", 2048);
    assert!(
        !resp.compiled_text.contains("OLD_SUPERSEDED_VERDICT"),
        "superseded continuation leaked:\n{}",
        resp.compiled_text
    );
    assert!(!resp.joined_refs.contains_key(&format!("fact:{f1}")));
}

#[test]
fn different_episode_or_missing_overlap_or_repeated_writes_stay_unmerged() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    // Case A: different episode_id
    let ep1 = add_ep(&store, "ops", "sep", "session-1", "s1");
    let ep2 = add_ep(&store, "ops", "sep", "session-2", "s2");
    let fa = add_f(
        &store,
        ep1,
        "[Chunk 1/2] Report X-101 partial metric [VAL-",
        "active",
    );
    let _fb = add_f(
        &store,
        ep2,
        "[Chunk 2/2] partial metric [VAL-99] CROSS_EPISODE_MUST_NOT_MERGE.",
        "active",
    );
    let ra = compile_q(&cfg, "ops", "sep", "Report X-101 metric", 2048);
    assert!(!ra.joined_refs.contains_key(&format!("fact:{fa}")));

    // Case B: ambiguous join (no verbatim overlap)
    let ep3 = add_ep(&store, "ops", "noov", "session-3", "s3");
    let fc = add_f(
        &store,
        ep3,
        "[Chunk 1/2] Report Y-202 partial metric [VAL-",
        "active",
    );
    let _fd = add_f(
        &store,
        ep3,
        "[Chunk 2/2] COMPLETELY DIFFERENT START NO_OVERLAP_TAG.",
        "active",
    );
    let rb = compile_q(&cfg, "ops", "noov", "Report Y-202 metric", 2048);
    assert!(!rb.joined_refs.contains_key(&format!("fact:{fc}")));

    // Case C: clean boundary before blank line (repeated independent records)
    let ep4 = add_ep(&store, "ops", "clean", "session-4", "s4");
    let fe = add_f(
        &store,
        ep4,
        "[Chunk 1/2] Entry Z-303 finished status=OK",
        "active",
    );
    let _ff = add_f(
        &store,
        ep4,
        "[Chunk 2/2] Entry Z-303 finished status=OK\n\nEntry Z-304 next independent write.",
        "active",
    );
    let rc = compile_q(&cfg, "ops", "clean", "Entry Z-303 finished", 2048);
    assert!(!rc.joined_refs.contains_key(&format!("fact:{fe}")));
}

#[test]
fn incomplete_tail_and_last_chunk_stay_cleanly_unmerged() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = add_ep(&store, "ops", "tail", "batch-tail", "s5");
    let f1 = add_f(
        &store,
        ep,
        "[Chunk 3/3] Final record K-900 still open [END-",
        "active",
    );
    let r = compile_q(&cfg, "ops", "tail", "Final record K-900", 2048);
    assert!(!r.joined_refs.contains_key(&format!("fact:{f1}")));
}

#[test]
fn budget_constrained_completion_displaces_only_strictly_lower_scored_item() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = add_ep(&store, "ops", "disp", "disp-batch", "s6");
    let f_high = add_f(
        &store,
        ep,
        "[Chunk 1/2] Priority alpha sensor audit record checkpoint status open bracket [VAL-42",
        "active",
    );
    let f_cont = add_f(
        &store,
        ep,
        "[Chunk 2/2] checkpoint status open bracket [VAL-4299] FINAL_STATUS_CONFIRMED_FAILED_VERIFY.",
        "active",
    );
    add_f(&store, ep, "Priority alpha sensor audit record checkpoint baseline nominal omega psi chi phi alpha beta gamma delta.", "active");
    add_f(&store, ep, "Priority alpha sensor audit record checkpoint thermal drift nominal sigma tau upsilon epsilon zeta eta.", "active");
    add_f(&store, ep, "Priority alpha sensor audit record checkpoint gasket torque seal lambda kappa mu theta iota.", "active");
    add_f(&store, ep, "Priority alpha sensor audit record checkpoint calibration check rho nu xi omicron pi.", "active");
    add_f(&store, ep, "Priority alpha sensor audit record checkpoint housing bearing alignment beta gamma delta epsilon.", "active");
    add_f(&store, ep, "Priority alpha sensor audit record checkpoint voltage current regulator diode theta iota kappa lambda.", "active");
    let resp = compile_q(&cfg, "ops", "disp", "Priority alpha sensor audit record checkpoint VAL-42", 148);
    assert!(resp.tokens_used <= 148, "exceeded budget: {}", resp.tokens_used);
    assert!(!resp.selected.iter().any(|s| s.id == format!("fact:{f_cont}")), "test setup: f_cont should have been dropped");
    let sel_high = resp.selected.iter().find(|s| s.id == format!("fact:{f_high}"));
    assert!(sel_high.is_some(), "expected high-scored fact to remain selected:\n{}", resp.compiled_text);
    assert!(
        sel_high.unwrap().text.contains("FINAL_STATUS_CONFIRMED_FAILED_VERIFY"),
        "expected continuation stitched under tight budget:\n{}",
        sel_high.unwrap().text
    );
    assert_eq!(
        resp.joined_refs.get(&format!("fact:{f_high}")),
        Some(&vec![format!("fact:{f_cont}")])
    );

    // Even tighter budget where nothing strictly lower-scored can free enough space -> must abort cleanly.
    let tight = compile_q(&cfg, "ops", "disp", "Priority alpha sensor audit record checkpoint", 32);
    // Even if min_items retains base items, continuation MUST abort cleanly without overflowing further.
    assert!(!tight.joined_refs.contains_key(&format!("fact:{f_high}")));
}

#[test]
fn dense_line_log_closes_only_cut_line_without_gluing_subsequent_entries() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = add_ep(&store, "ops", "dense", "dense-log", "s7");
    let f1 = add_f(
        &store,
        ep,
        "[Chunk 1/2] 16:00 INFO dense-op boot sequence complete\n16:05 INFO emitted marker [PART-AL",
        "active",
    );
    let f2 = add_f(
        &store,
        ep,
        "[Chunk 2/2] 16:05 INFO emitted marker [PART-ALPHA-OK]\n16:06 INFO unrelated next entry DO_NOT_GLUE_LINE2\n16:07 INFO unrelated next entry DO_NOT_GLUE_LINE3",
        "active",
    );
    add_f(&store, ep, "16:00 INFO dense-op boot sequence complete baseline nominal omega psi chi phi.", "active");
    add_f(&store, ep, "16:00 INFO dense-op boot sequence complete thermal nominal sigma tau upsilon.", "active");
    add_f(&store, ep, "16:00 INFO dense-op boot sequence complete gasket seal lambda kappa mu.", "active");
    let resp = compile_q(&cfg, "ops", "dense", "dense-op boot sequence complete", 104);
    assert!(!resp.selected.iter().any(|s| s.id == format!("fact:{f2}")), "test setup: f2 should be dropped");
    let item1 = resp.selected.iter().find(|s| s.id == format!("fact:{f1}")).expect("f1 selected");
    assert!(item1.text.contains("[PART-ALPHA-OK]"), "expected cut line closed: {}", item1.text);
    assert!(!item1.text.contains("DO_NOT_GLUE_LINE2"), "glued unrelated line 2: {}", item1.text);
    assert!(!item1.text.contains("DO_NOT_GLUE_LINE3"), "glued unrelated line 3: {}", item1.text);
}
