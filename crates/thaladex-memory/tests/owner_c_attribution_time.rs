use std::collections::HashMap;
use tempfile::TempDir;
use thaladex_memory::cognitive::{
    format_resolved_date_note, format_resolved_date_note_opt, fts_date_enrichment,
    resolve_relative_dates, resolve_relative_dates_opt,
};
use thaladex_memory::compiler::{
    compile_candidates_with_options, compile_context, CandidateItem, CompileRequest,
    ItemProvenance, LengthPenaltyMode, PackFormat, PackOptions,
};
use thaladex_memory::config::{Config, RerankMode};
use thaladex_memory::memory::{MemoryStore, NewEpisode, NewFact};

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

fn mk_fact_cand(id: &str, text: &str, score: f64) -> CandidateItem {
    CandidateItem {
        id: id.to_string(),
        kind: "fact".to_string(),
        citation: id.to_string(),
        text: text.to_string(),
        raw_score: score,
        source_group: "memory",
        pinned: false,
        superseded: false,
    }
}

#[test]
fn completed_past_weekend_and_last_night_resolution_matches_calendar() {
    // Anchor: Monday, July 17, 2023 (matches q35/q36 calendar geometry).
    let mon = "2023-07-17T14:31:00Z";
    let r_last = resolve_relative_dates("Last weekend I joined a mentorship program.", mon);
    assert_eq!(r_last.len(), 1);
    assert_eq!(r_last[0].phrase, "last weekend");
    assert_eq!(r_last[0].iso_date, "2023-07-15");
    assert_eq!(r_last[0].readable, "weekend of July 15-16, 2023");

    let r_past = resolve_relative_dates("Past weekend we stayed home.", mon);
    assert_eq!(r_past[0].phrase, "past weekend");
    assert_eq!(r_past[0].iso_date, "2023-07-15");

    let r_two = resolve_relative_dates("We went camping with family two weekends ago.", mon);
    assert_eq!(r_two.len(), 1);
    assert_eq!(r_two[0].phrase, "two weekends ago");
    assert_eq!(r_two[0].iso_date, "2023-07-08");
    assert_eq!(r_two[0].readable, "weekend of July 8-9, 2023");

    let r_couple = resolve_relative_dates("We moved a couple of weekends ago.", mon);
    assert_eq!(r_couple[0].iso_date, "2023-07-08");
    assert_eq!(r_couple[0].readable, "weekend of July 8-9, 2023");

    // Saturday and Sunday anchors resolve "last weekend" to the PRIOR completed weekend.
    assert_eq!(
        resolve_relative_dates("Last weekend we hiked.", "2023-07-15T10:00:00Z")[0].iso_date,
        "2023-07-08"
    );
    assert_eq!(
        resolve_relative_dates("Last weekend we hiked.", "2023-07-16T10:00:00Z")[0].iso_date,
        "2023-07-08"
    );

    // "this past weekend" (Friday Oct 20, 2023 -> Oct 14-15, 2023)
    let r_tp = resolve_relative_dates("We took a roadtrip this past weekend.", "2023-10-20T18:55:00Z");
    assert_eq!(r_tp[0].phrase, "this past weekend");
    assert_eq!(r_tp[0].iso_date, "2023-10-14");
    assert_eq!(r_tp[0].readable, "weekend of October 14-15, 2023");

    // Cross-month, cross-year, and leap-year boundaries.
    let r_xm = resolve_relative_dates("Last weekend was busy.", "2023-10-02T09:00:00Z");
    assert_eq!(r_xm[0].iso_date, "2023-09-30");
    assert_eq!(r_xm[0].readable, "weekend of September 30 to October 1, 2023");

    let r_xy = resolve_relative_dates("Last weekend was New Year.", "2023-01-02T09:00:00Z");
    assert_eq!(r_xy[0].iso_date, "2022-12-31");
    assert_eq!(r_xy[0].readable, "weekend of December 31, 2022 to January 1, 2023");

    let r_leap = resolve_relative_dates("Last weekend we stayed in.", "2024-03-01T09:00:00Z");
    assert_eq!(r_leap[0].iso_date, "2024-02-24");
    assert_eq!(r_leap[0].readable, "weekend of February 24-25, 2024");

    // FTS enrichment includes both Saturday and Sunday ISO dates.
    let fts = fts_date_enrichment("Last weekend I joined a club.", mon);
    assert!(fts.contains("2023-07-15"), "missing sat iso: {fts}");
    assert!(fts.contains("2023-07-16"), "missing sun iso: {fts}");

    // Note format preserves clean ASCII punctuation and exact phrasing.
    let note = format_resolved_date_note("Last weekend I joined a club.", mon).unwrap();
    assert_eq!(
        note,
        "[dates @2023-07-17: last weekend=weekend of July 15-16, 2023 (2023-07-15)]"
    );
}

#[test]
fn negative_controls_no_synthetic_current_or_future_tags_no_duration_no_wall_clock() {
    let anchor = "2026-01-01T00:00:00Z";
    // High-frequency current/future phrases must NOT emit synthetic annotations.
    assert!(resolve_relative_dates("Let us ship this week, this month, and this year.", anchor).is_empty());
    assert!(resolve_relative_dates("See you this weekend or next weekend.", anchor).is_empty());
    assert!(resolve_relative_dates("Last night the build finished.", anchor).is_empty());
    // Duration phrasing must not resolve to a synthetic calendar date.
    assert!(resolve_relative_dates("You can finish the prototype in a weekend.", anchor).is_empty());
    // Vague quantifier "few" must not fabricate an exact calendar date.
    assert!(resolve_relative_dates("We visited a few weekends ago.", anchor).is_empty());
    // Dateless statement with no explicit valid_from must never stamp wall-clock dates.
    assert!(resolve_relative_dates_opt("Last weekend I adopted a cat.", None).is_empty());
    assert_eq!(format_resolved_date_note_opt("Last night I cooked pasta.", None), None);
}

#[test]
fn independent_conversation_compile_and_fts_anchor_weekend_and_preserve_controls() {
    let tmp = TempDir::new().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep_a = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "proj".into(),
            title: "Summit planning".into(),
            content: "Alice and Bob discussed the summit schedule.".into(),
            source: "chat".into(),
        })
        .unwrap();

    store
        .add_fact(&NewFact {
            episode_id: ep_a.id,
            statement: "Alice: Last weekend I finalized the keynote slides for the summit.".into(),
            confidence: 0.95,
            status: "active".into(),
            valid_from: Some("2025-04-07T10:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: Vec::new(),
            auto_supersede: false,
        })
        .unwrap();

    let ep_b = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "proj".into(),
            title: "Travel update".into(),
            content: "Bob reported travel timing.".into(),
            source: "chat".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_b.id,
            statement: "Bob: Two weekends ago I booked the hotel for the summit.".into(),
            confidence: 0.95,
            status: "active".into(),
            valid_from: Some("2025-04-07T11:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: Vec::new(),
            auto_supersede: false,
        })
        .unwrap();

    let f_deleted = store
        .add_fact(&NewFact {
            episode_id: ep_a.id,
            statement: "Alice: Last weekend I cancelled the secret keynote budget.".into(),
            confidence: 0.95,
            status: "active".into(),
            valid_from: Some("2025-04-07T10:05:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: Vec::new(),
            auto_supersede: false,
        })
        .unwrap();
    assert!(store.delete_fact(f_deleted.id).unwrap());

    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "When did Alice finalize the keynote slides and Bob book the hotel for the summit?".into(),
            layer: Some("agent_memory".into()),
            corpus: Some("proj".into()),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            rerank_mode: Some(RerankMode::RustHeuristic),
            length_penalty_mode: Some(LengthPenaltyMode::LegacyV032),
            pack_format: PackFormat::Markdown,
            token_budget: 1200,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        resp.compiled_text.contains("@2025-04-07")
            && resp.compiled_text.contains("last weekend=weekend of April 5-6, 2025 (2025-04-05)"),
        "missing resolved last weekend:\n{}",
        resp.compiled_text
    );
    assert!(
        resp.compiled_text.contains("@2025-04-07")
            && resp.compiled_text.contains("two weekends ago=weekend of March 29-30, 2025 (2025-03-29)"),
        "missing resolved two weekends ago:\n{}",
        resp.compiled_text
    );
    assert!(
        !resp.compiled_text.contains("secret keynote budget"),
        "deleted fact leaked:\n{}",
        resp.compiled_text
    );

    let resp_sun = compile_context(
        &cfg,
        &CompileRequest {
            query: "2025-04-06".into(),
            layer: Some("agent_memory".into()),
            corpus: Some("proj".into()),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            pack_format: PackFormat::Markdown,
            token_budget: 800,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        resp_sun.compiled_text.contains("keynote slides"),
        "FTS did not retrieve Alice fact by Sunday ISO date:\n{}",
        resp_sun.compiled_text
    );
}

#[test]
fn role_isolation_and_confirmed_supersession_positive_controls() {
    let mut prov = HashMap::new();
    prov.insert(
        "fact:1".to_string(),
        ItemProvenance {
            fact_id: Some(1),
            valid_from: Some("2023-05-27T14:23:00Z".into()),
            source_role: Some("user".into()),
            layer: Some("agent_memory".into()),
            corpus: Some("travel".into()),
            ..Default::default()
        },
    );
    prov.insert(
        "fact:2".to_string(),
        ItemProvenance {
            fact_id: Some(2),
            supersedes_fact_id: Some(1),
            valid_from: Some("2023-05-28T10:00:00Z".into()),
            source_role: Some("assistant".into()),
            layer: Some("agent_memory".into()),
            corpus: Some("travel".into()),
            ..Default::default()
        },
    );
    let r_role = compile_candidates_with_options(
        "What trip am I planning?",
        vec![
            mk_fact_cand("fact:1", "user: I am planning a concert trip to Denver.", 0.92),
            mk_fact_cand("fact:2", "assistant: You could visit Boulder instead.", 0.85),
        ],
        400,
        0.72,
        PackFormat::Markdown,
        &PackOptions { provenance: prov, ..Default::default() },
    );
    assert_eq!(r_role.selected[0].id, "fact:1");
    assert_eq!(
        r_role.resolved_policy["confirmed_supersession_triggers"][0]["action"].as_str(),
        Some("blocked_assistant_cannot_supersede_user")
    );

    let mut sprov = HashMap::new();
    sprov.insert(
        "fact:10".to_string(),
        ItemProvenance {
            fact_id: Some(10),
            valid_from: Some("2025-01-10T00:00:00Z".into()),
            valid_until: Some("2025-04-01T00:00:00Z".into()),
            source_role: Some("user".into()),
            source_event_order: Some(1),
            layer: Some("agent_memory".into()),
            corpus: Some("ops".into()),
            ..Default::default()
        },
    );
    sprov.insert(
        "fact:11".to_string(),
        ItemProvenance {
            fact_id: Some(11),
            supersedes_fact_id: Some(10),
            valid_from: Some("2025-04-01T00:00:00Z".into()),
            source_role: Some("user".into()),
            source_event_order: Some(2),
            layer: Some("agent_memory".into()),
            corpus: Some("ops".into()),
            ..Default::default()
        },
    );
    let cands = vec![
        mk_fact_cand("fact:10", "User runs backups on server A.", 0.95),
        mk_fact_cand("fact:11", "User moved backups to server B in April.", 0.80),
    ];
    let r_cur = compile_candidates_with_options(
        "Where do I currently run backups?",
        cands.clone(),
        400,
        0.72,
        PackFormat::Markdown,
        &PackOptions { provenance: sprov.clone(), ..Default::default() },
    );
    assert_eq!(r_cur.selected[0].id, "fact:11");
    let r_past = compile_candidates_with_options(
        "Where did I run backups in February 2025?",
        cands,
        400,
        0.72,
        PackFormat::Markdown,
        &PackOptions { provenance: sprov, ..Default::default() },
    );
    assert_eq!(r_past.selected[0].id, "fact:10");
}
