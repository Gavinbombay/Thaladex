//! OPP-06: historical date resolution and bi-temporal event anchoring.

use std::fs;
use std::path::Path;
use tempfile::tempdir;
use thaladex_memory::{
    cognitive::{
        format_resolved_date_note, format_resolved_date_note_for_fact, format_resolved_date_note_opt,
        format_resolved_dates, resolve_relative_dates, resolve_relative_dates_for_fact,
        resolve_relative_dates_opt, ResolvedRelativeDate,
    },
    compiler::{compile_context, CompileRequest, PackFormat},
    config::Config,
    index,
    memory::{MemoryStore, NewEpisode, NewFact},
};

fn test_config(root: &Path) -> Config {
    let vault = root.join("vault");
    let state = root.join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        compile_cache_entries: Some(32),
        ..Default::default()
    }
}

#[test]
fn undated_transcript_does_not_bleed_ingestion_resolved_dates() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "opp06_undated".into(),
            title: "Undated thread".into(),
            content: "Multi-turn transcript without explicit calendar headers.".into(),
            source: "import:undated".into(),
        })
        .unwrap();
    let fact = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement:
                "[Chunk 1/1] User: I said I would finish the prototype yesterday and ship next Friday."
                    .into(),
            ..Default::default()
        })
        .unwrap();

    let note = format_resolved_date_note_for_fact(
        &fact.statement,
        &fact.valid_from,
        &fact.ingested_at,
        None,
        None,
    );
    assert!(note.is_none(), "undated ingest must not synthesize resolved dates: {note:?}");

    let res = compile_context(
        &cfg,
        &CompileRequest {
            query: "prototype yesterday next Friday shipment".into(),
            layer: Some("project".into()),
            corpus: Some("opp06_undated".into()),
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !res.compiled_text.contains("[resolved dates"),
        "compile must not stamp ingestion anchors:\n{}",
        res.compiled_text
    );
}

#[test]
fn episode_event_time_beats_ingestion_for_relative_resolution() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "opp06_event".into(),
            title: "May 2024 session".into(),
            content: "Historical dialogue.".into(),
            source: "import:event".into(),
        })
        .unwrap();
    store
        .set_episode_event_meta(
            ep.id,
            Some("2024-05-10T10:00:00Z"),
            None,
            Some("event"),
        )
        .unwrap();

    let fact = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Caroline: The support group met yesterday and felt welcoming.".into(),
            ..Default::default()
        })
        .unwrap();

    let resolved = resolve_relative_dates_for_fact(
        &fact.statement,
        &fact.valid_from,
        &fact.ingested_at,
        Some("2024-05-10T10:00:00Z"),
        Some("event"),
    );
    assert!(
        resolved
            .iter()
            .any(|r| r.phrase == "yesterday" && r.iso_date == "2024-05-09"),
        "expected resolution against 2024-05-10, got {resolved:?}"
    );
    assert!(
        !resolved.iter().any(|r| r.iso_date.starts_with("2026")),
        "must not anchor on wall-clock ingest year: {resolved:?}"
    );
}

#[test]
fn chunked_multi_inline_dates_anchor_each_turn_separately() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "opp06_chunk".into(),
            title: "Chunked turns".into(),
            content: "Stitched chunk.".into(),
            source: "chunk".into(),
        })
        .unwrap();

    let statement = "[Chunk 1/2] 2023-01-15 User: recap yesterday.\n2023-02-20 User: schedule next Friday.";
    let fact = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: statement.into(),
            ..Default::default()
        })
        .unwrap();

    let resolved = resolve_relative_dates_for_fact(
        &fact.statement,
        &fact.valid_from,
        &fact.ingested_at,
        None,
        None,
    );
    assert!(
        resolved
            .iter()
            .any(|r| r.phrase == "yesterday" && r.iso_date == "2023-01-14"),
        "{resolved:?}"
    );
    assert!(
        resolved
            .iter()
            .any(|r| r.phrase == "next friday" && r.iso_date == "2023-02-24"),
        "{resolved:?}"
    );
}

#[test]
fn proposed_and_confirmed_valid_from_stay_independent_in_search_hits() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "opp06_bi".into(),
            title: "Supersession pair".into(),
            content: "Status timeline.".into(),
            source: "bi".into(),
        })
        .unwrap();

    let proposed = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Relay status PROPOSED rollout window opens tomorrow.".into(),
            valid_from: Some("2024-06-01T09:00:00Z".into()),
            ..Default::default()
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Relay status CONFIRMED production cutover happened yesterday.".into(),
            valid_from: Some("2024-07-01T09:00:00Z".into()),
            supersedes_fact_id: Some(proposed.id),
            ..Default::default()
        })
        .unwrap();

    assert!(proposed.valid_from.starts_with("2024-06-01T09:00:00"));
    let confirmed = store
        .list_facts(Some("project"), Some("opp06_bi"), None, None, 8)
        .unwrap()
        .into_iter()
        .find(|f| f.statement.contains("CONFIRMED"))
        .expect("confirmed fact row");
    assert!(confirmed.valid_from.starts_with("2024-07-01T09:00:00"));

    let proposed_resolved = resolve_relative_dates_for_fact(
        &proposed.statement,
        &proposed.valid_from,
        &proposed.ingested_at,
        None,
        None,
    );
    let confirmed_resolved = resolve_relative_dates_for_fact(
        &confirmed.statement,
        &confirmed.valid_from,
        &confirmed.ingested_at,
        None,
        None,
    );
    assert!(
        proposed_resolved
            .iter()
            .any(|r| r.phrase == "tomorrow" && r.iso_date == "2024-06-02"),
        "{proposed_resolved:?}"
    );
    assert!(
        confirmed_resolved
            .iter()
            .any(|r| r.phrase == "yesterday" && r.iso_date == "2024-06-30"),
        "{confirmed_resolved:?}"
    );
}

#[test]
fn non_temporal_compile_pack_unchanged_without_relative_phrases() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "opp06_static".into(),
            title: "Static spec".into(),
            content: "No temporal language.".into(),
            source: "static".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Thermal sensor ZETA-42 nominal offset 3 millivolts at bench checkout.".into(),
            ..Default::default()
        })
        .unwrap();

    let req = CompileRequest {
        query: "ZETA-42 thermal sensor offset".into(),
        layer: Some("project".into()),
        corpus: Some("opp06_static".into()),
        pack_format: PackFormat::Markdown,
        expand_neighbors: false,
        ..Default::default()
    };
    let first = compile_context(&cfg, &req).unwrap();
    let second = compile_context(&cfg, &req).unwrap();
    assert_eq!(first.compiled_text, second.compiled_text);
    assert!(!first.compiled_text.contains("[resolved dates"));
}

#[test]
fn relative_earlier_phrases_share_ago_date_math() {
    let anchor = "2025-07-20T12:00:00Z";
    let cases: &[(&str, &str, &str)] = &[
        ("2 days earlier", "2 days earlier", "2025-07-18"),
        ("two days earlier", "two days earlier", "2025-07-18"),
        ("a week earlier", "a week earlier", "2025-07-13"),
        ("three weeks earlier", "three weeks earlier", "2025-06-29"),
        ("two months earlier", "two months earlier", "2025-05"),
        ("one year earlier", "one year earlier", "2024"),
        ("a couple of days earlier", "a couple of days earlier", "2025-07-18"),
        ("couple of weeks earlier", "couple of weeks earlier", "2025-07-06"),
        ("two days ago", "two days ago", "2025-07-18"),
        ("ten days ago", "ten days ago", "2025-07-10"),
    ];
    for (stmt, phrase, iso) in cases {
        let resolved = resolve_relative_dates(stmt, anchor);
        assert_eq!(
            resolved.len(),
            1,
            "statement {stmt:?} -> {resolved:?}"
        );
        assert_eq!(resolved[0].phrase, *phrase, "statement {stmt:?}");
        assert_eq!(resolved[0].iso_date, *iso, "statement {stmt:?}");
    }
}

#[test]
fn relative_earlier_inline_anchor_switches_with_explicit_date() {
    let stmt = "On 2025-07-20 the gauge calibrated. Two days earlier the lens was cleaned.";
    let resolved = resolve_relative_dates_opt(stmt, None);
    assert!(
        resolved
            .iter()
            .any(|r| r.phrase == "two days earlier" && r.iso_date == "2025-07-18"),
        "{resolved:?}"
    );
}

#[test]
fn undated_episode_never_fabricates_relative_earlier_dates() {
    let ingested = "2026-04-10T08:00:00Z";
    let resolved = resolve_relative_dates_for_fact(
        "Technician: Two days earlier we replaced the seal.",
        ingested,
        ingested,
        Some("2025-07-20T10:00:00Z"),
        Some("ingest"),
    );
    assert!(
        resolved.is_empty(),
        "ingest-only basis must not anchor world event_time: {resolved:?}"
    );
    let no_basis = resolve_relative_dates_for_fact(
        "Two days earlier the firmware rolled back.",
        ingested,
        ingested,
        Some("2025-07-20T10:00:00Z"),
        None,
    );
    assert!(
        no_basis.is_empty(),
        "missing source_time_basis must not fabricate dates: {no_basis:?}"
    );
}

#[test]
fn relative_earlier_month_and_leap_boundaries() {
    let march_end = resolve_relative_dates(
        "Calibration drift noted one month earlier.",
        "2024-03-31T09:00:00Z",
    );
    assert!(
        march_end
            .iter()
            .any(|r| r.phrase == "one month earlier" && r.iso_date == "2024-02"),
        "{march_end:?}"
    );

    let leap_day = resolve_relative_dates(
        "Two days earlier the relay tested clean.",
        "2024-03-02T09:00:00Z",
    );
    assert!(
        leap_day
            .iter()
            .any(|r| r.phrase == "two days earlier" && r.iso_date == "2024-02-29"),
        "{leap_day:?}"
    );

    let year_edge = resolve_relative_dates(
        "On 2025-01-05 stocktake closed. Two days earlier bins were reconciled.",
        "2025-12-01T00:00:00Z",
    );
    assert!(
        year_edge
            .iter()
            .any(|r| r.phrase == "two days earlier" && r.iso_date == "2025-01-03"),
        "{year_edge:?}"
    );
}

#[test]
fn resolved_date_note_includes_valid_from_anchor_provenance() {
    let note = format_resolved_date_note(
        "The prototype shipped yesterday.",
        "2025-07-20T12:00:00Z",
    )
    .expect("explicit valid_from must resolve yesterday");
    assert_eq!(
        note,
        "[resolved dates (anchor 2025-07-20): yesterday = July 19, 2025 (2025-07-19)]"
    );
}

#[test]
fn resolved_date_note_includes_event_time_anchor_provenance() {
    let ingested = "2026-04-10T08:00:00Z";
    let note = format_resolved_date_note_for_fact(
        "The support group met yesterday.",
        ingested,
        ingested,
        Some("2024-03-02T10:00:00Z"),
        Some("event"),
    )
    .expect("world-event basis must resolve yesterday");
    assert_eq!(
        note,
        "[resolved dates (anchor 2024-03-02): yesterday = March 1, 2024 (2024-03-01)]"
    );
}

#[test]
fn resolved_date_note_includes_inline_anchor_provenance() {
    let note = format_resolved_date_note_opt(
        "On 2024-03-02 the relay tested clean yesterday.",
        None,
    )
    .expect("inline date must anchor yesterday");
    assert_eq!(
        note,
        "[resolved dates (anchor 2024-03-02): yesterday = March 1, 2024 (2024-03-01)]"
    );
}

#[test]
fn resolved_date_note_lists_switched_inline_anchors() {
    let stmt = "On 2025-07-20 the gauge calibrated yesterday. On 2024-03-02 the lens was cleaned yesterday.";
    let resolved = resolve_relative_dates_opt(stmt, None);
    assert!(
        resolved.iter().any(|r| {
            r.phrase == "yesterday"
                && r.iso_date == "2025-07-19"
                && r.anchor_date.as_deref() == Some("2025-07-20")
        }),
        "{resolved:?}"
    );
    assert!(
        resolved.iter().any(|r| {
            r.phrase == "yesterday"
                && r.iso_date == "2024-03-01"
                && r.anchor_date.as_deref() == Some("2024-03-02")
        }),
        "{resolved:?}"
    );
    let note = format_resolved_dates(&resolved).expect("inline switch must format");
    assert_eq!(
        note,
        "[resolved dates (anchors 2024-03-02, 2025-07-20): yesterday = July 19, 2025 (2025-07-19) (anchor 2025-07-20); yesterday = March 1, 2024 (2024-03-01) (anchor 2024-03-02)]"
    );
}

#[test]
fn undated_ingest_basis_resolved_date_note_stays_empty() {
    let ingested = "2026-04-10T08:00:00Z";
    let note = format_resolved_date_note_for_fact(
        "Technician: Two days earlier we replaced the seal.",
        ingested,
        ingested,
        Some("2025-07-20T10:00:00Z"),
        Some("ingest"),
    );
    assert!(
        note.is_none(),
        "ingest-only basis must not fabricate resolved dates: {note:?}"
    );
    assert_eq!(
        format_resolved_date_note_opt("Two days earlier the firmware rolled back.", None),
        None
    );
}

#[test]
fn format_resolved_dates_without_anchor_keeps_legacy_shape() {
    let resolved = [ResolvedRelativeDate {
        phrase: "yesterday".into(),
        iso_date: "2025-07-19".into(),
        readable: "July 19, 2025".into(),
        anchor_date: None,
    }];
    assert_eq!(
        format_resolved_dates(&resolved).as_deref(),
        Some("[resolved dates: yesterday = July 19, 2025 (2025-07-19)]")
    );
}
