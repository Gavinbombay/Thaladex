use std::collections::HashMap;
use thaladex_memory::compiler::{
    CandidateItem, ItemProvenance, PackFormat, PackOptions, compile_candidates,
    compile_candidates_with_options,
};

fn mk_cand(id: &str, kind: &str, citation: &str, text: &str, score: f64, pinned: bool) -> CandidateItem {
    CandidateItem {
        id: id.into(),
        kind: kind.into(),
        citation: citation.into(),
        text: text.into(),
        raw_score: score,
        source_group: if kind == "core_block" { "core_block" } else { "fact" },
        pinned,
        superseded: false,
    }
}

#[test]
fn v06_preserves_incoming_order_for_unlinked_prose_and_drops_zero_overlap_noise() {
    let candidates = vec![
        mk_cand(
            "core:1",
            "core_block",
            "core:1",
            "Pinned workspace policy: keep citations exact.",
            1.0,
            true,
        ),
        mk_cand(
            "fact:1",
            "fact",
            "episode:1#fact:1",
            "[Session 1 | 2024-01-20] User: Rory started drafting the P9001 calendar schedule.",
            0.95,
            false,
        ),
        mk_cand(
            "fact:2",
            "fact",
            "episode:2#fact:2",
            "[Session 2 | 2024-02-05] Assistant: Maybe try a completely different dashboard theme tomorrow.",
            0.85,
            false,
        ),
        mk_cand(
            "fact:3",
            "fact",
            "episode:3#fact:3",
            "[Session 3 | 2024-03-01] User: Rory finalized the P9001 migration milestone in Austin.",
            0.75,
            false,
        ),
        mk_cand(
            "fact:4",
            "fact",
            "episode:4#fact:4",
            "Bananas are yellow tropical fruit grown in warm climates.",
            0.60,
            false,
        ),
    ];

    let resp = compile_candidates(
        "What happened with the P9001 calendar migration?",
        candidates,
        500,
        0.0,
        PackFormat::Markdown,
    );
    let ids: Vec<&str> = resp.selected.iter().map(|it| it.id.as_str()).collect();
    assert_eq!(ids[0], "core:1", "core_block must remain pinned first");
    assert!(
        !ids.contains(&"fact:4"),
        "zero-overlap noise must be dropped: {ids:?}"
    );
    // Without confirmed links, fact:3 must NOT be pulled ahead of fact:2 via shared entity "Rory"/"P9001".
    let pos_1 = ids.iter().position(|&id| id == "fact:1").expect("fact:1 selected");
    let pos_3 = ids.iter().position(|&id| id == "fact:3").expect("fact:3 selected");
    if let Some(pos_2) = ids.iter().position(|&id| id == "fact:2") {
        assert!(
            pos_1 < pos_2 && pos_2 < pos_3,
            "unlinked prose must retain incoming MMR order, got: {ids:?}"
        );
    } else {
        assert!(pos_1 < pos_3, "unlinked prose order drifted: {ids:?}");
    }
    assert!(
        !resp.compiled_text.contains("valid from "),
        "unlinked prose must never carry validity annotations: {}",
        resp.compiled_text
    );
}

#[test]
fn v06_confirmed_supersession_orders_explicit_chains_annotates_dates_and_blocks_assistant() {
    let base_cands = vec![
        mk_cand("fact:1", "fact", "episode:1#fact:1", "I drive a Ford sedan.", 0.80, false),
        mk_cand("fact:2", "fact", "episode:2#fact:2", "I switched to a Toyota hybrid.", 0.88, false),
        mk_cand("fact:3", "fact", "episode:3#fact:3", "I upgraded to a Honda wagon.", 0.95, false),
    ];
    let mut prov = HashMap::new();
    prov.insert(
        "fact:1".into(),
        ItemProvenance {
            fact_id: Some(1),
            supersedes_fact_id: None,
            valid_from: Some("2026-01-10T00:00:00Z".into()),
            valid_until: Some("2026-03-05T00:00:00Z".into()),
            source_role: Some("user".into()),
            layer: Some("agent_memory".into()),
            corpus: Some("task".into()),
            ..ItemProvenance::default()
        },
    );
    prov.insert(
        "fact:2".into(),
        ItemProvenance {
            fact_id: Some(2),
            supersedes_fact_id: Some(1),
            valid_from: Some("2026-03-05T00:00:00Z".into()),
            valid_until: Some("2026-05-01T00:00:00Z".into()),
            source_role: Some("user".into()),
            layer: Some("agent_memory".into()),
            corpus: Some("task".into()),
            ..ItemProvenance::default()
        },
    );
    prov.insert(
        "fact:3".into(),
        ItemProvenance {
            fact_id: Some(3),
            supersedes_fact_id: Some(2),
            valid_from: Some("2026-05-01T00:00:00Z".into()),
            valid_until: None,
            source_role: Some("user".into()),
            layer: Some("agent_memory".into()),
            corpus: Some("task".into()),
            ..ItemProvenance::default()
        },
    );
    let opts = PackOptions {
        provenance: prov.clone(),
        ..PackOptions::default()
    };

    // 1. Current query promotes latest confirmed successor (fact:3) and annotates chain dates.
    let r_cur = compile_candidates_with_options(
        "What car do I drive now?",
        base_cands.clone(),
        600,
        0.35,
        PackFormat::Markdown,
        &opts,
    );
    assert_eq!(r_cur.selected[0].id, "fact:3");
    assert!(r_cur.compiled_text.contains("(fact, valid from 2026-05-01)"));
    assert!(r_cur
        .compiled_text
        .contains("(fact, valid 2026-03-05 to 2026-05-01, superseded)"));

    // 2. Historical January query selects fact:1 first with explicit closed interval label.
    let r_jan = compile_candidates_with_options(
        "What car did I drive in January 2026?",
        base_cands.clone(),
        600,
        0.35,
        PackFormat::Markdown,
        &opts,
    );
    assert_eq!(r_jan.selected[0].id, "fact:1");
    assert!(r_jan
        .compiled_text
        .contains("(fact, valid 2026-01-10 to 2026-03-05, superseded)"));

    // 3. Reversal midpoint April query selects fact:2 first.
    let r_apr = compile_candidates_with_options(
        "What car did I drive in April 2026?",
        base_cands,
        600,
        0.35,
        PackFormat::Markdown,
        &opts,
    );
    assert_eq!(r_apr.selected[0].id, "fact:2");

    // 4. Cross-scope link blocked without validity annotation.
    let cands2 = vec![
        mk_cand("fact:10", "fact", "episode:10#fact:10", "I drive a Subaru Outback.", 0.95, false),
        mk_cand("fact:11", "fact", "episode:11#fact:11", "Maybe try buying a Mazda instead.", 0.85, false),
    ];
    let mut prov_cross = HashMap::new();
    prov_cross.insert(
        "fact:10".into(),
        ItemProvenance {
            fact_id: Some(10),
            valid_from: Some("2026-01-10T00:00:00Z".into()),
            source_role: Some("user".into()),
            layer: Some("agent_memory".into()),
            corpus: Some("task-a".into()),
            ..ItemProvenance::default()
        },
    );
    prov_cross.insert(
        "fact:11".into(),
        ItemProvenance {
            fact_id: Some(11),
            supersedes_fact_id: Some(10),
            valid_from: Some("2026-02-10T00:00:00Z".into()),
            source_role: Some("user".into()),
            layer: Some("agent_memory".into()),
            corpus: Some("task-b".into()),
            ..ItemProvenance::default()
        },
    );
    let r_cross = compile_candidates_with_options(
        "What car do I drive?",
        cands2.clone(),
        600,
        0.35,
        PackFormat::Markdown,
        &PackOptions {
            provenance: prov_cross,
            ..PackOptions::default()
        },
    );
    assert_eq!(r_cross.selected[0].id, "fact:10");
    assert_eq!(
        r_cross.resolved_policy["confirmed_supersession_triggers"][0]["action"].as_str(),
        Some("blocked_cross_scope")
    );
    assert!(!r_cross.compiled_text.contains("valid from "));

    // 5. Assistant episode cannot supersede user fact even if explicitly linked.
    let mut prov_asst = HashMap::new();
    prov_asst.insert(
        "fact:10".into(),
        ItemProvenance {
            fact_id: Some(10),
            valid_from: Some("2026-01-10T00:00:00Z".into()),
            source_role: Some("user".into()),
            layer: Some("agent_memory".into()),
            corpus: Some("task".into()),
            ..ItemProvenance::default()
        },
    );
    prov_asst.insert(
        "fact:11".into(),
        ItemProvenance {
            fact_id: Some(11),
            supersedes_fact_id: Some(10),
            valid_from: Some("2026-02-10T00:00:00Z".into()),
            source_role: Some("assistant".into()),
            layer: Some("agent_memory".into()),
            corpus: Some("task".into()),
            ..ItemProvenance::default()
        },
    );
    let r_asst = compile_candidates_with_options(
        "What car do I drive?",
        cands2.clone(),
        600,
        0.35,
        PackFormat::Markdown,
        &PackOptions {
            provenance: prov_asst,
            ..PackOptions::default()
        },
    );
    assert_eq!(r_asst.selected[0].id, "fact:10");
    assert_eq!(
        r_asst.resolved_policy["confirmed_supersession_triggers"][0]["action"].as_str(),
        Some("blocked_assistant_cannot_supersede_user")
    );
    assert!(!r_asst.compiled_text.contains("valid from "));

    // 6. Unlinked control produces zero triggers and zero validity annotations.
    let r_unl = compile_candidates_with_options(
        "What car do I drive?",
        cands2,
        600,
        0.35,
        PackFormat::Markdown,
        &PackOptions::default(),
    );
    assert_eq!(
        r_unl.resolved_policy["confirmed_supersession_triggers"]
            .as_array()
            .unwrap()
            .len(),
        0
    );
    assert!(!r_unl.compiled_text.contains("valid from "));
}
