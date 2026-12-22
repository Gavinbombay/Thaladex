use serde_json::json;
use thaladex_memory::compiler::{self, CompileRequest};
use thaladex_memory::config::Config;
use thaladex_memory::memory::{MemoryStore, NewEpisode, NewFact};
use thaladex_memory::rerank::prune_episode_stubs_with_facts;

fn test_config(tmp: &tempfile::TempDir) -> Config {
    let cfg = Config {
        state_root: tmp.path().join("state"),
        vault_root: tmp.path().join("vault"),
        compile_cache_entries: Some(64),
        ..Default::default()
    };
    std::fs::create_dir_all(&cfg.state_root).unwrap();
    std::fs::create_dir_all(&cfg.vault_root).unwrap();
    cfg
}

fn run_prune(parent: &str, children: &[&str], child_status: &str) -> Option<String> {
    let mut hits = vec![json!({
        "record_type": "episode",
        "id": 42,
        "score": 0.010,
        "excerpt": parent,
    })];
    for (i, ch) in children.iter().enumerate() {
        hits.push(json!({
            "record_type": "fact",
            "id": 1000 + i as i64,
            "episode_id": 42,
            "status": child_status,
            "score": 0.015,
            "excerpt": ch,
        }));
    }
    prune_episode_stubs_with_facts(&mut hits, None);
    hits.into_iter()
        .find(|h| h["record_type"] == "episode")
        .and_then(|h| h["excerpt"].as_str().map(str::to_string))
}

#[test]
fn opaque_id_wrapper_stubs_are_pruned_including_ranges_fractions_and_multiline() {
    let drop_cases = [
        ("CTL1_bc8e6787_wrapper", "Context partition 1 for task bc8e6787-d384-68dc-a6e6-5946b8c1e578.", &["Ethan: Hey did you finish the task?"][..]),
        ("CTL2_a981f827_wrapper", "Context partition 1 for task a981f827-1111-2222-3333-444455556666.", &["Context loaded."][..]),
        ("CTL3_range_wrapper_1_3", "Context partition 1-3 for task bc8e6787-d384-68dc-a6e6-5946b8c1e578.", &["Ethan: Hi."][..]),
        ("CTL4_wrapper_plus_child", "Context partition 1 for task bc8e6787-d384-68dc-a6e6-5946b8c1e578.\nEthan: Hello familia!", &["Ethan: Hello familia!"][..]),
        ("CTL12_hex_wrapper", "Batch 1 for job deadbeef1234.", &["Job completed."][..]),
        ("CTL13_slash_wrapper", "Context partition 1/4 for task bc8e6787-d384-68dc-a6e6-5946b8c1e578.", &["Hi."][..]),
        ("CTL_export_uuid", "Export batch 2 for record 7a3f19b2-c4d5-4e6f-8a9b-0c1d2e3f4a5b.", &["Alice confirmed the travel itinerary for Rome."][..]),
    ];
    for (name, parent, children) in drop_cases {
        let actual = run_prune(parent, children, "active");
        assert!(actual.is_none(), "{name} should be pruned, got {actual:?}");
    }
}

#[test]
fn all_079e58b_numeric_header_exception_and_conservative_cases_are_preserved() {
    let keep_cases = [
        ("CTL5_non_encl_retries", "Server limit is 3 retries.\nAlice signed off.", &["Alice signed off on the deployment."][..], "Server limit is 3 retries."),
        ("CTL6_non_encl_room", "Bring 3 copies to Room 204.\nMeeting confirmed.", &["Meeting confirmed for next week."][..], "Bring 3 copies to Room 204."),
        ("CTL7_non_encl_teamsize", "Max team size: 12.\nRoster locked.", &["Roster locked before kickoff."][..], "Max team size: 12."),
        ("CTL8_genuine_currency", "Minimum invoice 18.75 euros.\nAlice approved.", &["Alice approved the invoice."][..], "Minimum invoice 18.75 euros."),
        ("CTL9_genuine_exc", "Except weekend shifts.\nAlice approved.", &["Alice approved the schedule."][..], "Except weekend shifts."),
        ("CTL10_genuine_date", "Cutoff 2025-02-01 for refunds.\nAlice approved.", &["Alice approved."][..], "Cutoff 2025-02-01 for refunds."),
        ("CTL11_encl_bare_int", "Alice approved the plan.\nPhase 2 begins next quarter.", &["Alice approved the plan."][..], "Phase 2 begins next quarter."),
        // Intentionally conservative: real ISO date, non-hex token, duration unit, or policy word with UUID.
        ("CTL14_iso_wrapper_conservative", "Context partition 1 (2025-02-01) for task bc8e6787-d384-68dc-a6e6-5946b8c1e578.", &["Hi."][..], "2025-02-01"),
        ("CTL15_non_hex_id_conservative", "Context partition 1 for task 100s200.", &["Hi."][..], "100s200"),
        ("CTL16_duration_conservative", "Context partition 1 for task 45s.", &["Hi."][..], "45s"),
        ("CTL17_ver_numeric_only", "Deployment uses API v2.\nBob approved.", &["Bob approved the rollout."][..], "API v2"),
        ("CTL18_genuine_time", "Door locks at 19:30.\nBob arrived.", &["Bob arrived early."][..], "19:30"),
        ("CTL19_genuine_pct", "Discount capped at 15%.\nBob ordered.", &["Bob ordered supplies."][..], "15%"),
        ("CTL20_bare_int_no_unit", "Use pin 4829.\nBob unlocked.", &["Bob unlocked the office."][..], "4829"),
        ("CTL21_policy_with_hex", "Deploy release 2.4 for service deadbeef1234.", &["Service healthy."][..], "Deploy release 2.4"),
        ("CTL22_refund_with_uuid", "Refund limit $500 for order bc8e6787-d384-68dc-a6e6-5946b8c1e578.", &["Order placed."][..], "$500"),
        ("CTL23_exception_with_uuid", "Do not delete batch 1 for task bc8e6787-d384-68dc-a6e6-5946b8c1e578.", &["Hi."][..], "Do not delete"),
    ];
    for (name, parent, children, needle) in keep_cases {
        let actual = run_prune(parent, children, "active");
        assert!(
            actual.as_deref().is_some_and(|s| s.contains(needle)),
            "{name} expected containing {needle:?}, got {actual:?}"
        );
    }

    // Safety invariant: superseded child blocks parent revival even with exceptions and numbers.
    assert!(run_prune("Except rentals.\nMinimum invoice 18.75 euros.", &["Old refund policy."], "superseded").is_none());
}

#[test]
fn full_compile_drops_wrapper_stub_and_keeps_independent_dated_repeats() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let wrap = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "wrap".into(),
            title: "CL-bench bc8e6787-d38 part 1".into(),
            content: "Context partition 1 for task bc8e6787-d384-68dc-a6e6-5946b8c1e578.".into(),
            source: "ingest".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: wrap.id,
            statement: "Ethan: Hello familia, I now have a quality phone!".into(),
            confidence: 0.95,
            status: "active".into(),
            valid_from: Some("2025-01-14T19:19:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    let resp_wrap = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Ethan phone task".into(),
            layer: Some("project".into()),
            corpus: Some("wrap".into()),
            include_core_blocks: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!resp_wrap.compiled_text.contains("Context partition 1"), "wrapper leaked: {}", resp_wrap.compiled_text);
    assert!(resp_wrap.compiled_text.contains("quality phone"), "child fact missing: {}", resp_wrap.compiled_text);

    for (title, body, dt) in [
        ("Session 3", "[Session 3 | 2025-02-01]\nUser: Backup checksum verified.", "2025-02-01T00:00:00Z"),
        ("Session 4", "[Session 4 | 2025-02-08]\nUser: Backup checksum verified.", "2025-02-08T00:00:00Z"),
    ] {
        let ep = store
            .add_episode(&NewEpisode {
                layer: "episodic".into(),
                corpus: "rep".into(),
                title: title.into(),
                content: body.into(),
                source: "log".into(),
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "User: Backup checksum verified.".into(),
                confidence: 0.95,
                status: "active".into(),
                valid_from: Some(dt.into()),
                valid_until: None,
                supersedes_fact_id: None,
                subject: None,
                predicate: None,
                object: None,
                aliases: vec![],
                auto_supersede: false,
            })
            .unwrap();
    }
    let resp_rep = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Backup checksum verified".into(),
            layer: Some("episodic".into()),
            corpus: Some("rep".into()),
            include_core_blocks: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(resp_rep.compiled_text.contains("[Session 3 | 2025-02-01]"));
    assert!(resp_rep.compiled_text.contains("[Session 4 | 2025-02-08]"));
}
