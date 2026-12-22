use chrono::{Duration, Utc};
use thaladex_memory::compiler::{
    self, CompileRequest, ReinforcementPolicy, TemporalMode,
};
use thaladex_memory::config::Config;
use thaladex_memory::memory::{
    self, BatchEpisodeInput, BatchIngestRequest, MemoryStore, NewEpisode, NewFact,
};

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

#[test]
fn d1_keyed_batch_dedup_conflict_and_tombstone() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let req = BatchIngestRequest {
        episodes: vec![BatchEpisodeInput {
            layer: "semantic".into(),
            corpus: "d1".into(),
            title: "Release event 1".into(),
            content: "Deployed release alpha-1 to cluster east.".into(),
            source: "ci".into(),
            producer_id: Some("ci-bot".into()),
            event_id: Some("evt-100".into()),
            revision: Some(1),
            chunk_pos: Some(0),
            event_order: Some(10),
            event_time: Some("2025-06-01T10:00:00Z".into()),
            source_ref: Some("src-alpha".into()),
            ..Default::default()
        }],
        facts: vec![],
    };

    // First write creates 1 episode.
    let r1 = store.ingest_batch(&req, None, "").unwrap();
    assert_eq!(r1["episodes_created"], 1);
    assert_eq!(r1["episodes_deduplicated"], 0);
    let ep_id_1 = r1["episodes"][0]["id"].as_i64().unwrap();

    // Identical retry deduplicates and returns the exact original episode ID.
    let r2 = store.ingest_batch(&req, None, "").unwrap();
    assert_eq!(r2["episodes_created"], 0);
    assert_eq!(r2["episodes_deduplicated"], 1);
    assert_eq!(r2["episodes"][0]["id"].as_i64().unwrap(), ep_id_1);

    // Differing payload with same identity key is rejected as conflict.
    let mut conflict_req = req.clone();
    conflict_req.episodes[0].content = "Tampered content for evt-100.".into();
    let err = store.ingest_batch(&conflict_req, None, "").unwrap_err();
    assert!(
        err.to_string().contains("event_identity_conflict"),
        "expected event_identity_conflict, got: {err}"
    );

    // Withdraw and tombstone the event; resurrection must fail closed.
    let w = store
        .withdraw_source(None, Some("ci-bot"), Some("evt-100"), Some("retracted"))
        .unwrap();
    assert_eq!(w["tombstoned_events"], 1);
    let res_err = store.ingest_batch(&req, None, "").unwrap_err();
    assert!(
        res_err.to_string().contains("event_tombstoned"),
        "expected event_tombstoned, got: {res_err}"
    );
}

#[test]
fn d2_r1_strict_valid_time_fails_closed_on_undated_and_orders_dated() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Undated episode matching predicate.
    let undated = BatchIngestRequest {
        episodes: vec![BatchEpisodeInput {
            layer: "episodic".into(),
            corpus: "d2".into(),
            title: "Undated deploy".into(),
            content: "Deployed release undated-zero.".into(),
            source: "ci".into(),
            event_order: Some(1),
            event_time: None,
            ..Default::default()
        }],
        facts: vec![],
    };
    store.ingest_batch(&undated, None, "").unwrap();

    // Under strict_valid_time, R1 must fail closed and NEVER return the undated episode.
    let mut req = CompileRequest {
        query: "deployed release".into(),
        layer: Some("episodic".into()),
        corpus: Some("d2".into()),
        include_core_blocks: false,
        include_vault: false,
        temporal_mode: TemporalMode::StrictValidTime,
        occurrence_predicate: Some("deployed release".into()),
        nth_occurrence: Some(1),
        ..Default::default()
    };
    let resp_undated = compiler::compile_context(&cfg, &req).unwrap();
    assert!(
        resp_undated.selected.is_empty(),
        "strict_valid_time must never return undated episodes, got: {:?}",
        resp_undated.selected
    );

    // Now add two dated episodes out of insertion order relative to event_order.
    let dated = BatchIngestRequest {
        episodes: vec![
            BatchEpisodeInput {
                layer: "episodic".into(),
                corpus: "d2".into(),
                title: "Second deploy".into(),
                content: "Deployed release beta-2.".into(),
                source: "ci".into(),
                event_order: Some(20),
                event_time: Some("2025-05-02T00:00:00Z".into()),
                ..Default::default()
            },
            BatchEpisodeInput {
                layer: "episodic".into(),
                corpus: "d2".into(),
                title: "First deploy".into(),
                content: "Deployed release alpha-1.".into(),
                source: "ci".into(),
                event_order: Some(10),
                event_time: Some("2025-05-01T00:00:00Z".into()),
                ..Default::default()
            },
        ],
        facts: vec![],
    };
    store.ingest_batch(&dated, None, "").unwrap();

    req.as_of = Some("2025-05-10T00:00:00Z".into());
    req.nth_occurrence = Some(1);
    let resp1 = compiler::compile_context(&cfg, &req).unwrap();
    assert!(
        resp1.compiled_text.contains("alpha-1"),
        "expected 1st ordered occurrence alpha-1, got: {}",
        resp1.compiled_text
    );

    // Reject known_at explicitly.
    let mut bad_req = req.clone();
    bad_req.temporal_mode = TemporalMode::KnownAt;
    let err = compiler::compile_context(&cfg, &bad_req).unwrap_err();
    assert!(err.to_string().contains("unsupported_temporal_mode"));
}

#[test]
fn d3_neighbor_and_current_compile_block_draft_future_expired_facts() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "d3".into(),
            title: "Policy notes".into(),
            content: "Quartz gateway policy.".into(),
            source: "doc".into(),
        })
        .unwrap();

    // Draft neighbor before valid fact
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Quartz gateway draft secret token 999.".into(),
            confidence: 1.0,
            status: "draft".into(),
            valid_from: Some("2024-01-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: Some("Quartz".into()),
            predicate: Some("policy".into()),
            object: Some("draft".into()),
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    // Active valid fact
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Quartz gateway current timeout is 45 seconds.".into(),
            confidence: 0.9,
            status: "active".into(),
            valid_from: Some("2024-01-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: Some("Quartz".into()),
            predicate: Some("timeout".into()),
            object: Some("45s".into()),
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    // Future active neighbor (2099)
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Quartz gateway future timeout 2099 is 999 seconds.".into(),
            confidence: 1.0,
            status: "active".into(),
            valid_from: Some("2099-01-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: Some("Quartz".into()),
            predicate: Some("timeout".into()),
            object: Some("999s".into()),
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    // Expired active fact (2022)
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Quartz gateway expired 2022 timeout was 5 seconds.".into(),
            confidence: 1.0,
            status: "active".into(),
            valid_from: Some("2021-01-01T00:00:00Z".into()),
            valid_until: Some("2022-01-01T00:00:00Z".into()),
            supersedes_fact_id: None,
            subject: Some("Quartz".into()),
            predicate: Some("timeout".into()),
            object: Some("5s".into()),
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    let req = CompileRequest {
        query: "Quartz gateway timeout".into(),
        layer: Some("semantic".into()),
        corpus: Some("d3".into()),
        include_core_blocks: false,
        include_vault: false,
        expand_neighbors: true,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    assert!(resp.compiled_text.contains("45 seconds"));
    assert!(!resp.compiled_text.contains("draft secret"));
    assert!(!resp.compiled_text.contains("2099"));
    assert!(!resp.compiled_text.contains("2022"));
}

#[test]
fn d4_pre_k_eligibility_pushdown_prevents_starvation_at_default_k60() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "d4".into(),
            title: "Distractor flood".into(),
            content: "Distractor container.".into(),
            source: "bench".into(),
        })
        .unwrap();

    // Insert 90 stronger draft/future/expired distractors
    let mut facts = Vec::new();
    for i in 0..30 {
        facts.push(NewFact {
            episode_id: ep.id,
            statement: format!("Cobalt beacon Cobalt beacon Cobalt beacon draft #{i}."),
            confidence: 1.0,
            status: "draft".into(),
            valid_from: Some("2024-01-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        });
    }
    for i in 0..30 {
        facts.push(NewFact {
            episode_id: ep.id,
            statement: format!("Cobalt beacon Cobalt beacon Cobalt beacon future #{i}."),
            confidence: 1.0,
            status: "active".into(),
            valid_from: Some("2099-01-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        });
    }
    for i in 0..30 {
        facts.push(NewFact {
            episode_id: ep.id,
            statement: format!("Cobalt beacon Cobalt beacon Cobalt beacon expired #{i}."),
            confidence: 1.0,
            status: "active".into(),
            valid_from: Some("2020-01-01T00:00:00Z".into()),
            valid_until: Some("2022-01-01T00:00:00Z".into()),
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        });
    }
    // 1 valid weaker fact
    facts.push(NewFact {
        episode_id: ep.id,
        statement: "The Cobalt beacon sits on ridge seven.".into(),
        confidence: 0.7,
        status: "active".into(),
        valid_from: Some("2024-01-01T00:00:00Z".into()),
        valid_until: None,
        supersedes_fact_id: None,
        subject: None,
        predicate: None,
        object: None,
        aliases: vec![],
        auto_supersede: false,
    });
    store
        .ingest_batch(
            &BatchIngestRequest {
                episodes: vec![],
                facts,
            },
            None,
            "",
        )
        .unwrap();

    let req = CompileRequest {
        query: "Cobalt beacon".into(),
        layer: Some("semantic".into()),
        corpus: Some("d4".into()),
        include_core_blocks: false,
        include_vault: false,
        max_candidates: 60,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    assert!(
        resp.compiled_text.contains("ridge seven"),
        "valid weaker fact was starved at K=60! compiled: {}",
        resp.compiled_text
    );
    assert!(!resp.compiled_text.contains("draft #"));
    assert!(!resp.compiled_text.contains("future #"));
    assert!(!resp.compiled_text.contains("expired #"));
}

#[test]
fn d5_parent_exception_preserved_and_superseded_parent_blocked() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Case A: Active fact omits short exception clause in parent episode.
    let ep1 = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "d5".into(),
            title: "Refund policy".into(),
            content: "Refunds are allowed within 30 days. Except rentals.".into(),
            source: "policy".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep1.id,
            statement: "Refunds are allowed within 30 days.".into(),
            confidence: 0.95,
            status: "active".into(),
            valid_from: Some("2024-01-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    let req = CompileRequest {
        query: "Refunds allowed within 30 days".into(),
        layer: Some("semantic".into()),
        corpus: Some("d5".into()),
        include_core_blocks: false,
        include_vault: false,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    assert!(resp.compiled_text.contains("30 days"));
    assert!(
        resp.compiled_text.contains("Except rentals"),
        "parent exception clause was lost! compiled: {}",
        resp.compiled_text
    );

    // Case B: Superseded child fact must NEVER be revived via its raw parent episode.
    let ep2 = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "d5b".into(),
            title: "Old shipping rule".into(),
            content: "Free shipping on orders over 25 dollars. Except Alaska.".into(),
            source: "policy".into(),
        })
        .unwrap();
    let old_f = store
        .add_fact(&NewFact {
            episode_id: ep2.id,
            statement: "Free shipping on orders over 25 dollars.".into(),
            confidence: 0.95,
            status: "active".into(),
            valid_from: Some("2023-01-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep2.id,
            statement: "Free shipping on orders over 50 dollars.".into(),
            confidence: 0.95,
            status: "active".into(),
            valid_from: Some("2024-01-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: Some(old_f.id),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    let req2 = CompileRequest {
        query: "Free shipping on orders".into(),
        layer: Some("semantic".into()),
        corpus: Some("d5b".into()),
        include_core_blocks: false,
        include_vault: false,
        ..Default::default()
    };
    let resp2 = compiler::compile_context(&cfg, &req2).unwrap();
    assert!(resp2.compiled_text.contains("50 dollars"));
    assert!(
        !resp2.compiled_text.contains("25 dollars"),
        "superseded child revived via parent! compiled: {}",
        resp2.compiled_text
    );
}

#[test]
fn d6_pure_read_only_search_and_single_post_publish_credit() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "d6".into(),
            title: "Telemetry".into(),
            content: "Orion telemetry notes.".into(),
            source: "doc".into(),
        })
        .unwrap();

    let f_keep = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Orion telemetry interval is 10 seconds.".into(),
            confidence: 0.99,
            status: "active".into(),
            valid_from: Some("2024-01-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    let f_drop = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: format!(
                "Orion telemetry verbose appendix: {}",
                "padding ".repeat(220)
            ),
            confidence: 0.50,
            status: "active".into(),
            valid_from: Some("2024-01-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    // 1. Speculative compile must NOT increment access_count on ANY fact.
    let spec_req = CompileRequest {
        query: "Orion telemetry".into(),
        layer: Some("semantic".into()),
        corpus: Some("d6".into()),
        token_budget: 64,
        include_core_blocks: false,
        include_vault: false,
        expand_neighbors: false,
        speculative: true,
        ..Default::default()
    };
    let _ = compiler::compile_context(&cfg, &spec_req).unwrap();
    let facts_after_spec = store.list_facts(Some("semantic"), Some("d6"), None, None, 10).unwrap();
    for f in &facts_after_spec {
        assert_eq!(f.access_count, 0, "speculative compile mutated access_count");
    }

    // 2. Normal EmittedOnce compile increments ONLY emitted fact by exactly 1, leaving dropped fact at 0.
    let mut emit_req = spec_req.clone();
    emit_req.speculative = false;
    emit_req.reinforcement_policy = ReinforcementPolicy::EmittedOnce;
    let resp = compiler::compile_context(&cfg, &emit_req).unwrap();
    assert!(resp.selected.iter().any(|s| s.id == format!("fact:{}", f_keep.id)));
    assert!(!resp.selected.iter().any(|s| s.id == format!("fact:{}", f_drop.id)));

    let facts_after_emit = store.list_facts(Some("semantic"), Some("d6"), None, None, 10).unwrap();
    let keep_acc = facts_after_emit.iter().find(|f| f.id == f_keep.id).unwrap().access_count;
    let drop_acc = facts_after_emit.iter().find(|f| f.id == f_drop.id).unwrap().access_count;
    assert_eq!(keep_acc, 1, "emitted fact should have access_count == 1");
    assert_eq!(drop_acc, 0, "dropped fact must remain at access_count == 0");
}

#[test]
fn d7_compile_cache_invalidates_at_future_activation_horizon() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    compiler::clear_compile_cache();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "d7".into(),
            title: "Scheduled activation".into(),
            content: "Helios activation container.".into(),
            source: "sched".into(),
        })
        .unwrap();

    let activate_at = memory::canonical_utc_rfc3339(Utc::now() + Duration::seconds(2));
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Helios flare protocol is now active.".into(),
            confidence: 0.99,
            status: "active".into(),
            valid_from: Some(activate_at),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    let req = CompileRequest {
        query: "Helios flare protocol".into(),
        layer: Some("semantic".into()),
        corpus: Some("d7".into()),
        include_core_blocks: false,
        include_vault: false,
        ..Default::default()
    };

    // Before activation: fact is not yet active, so result is empty (cached with horizon).
    let before = compiler::compile_context(&cfg, &req).unwrap();
    assert!(
        !before.compiled_text.contains("now active"),
        "fact should not be active before valid_from"
    );

    // Wait past activation horizon (2.3s) and query identically with NO writes.
    std::thread::sleep(std::time::Duration::from_millis(2300));
    let after = compiler::compile_context(&cfg, &req).unwrap();
    assert!(
        after.compiled_text.contains("now active"),
        "compile cache failed to invalidate at activation horizon! got: {}",
        after.compiled_text
    );
}

#[test]
fn p1_enclosing_session_header_binding_and_distinct_dated_repeats() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep1 = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "p1".into(),
            title: "Session 3".into(),
            content: "[Session 3 | 2025-02-01]\nUser: Backup checksum verified.".into(),
            source: "log".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep1.id,
            statement: "User: Backup checksum verified.".into(),
            confidence: 0.95,
            status: "active".into(),
            valid_from: Some("2025-02-01T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    let ep2 = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "p1".into(),
            title: "Session 4".into(),
            content: "[Session 4 | 2025-02-08]\nUser: Backup checksum verified.".into(),
            source: "log".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep2.id,
            statement: "User: Backup checksum verified.".into(),
            confidence: 0.95,
            status: "active".into(),
            valid_from: Some("2025-02-08T00:00:00Z".into()),
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    let req = CompileRequest {
        query: "Backup checksum verified".into(),
        layer: Some("episodic".into()),
        corpus: Some("p1".into()),
        include_core_blocks: false,
        include_vault: false,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    assert!(
        resp.compiled_text.contains("[Session 3 | 2025-02-01]"),
        "missing Session 3 enclosing header: {}",
        resp.compiled_text
    );
    assert!(
        resp.compiled_text.contains("[Session 4 | 2025-02-08]"),
        "missing Session 4 enclosing header (distinct repeat collapsed!): {}",
        resp.compiled_text
    );
}

#[test]
fn front3_future_episode_blocked_and_aux_cache_tracks_inode() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Insert 1 future-dated episode (2099) in an otherwise empty/all-eligible store.
    store
        .ingest_batch(
            &BatchIngestRequest {
                episodes: vec![BatchEpisodeInput {
                    layer: "semantic".into(),
                    corpus: "f3".into(),
                    title: "Future launch".into(),
                    content: "Valkyrie future launch 2099 scheduled.".into(),
                    source: "sched".into(),
                    event_time: Some("2099-01-01T00:00:00Z".into()),
                    ..Default::default()
                }],
                facts: vec![],
            },
            None,
            "",
        )
        .unwrap();

    let req = CompileRequest {
        query: "Valkyrie future launch".into(),
        layer: Some("semantic".into()),
        corpus: Some("f3".into()),
        include_core_blocks: false,
        include_vault: false,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    assert!(
        resp.selected.is_empty(),
        "future-dated episode must never leak on fast path: {:?}",
        resp.selected
    );

    // Replace DB at exact same path (new inode) and verify aux_table_presence sees fresh flags.
    let gen0 = store.store_gen().unwrap();
    let p0 = store.aux_table_presence(gen0).unwrap();
    assert!(!p0.has_blocks);
    drop(store);
    let db_path = MemoryStore::db_path(&cfg.state_root);
    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(db_path.with_extension("sqlite-wal"));
    let _ = std::fs::remove_file(db_path.with_extension("sqlite-shm"));
    let store2 = MemoryStore::open(&cfg.state_root).unwrap();
    store2
        .set_memory_block(&thaladex_memory::memory::UpsertMemoryBlock {
            namespace: "f3".into(),
            block_key: "k1".into(),
            content: "Fresh block after inode replacement".into(),
            max_chars: None,
            expected_version: None,
        })
        .unwrap();
    let gen2 = store2.store_gen().unwrap();
    let p2 = store2.aux_table_presence(gen2).unwrap();
    assert!(p2.has_blocks, "aux_table_presence must track new inode cleanly");
}
