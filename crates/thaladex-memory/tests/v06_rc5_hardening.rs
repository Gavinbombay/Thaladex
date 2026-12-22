use std::path::Path;
use tempfile::tempdir;
use thaladex_memory::{
    compiler::{self, CompileRequest, PackFormat},
    config::Config,
    embedding::Embedder,
    http,
    ledger::{append_audit_entry, verify_ledger},
    memory::{BatchEpisodeInput, BatchIngestRequest, MemoryStore, NewEpisode, NewFact},
};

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

#[test]
fn f22_indexed_episode_status_scales_past_200_and_distinguishes_states() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();

    let mut items = Vec::with_capacity(260);
    items.push(BatchEpisodeInput {
        layer: "agent_memory".to_string(),
        corpus: "task".to_string(),
        title: "msg-0-user".to_string(),
        content: "OPENING_SPEC_ALPHA".to_string(),
        source: "shell".to_string(),
        facts: vec![],
        producer_id: Some("context_proxy".to_string()),
        event_id: Some("ev-open-0".to_string()),
        chunk_pos: Some(0),
        event_order: Some(0),
        event_time: None,
        role: Some("user".to_string()),
        source_ref: Some("ref-open-0".to_string()),
        revision: None,
        source_time_basis: None,
    });
    for i in 1..260 {
        items.push(BatchEpisodeInput {
            layer: "agent_memory".to_string(),
            corpus: "task".to_string(),
            title: format!("msg-{i}-assistant"),
            content: format!("step {i} output"),
            source: "shell".to_string(),
            facts: vec![],
            producer_id: Some("context_proxy".to_string()),
            event_id: Some(format!("ev-{i}")),
            chunk_pos: Some(0),
            event_order: Some(i as i64),
            event_time: None,
            role: Some("assistant".to_string()),
            source_ref: Some(format!("ref-{i}")),
            revision: None,
            source_time_basis: None,
        });
    }
    store
        .ingest_batch(
            &BatchIngestRequest {
                episodes: items,
                facts: vec![],
            },
            None,
            "",
        )
        .unwrap();

    // Classic listing is capped at 200 and does NOT contain msg-0-user.
    let listed = store.list_episodes(Some("agent_memory"), Some("task"), 200).unwrap();
    assert_eq!(listed.len(), 200);
    assert!(!listed.iter().any(|e| e.title == "msg-0-user"));
    assert_eq!(store.count_active_episodes(Some("agent_memory"), Some("task")).unwrap(), 260);

    // Indexed status lookup finds msg-0-user active beyond 200 episodes.
    let st_active = store
        .episode_status_by_prefix("msg-0-user", Some("agent_memory"), Some("task"))
        .unwrap();
    assert_eq!(st_active["status"], "active");
    assert_eq!(st_active["active_count"], 1);

    // Missing episode reports missing.
    let st_missing = store
        .episode_status_by_prefix("msg-9999-user", Some("agent_memory"), Some("task"))
        .unwrap();
    assert_eq!(st_missing["status"], "missing");

    // Withdrawing msg-0-user transitions status cleanly to withdrawn.
    store
        .withdraw_source_scoped(
            None,
            Some("context_proxy"),
            Some("ev-open-0"),
            Some("user requested withdrawal"),
            Some("agent_memory"),
            Some("task"),
        )
        .unwrap();
    let st_withdrawn = store
        .episode_status_by_prefix("msg-0-user", Some("agent_memory"), Some("task"))
        .unwrap();
    assert_eq!(st_withdrawn["status"], "withdrawn");
    assert_eq!(st_withdrawn["withdrawn_count"], 1);
}

#[test]
fn n5_verify_ledger_distinguishes_empty_unchained_and_verified() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();

    // Fresh store has zero audit entries -> must report empty and ok=false.
    let empty = store.verify_ledger().unwrap();
    assert!(!empty.ok, "empty ledger must not pass as ok=true");
    assert_eq!(empty.status, "empty");
    assert_eq!(empty.total_entries, 0);

    // Appending a chained audit entry transitions to verified + ok=true.
    append_audit_entry(
        store.connection(),
        "2026-12-16T00:00:00Z",
        "test_action",
        "agent_memory",
        "default",
        "e1",
        "chained test entry",
    )
    .unwrap();
    let verified = store.verify_ledger().unwrap();
    assert!(verified.ok);
    assert_eq!(verified.status, "verified");
    assert_eq!(verified.chained_entries, 1);

    // Unchained-only ledger (legacy rows without hashes) -> unchained and ok=false.
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE folio_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL, action TEXT NOT NULL, layer TEXT NOT NULL,
            corpus TEXT NOT NULL, entity_id TEXT NOT NULL, summary TEXT NOT NULL
        );
        INSERT INTO folio_audit (ts, action, layer, corpus, entity_id, summary)
        VALUES ('2026-12-16T00:00:00Z', 'legacy', 'l', 'c', '1', 'old');",
    )
    .unwrap();
    let unchained = verify_ledger(&conn).unwrap();
    assert!(!unchained.ok);
    assert_eq!(unchained.status, "unchained");
    assert_eq!(unchained.legacy_unchained_entries, 1);
}

#[test]
fn n6_list_facts_returns_only_current_active_facts_by_default() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "proj".into(),
            title: "ep1".into(),
            content: "fact lifecycle test".into(),
            source: "test".into(),
        })
        .unwrap();
    let f1 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Port is 8080".into(),
            confidence: 0.9,
            status: "active".into(),
            valid_from: Some("2026-01-01T00:00:00Z".into()),
            ..Default::default()
        })
        .unwrap();
    let f2 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Port is 9090".into(),
            confidence: 0.95,
            status: "active".into(),
            valid_from: Some("2026-06-01T00:00:00Z".into()),
            supersedes_fact_id: Some(f1.id),
            ..Default::default()
        })
        .unwrap();
    store
        .connection()
        .execute(
            "UPDATE facts SET status = 'retired' WHERE id = ?1",
            rusqlite::params![f1.id],
        )
        .unwrap();
    let f3 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Draft hypothesis".into(),
            confidence: 0.5,
            status: "draft".into(),
            valid_from: Some("2026-06-01T00:00:00Z".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(f3.status, "draft");

    // Default list_facts returns ONLY current active fact f2.
    let current = store
        .list_facts(Some("agent_memory"), Some("proj"), None, None, 50)
        .unwrap();
    assert_eq!(current.len(), 1);
    assert_eq!(current[0].id, f2.id);

    // include_historical=true surfaces retired + draft + active rows.
    let all = store
        .list_facts_with_options(Some("agent_memory"), Some("proj"), None, None, true, 50)
        .unwrap();
    assert_eq!(all.len(), 3);
}

#[test]
fn n7_f13_n9_withdrawal_redaction_scoping_and_vector_cleanup() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // N7: withdrawal reason containing a secret must be rejected.
    let err = store
        .withdraw_source_scoped(
            Some("shared-ref"),
            None,
            None,
            Some("leaked token ghp_1234567890abcdefghijklmnopqrstuvwxyz"),
            Some("agent_memory"),
            Some("corpus_a"),
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("redaction_blocked"),
        "expected redaction_blocked, got: {err}"
    );

    // F13: same source_ref in two corpora; scoped withdrawal only withdraws corpus_a.
    let ep_a = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "corpus_a".into(),
            title: "ep-a".into(),
            content: "alpha secret content".into(),
            source: "shared-ref".into(),
        })
        .unwrap();
    let _ep_b = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "corpus_b".into(),
            title: "ep-b".into(),
            content: "beta content".into(),
            source: "shared-ref".into(),
        })
        .unwrap();

    // N9: attach a vector to ep_a, withdraw ep_a, verify vector is deleted.
    store.set_vector("episode", ep_a.id, "test-model", &[1.0, 0.0, 0.0]).unwrap();
    let vec_before: i64 = store
        .connection()
        .query_row(
            "SELECT COUNT(*) FROM memory_vectors WHERE record_type='episode' AND record_id=?1",
            rusqlite::params![ep_a.id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(vec_before, 1);

    let report = store
        .withdraw_source_scoped(
            Some("shared-ref"),
            None,
            None,
            Some("operator cleanup"),
            Some("agent_memory"),
            Some("corpus_a"),
        )
        .unwrap();
    assert_eq!(report["deleted_vectors"], 1);

    let vec_after: i64 = store
        .connection()
        .query_row(
            "SELECT COUNT(*) FROM memory_vectors WHERE record_type='episode' AND record_id=?1",
            rusqlite::params![ep_a.id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(vec_after, 0);
    let st_a = store
        .episode_status_by_prefix("ep-a", Some("agent_memory"), Some("corpus_a"))
        .unwrap();
    let st_b = store
        .episode_status_by_prefix("ep-b", Some("agent_memory"), Some("corpus_b"))
        .unwrap();
    assert_eq!(st_a["status"], "withdrawn");
    assert_eq!(st_b["status"], "active");

    let embedder = Embedder::new(&cfg).unwrap();
    assert_eq!(store.embed_missing(&embedder, "test-model").unwrap(), 0);
}

#[test]
fn n8_compile_cache_invalidates_across_db_replacement_with_same_store_gen() {
    compiler::clear_compile_cache();
    let dir_a = tempdir().unwrap();
    let dir_b = tempdir().unwrap();
    let cfg_a = test_config(dir_a.path());
    let cfg_b = test_config(dir_b.path());

    for (state, token) in [(&cfg_a.state_root, "ALPHA_SECRET_111"), (&cfg_b.state_root, "BETA_REPLACEMENT_222")] {
        let s = MemoryStore::open(state).unwrap();
        let ep = s
            .add_episode(&NewEpisode {
                layer: "agent_memory".into(),
                corpus: "c".into(),
                title: "t".into(),
                content: format!("Deployment code is {token}"),
                source: "test".into(),
            })
            .unwrap();
        s.add_fact(&NewFact {
            episode_id: ep.id,
            statement: format!("Deployment code is {token}"),
            confidence: 0.95,
            status: "active".into(),
            ..Default::default()
        })
        .unwrap();
        s.checkpoint_wal().unwrap();
    }

    let req = CompileRequest {
        query: "Deployment code".to_string(),
        layer: Some("agent_memory".to_string()),
        corpus: Some("c".to_string()),
        token_budget: 256,
        include_vault: false,
        pack_format: PackFormat::Compact,
        ..CompileRequest::default()
    };

    let r1 = compiler::compile_context(&cfg_a, &req).unwrap();
    assert!(!r1.cache_hit);
    assert!(r1.compiled_text.contains("ALPHA_SECRET_111"));
    let r1_hit = compiler::compile_context(&cfg_a, &req).unwrap();
    assert!(r1_hit.cache_hit);

    MemoryStore::close_and_checkpoint_pool(&cfg_a.state_root).unwrap();
    MemoryStore::close_and_checkpoint_pool(&cfg_b.state_root).unwrap();
    let db_a = MemoryStore::db_path(&cfg_a.state_root);
    let db_b = MemoryStore::db_path(&cfg_b.state_root);
    let tmp_copy = cfg_a.state_root.join("restored.sqlite");
    std::fs::copy(&db_b, &tmp_copy).unwrap();
    let _ = std::fs::remove_file(cfg_a.state_root.join("memory_layers.sqlite-wal"));
    let _ = std::fs::remove_file(cfg_a.state_root.join("memory_layers.sqlite-shm"));
    std::fs::rename(&tmp_copy, &db_a).unwrap();

    let r2 = compiler::compile_context(&cfg_a, &req).unwrap();
    assert!(!r2.cache_hit, "replaced DB inode must bypass stale compile cache");
    assert!(
        r2.compiled_text.contains("BETA_REPLACEMENT_222"),
        "expected replaced DB content, got: {}",
        r2.compiled_text
    );
}

#[test]
fn n10_wal_checkpoint_truncates_wal_cleanly() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "c".into(),
            title: "wal-test".into(),
            content: "x".repeat(4096),
            source: "test".into(),
        })
        .unwrap();
    let (busy, _log, _ckpt) = store.checkpoint_wal().unwrap();
    assert_eq!(busy, 0);
    drop(store);
    MemoryStore::close_and_checkpoint_pool(dir.path()).unwrap();
    let wal_path = dir.path().join("memory_layers.sqlite-wal");
    if wal_path.exists() {
        assert_eq!(std::fs::metadata(&wal_path).unwrap().len(), 0);
    }
}

#[test]
fn n11_delete_fact_scoped_respects_corpus_boundary() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "c1".into(),
            title: "t".into(),
            content: "hello".into(),
            source: "test".into(),
        })
        .unwrap();
    let f = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "fact in c1".into(),
            confidence: 0.9,
            status: "active".into(),
            ..Default::default()
        })
        .unwrap();
    assert!(!store.delete_fact_scoped(f.id, Some("agent_memory"), Some("c2")).unwrap());
    assert!(store.delete_fact_scoped(f.id, Some("agent_memory"), Some("c1")).unwrap());
}

#[test]
fn f14_http_error_classification_and_episode_status_route() {
    let dir = tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    let sock = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = sock.local_addr().unwrap();
    drop(sock);
    cfg.bind = addr;
    let base = format!("http://{addr}");

    std::thread::spawn(move || {
        let _ = http::serve(cfg);
    });
    let client = reqwest::blocking::Client::new();
    for _ in 0..40 {
        if client.get(format!("{base}/health")).send().is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }

    // Missing title_prefix -> 400 BAD_REQUEST
    let r_bad = client.get(format!("{base}/v1/memory/episodes/status")).send().unwrap();
    assert_eq!(r_bad.status(), 400);

    // Valid missing episode -> 200 OK with status="missing"
    let r_miss = client
        .get(format!("{base}/v1/memory/episodes/status?title_prefix=msg-0-user&layer=agent_memory&corpus=task"))
        .send()
        .unwrap();
    assert_eq!(r_miss.status(), 200);
    let v: serde_json::Value = r_miss.json().unwrap();
    assert_eq!(v["status"], "missing");

    // Secret in withdraw reason -> 400 BAD_REQUEST
    let r_sec = client
        .post(format!("{base}/v1/memory/withdraw"))
        .json(&serde_json::json!({
            "source_ref": "s1",
            "reason": "ghp_1234567890abcdefghijklmnopqrstuvwxyz"
        }))
        .send()
        .unwrap();
    assert_eq!(r_sec.status(), 400);
}
