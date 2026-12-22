use tempfile::tempdir;
use thaladex_memory::{
    compiler::{
        CompileRequest, PackFormat, ReinforcementPolicy, clear_compile_cache, compile_context,
    },
    config::Config,
    memory::{MemoryStore, NewEpisode, NewFact},
};

fn test_config(root: &std::path::Path, cache_entries: usize) -> Config {
    let vault = root.join("vault");
    let state = root.join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        compile_cache_entries: Some(cache_entries),
        ..Default::default()
    }
}

fn fact_access_count(store: &MemoryStore, fact_id: i64) -> i64 {
    store
        .connection()
        .query_row(
            "SELECT access_count FROM facts WHERE id = ?1",
            [fact_id],
            |r| r.get(0),
        )
        .unwrap()
}

#[test]
fn test_v08_8a_emitted_once_cached_and_uncached_apply_identical_credit_and_zero_for_discarded() {
    clear_compile_cache();
    let tmp = tempdir().unwrap();
    let cfg = test_config(tmp.path(), 32);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "reinforce".into(),
            title: "Ops".into(),
            content: "Operations".into(),
            source: "test".into(),
        })
        .unwrap();

    let f_kept = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "ZephyrCluster primary database runs on port 5432.".into(),
            confidence: 0.95,
            status: "active".into(),
            ..Default::default()
        })
        .unwrap();
    let f_discarded = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "ZephyrCluster excluded active tail turn on port 5433.".into(),
            confidence: 0.90,
            status: "active".into(),
            ..Default::default()
        })
        .unwrap();

    assert_eq!(fact_access_count(&store, f_kept.id), 0);
    assert_eq!(fact_access_count(&store, f_discarded.id), 0);

    let req = CompileRequest {
        query: "ZephyrCluster port".into(),
        corpus: Some("reinforce".into()),
        include_vault: false,
        include_core_blocks: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        expand_neighbors: false,
        exclude_texts: vec!["ZephyrCluster excluded active tail turn on port 5433.".into()],
        ..Default::default()
    };

    // 1. Uncached compile (default EmittedOnce): f_kept gets +1, f_discarded gets 0.
    let r1 = compile_context(&cfg, &req).unwrap();
    assert!(!r1.cache_hit);
    assert_eq!(
        r1.reinforcement_policy,
        Some(ReinforcementPolicy::EmittedOnce)
    );
    assert_eq!(r1.reinforced_fact_ids, vec![f_kept.id]);
    assert_eq!(fact_access_count(&store, f_kept.id), 1);
    assert_eq!(fact_access_count(&store, f_discarded.id), 0);

    // 2. Cached replay: identical selected IDs AND identical +1 credit for f_kept, 0 for f_discarded.
    let r2 = compile_context(&cfg, &req).unwrap();
    assert!(r2.cache_hit);
    let ids1: Vec<&str> = r1.selected.iter().map(|s| s.id.as_str()).collect();
    let ids2: Vec<&str> = r2.selected.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids1, ids2);
    assert_eq!(r2.reinforced_fact_ids, vec![f_kept.id]);
    assert_eq!(fact_access_count(&store, f_kept.id), 2);
    assert_eq!(fact_access_count(&store, f_discarded.id), 0);
}

#[test]
fn test_v08_8a_dependency_aware_cache_invalidation_on_scope_policy_and_deletion() {
    clear_compile_cache();
    let tmp = tempdir().unwrap();
    let cfg = test_config(tmp.path(), 32);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep_a = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "scope_a".into(),
            title: "A".into(),
            content: "A".into(),
            source: "test".into(),
        })
        .unwrap();
    let f_a = store
        .add_fact(&NewFact {
            episode_id: ep_a.id,
            statement: "CanaryTokenA belongs strictly to scope_a.".into(),
            confidence: 0.95,
            status: "active".into(),
            ..Default::default()
        })
        .unwrap();

    let ep_b = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "scope_b".into(),
            title: "B".into(),
            content: "B".into(),
            source: "test".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_b.id,
            statement: "CanaryTokenA belongs strictly to scope_b.".into(),
            confidence: 0.95,
            status: "active".into(),
            ..Default::default()
        })
        .unwrap();

    let req_a = CompileRequest {
        query: "CanaryTokenA".into(),
        corpus: Some("scope_a".into()),
        include_vault: false,
        include_core_blocks: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        expand_neighbors: false,
        ..Default::default()
    };
    let r1 = compile_context(&cfg, &req_a).unwrap();
    assert!(!r1.cache_hit);
    // Scope change -> cache miss, zero cross-scope leakage.
    let req_b = CompileRequest {
        corpus: Some("scope_b".into()),
        ..req_a.clone()
    };
    let rb = compile_context(&cfg, &req_b).unwrap();
    assert!(!rb.cache_hit);
    assert!(rb.compiled_text.contains("scope_b"));
    assert!(!rb.compiled_text.contains("scope_a"));

    // Policy change -> different policy_digest, cache miss.
    let req_md = CompileRequest {
        pack_format: PackFormat::Markdown,
        ..req_a.clone()
    };
    let r_md = compile_context(&cfg, &req_md).unwrap();
    assert!(!r_md.cache_hit);
    assert_ne!(r_md.pack_format, r1.pack_format);
    // Deletion -> bumps store_gen, immediately invalidates cached scope_a entry (zero stale eligibility).
    assert!(store.delete_fact(f_a.id).unwrap());
    let r_after_del = compile_context(&cfg, &req_a).unwrap();
    assert!(!r_after_del.cache_hit);
    assert!(!r_after_del.compiled_text.contains("scope_a"));
    assert!(r_after_del.selected.is_empty());
}

use serde_json::json;
use thaladex_memory::{
    compiler::{
        CandidateItem, PackOptions, compile_candidates_with_options, jaccard_similarity,
        tokenize_terms,
    },
    rerank::prune_episode_stubs_with_facts,
};
fn cand(id: &str, text: &str, score: f64, pinned: bool) -> CandidateItem {
    CandidateItem {
        id: id.to_string(),
        kind: if pinned { "core_block" } else { "fact" }.to_string(),
        citation: id.to_string(),
        text: text.to_string(),
        raw_score: score,
        source_group: if pinned { "core_block" } else { "memory" },
        pinned,
        superseded: false,
    }
}

#[test]
fn test_v07_7c_dedup_discriminator_veto_preserves_distinct_values_and_drops_true_repeats() {
    // 1. Reproduce baseline raw-Jaccard collapse on "port 1" vs "port 2" (raw Jaccard == 1.0).
    let a = "Service gateway listens on port 1 for internal traffic.";
    let b = "Service gateway listens on port 2 for internal traffic.";
    let raw_j = jaccard_similarity(&tokenize_terms(a), &tokenize_terms(b));
    assert!(
        raw_j >= 0.80,
        "baseline raw Jaccard collapsed port 1 and port 2: {raw_j}"
    );
    assert!(thaladex_memory::rerank::has_distinct_discriminator(a, b));
    // All 6 discriminator classes must survive both MMR redundancy and exclude_texts Jaccard.
    let pairs = [
        (
            "port_1",
            "Service gateway listens on port 1 for internal traffic.",
            "port_2",
            "Service gateway listens on port 2 for internal traffic.",
        ),
        (
            "node_a",
            "Cluster failover target is node A during maintenance.",
            "node_b",
            "Cluster failover target is node B during maintenance.",
        ),
        (
            "neg_pos",
            "Automatic retry backoff is enabled for background workers.",
            "neg_neg",
            "Automatic retry backoff is not enabled for background workers.",
        ),
        (
            "flag_1",
            "Run migration script with --dry-run before deployment.",
            "flag_2",
            "Run migration script with --force before deployment.",
        ),
        (
            "unit_ms",
            "Health probe timeout threshold is 15 ms on loopback.",
            "unit_s",
            "Health probe timeout threshold is 15 s on loopback.",
        ),
        (
            "spk_alice",
            "Alice: approve staging release after smoke tests pass.",
            "spk_bob",
            "Bob: approve staging release after smoke tests pass.",
        ),
    ];

    for (id1, txt1, id2, txt2) in pairs {
        // MMR packing keeps both distinct statements.
        let resp = compile_candidates_with_options(
            "service cluster retry migration timeout release",
            vec![cand(id1, txt1, 0.95, false), cand(id2, txt2, 0.90, false)],
            1024,
            0.72,
            PackFormat::Compact,
            &PackOptions::default(),
        );
        let sel_ids: Vec<&str> = resp.selected.iter().map(|s| s.id.as_str()).collect();
        assert!(
            sel_ids.contains(&id1) && sel_ids.contains(&id2),
            "MMR must preserve both {id1} and {id2}, got {sel_ids:?}"
        );

        // Active-tail exclude_texts on txt1 must NOT exclude distinct txt2.
        let resp_excl = compile_candidates_with_options(
            "service cluster retry migration timeout release",
            vec![cand(id1, txt1, 0.95, false), cand(id2, txt2, 0.90, false)],
            1024,
            0.72,
            PackFormat::Compact,
            &PackOptions {
                exclude_texts: vec![txt1.to_string()],
                ..Default::default()
            },
        );
        let sel_excl: Vec<&str> = resp_excl.selected.iter().map(|s| s.id.as_str()).collect();
        assert!(
            !sel_excl.contains(&id1) && sel_excl.contains(&id2),
            "exclude_texts for {id1} must exclude {id1} but keep {id2}, got {sel_excl:?}"
        );
    }

    // Negative control: genuinely repeated near-duplicate with identical discriminators IS still excluded.
    let orig = "Configure postgres connection pool timeout to 15 seconds for payment worker.";
    let dup = "Configure postgres connection pool timeout to 15 seconds for payment worker now!";
    let resp_dup = compile_candidates_with_options(
        "postgres timeout",
        vec![cand("f_orig", orig, 0.95, false)],
        1024,
        0.72,
        PackFormat::Compact,
        &PackOptions {
            exclude_texts: vec![dup.to_string()],
            ..Default::default()
        },
    );
    assert!(resp_dup.selected.is_empty());
    assert_eq!(resp_dup.dropped[0].why_dropped, "excluded_active_tail");
}

#[test]
fn test_v07_7c_parent_child_pruning_retains_uncovered_spans_and_blocks_superseded() {
    // 1. Fully covered parent stub is pruned.
    let mut covered_hits = vec![
        json!({
            "record_type": "episode",
            "id": 10,
            "excerpt": "Atlas deploys on Warp host port 8080."
        }),
        json!({
            "record_type": "fact",
            "id": 101,
            "episode_id": 10,
            "status": "active",
            "excerpt": "Atlas deploys on Warp host port 8080."
        }),
    ];
    prune_episode_stubs_with_facts(&mut covered_hits, None);
    assert_eq!(covered_hits.len(), 1);
    assert_eq!(covered_hits[0]["record_type"], "fact");

    // 2. Partial extraction parent with uncovered evidence retains ONLY the uncovered span.
    let mut partial_hits = vec![
        json!({
            "record_type": "episode",
            "id": 20,
            "excerpt": "Atlas deploys on Warp host port 8080. Emergency rollback requires draining beacon reverse proxy certificates first."
        }),
        json!({
            "record_type": "fact",
            "id": 201,
            "episode_id": 20,
            "status": "active",
            "excerpt": "Atlas deploys on Warp host port 8080."
        }),
    ];
    prune_episode_stubs_with_facts(&mut partial_hits, None);
    assert_eq!(partial_hits.len(), 2);
    let ep_hit = partial_hits
        .iter()
        .find(|h| h["record_type"] == "episode")
        .expect("uncovered parent span must survive");
    assert_eq!(ep_hit["partial_parent_preserved"], true);
    let kept_span = ep_hit["excerpt"].as_str().unwrap();
    assert!(kept_span.contains("draining beacon reverse proxy certificates"));
    assert!(!kept_span.contains("Warp host port 8080"));

    // 3. Safety invariant: parent with a superseded child fact is NEVER retained as current truth.
    let mut sup_hits = vec![
        json!({
            "record_type": "episode",
            "id": 30,
            "excerpt": "Atlas used deprecated port 7000. Emergency rollback requires draining beacon reverse proxy certificates first."
        }),
        json!({
            "record_type": "fact",
            "id": 301,
            "episode_id": 30,
            "status": "superseded",
            "excerpt": "Atlas used deprecated port 7000."
        }),
    ];
    prune_episode_stubs_with_facts(&mut sup_hits, None);
    assert!(
        !sup_hits.iter().any(|h| h["record_type"] == "episode"),
        "parent containing superseded child claim must not be reconveyed as current truth"
    );
}

#[test]
fn scoped_mcp_envelope_fails_closed_without_credit() {
    use thaladex_memory::mcp::call;
    let tmp = tempdir().unwrap();
    let cfg = test_config(tmp.path(), 8);
    let s = MemoryStore::open(&cfg.state_root).unwrap();
    let e = s
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "delta".into(),
            source: "guide".into(),
            title: "Rates".into(),
            content: "Refund available.\nMinimum invoice 18.75 euros.".into(),
        })
        .unwrap();
    let f = s
        .add_fact(&NewFact {
            episode_id: e.id,
            statement: "Refund available.".into(),
            ..Default::default()
        })
        .unwrap();
    let mut q =
        json!({"query":"Refund","corpus":"delta","delivery_envelope":true,"include_vault":false});
    let resp = call(&cfg, "memory_compile_context", &q).unwrap();
    assert!(
        resp["compiled_text"]
            .as_str()
            .unwrap()
            .contains("18.75 euros")
    );
    assert_eq!(
        resp["citation_map"][0]["joined"][0],
        format!("episode:{}", e.id)
    );
    let n = serde_json::to_vec(&resp).unwrap().len();
    q["max_envelope_bytes"] = json!(n);
    assert_eq!(resp, call(&cfg, "memory_compile_context", &q).unwrap());
    q["max_envelope_bytes"] = json!(n - 1);
    assert!(call(&cfg, "memory_compile_context", &q).is_err());
    assert_eq!(fact_access_count(&s, f.id), 0);
}

#[test]
fn rejected_successors_leave_predecessor_current() {
    let tmp = tempdir().unwrap();
    let cfg = test_config(tmp.path(), 8);
    let s = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = s
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "ledger".into(),
            source: "guide".into(),
            title: "Office".into(),
            content: "Lease".into(),
        })
        .unwrap();
    let old = s
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Saffron office in York".into(),
            valid_from: Some("2020-01-01T00:00:00Z".into()),
            ..Default::default()
        })
        .unwrap();
    for (status, year) in [("draft", 2024), ("active", 2099), ("retired", 2024)] {
        assert!(
            s.add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Saffron office in Oslo".into(),
                supersedes_fact_id: Some(old.id),
                status: status.into(),
                valid_from: Some(format!("{year}-01-01T00:00:00Z")),
                ..Default::default()
            })
            .is_err()
        );
    }
    let r = compile_context(
        &cfg,
        &CompileRequest {
            query: "Saffron".into(),
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.compiled_text.contains("York") && !r.compiled_text.contains("Oslo"));
}
