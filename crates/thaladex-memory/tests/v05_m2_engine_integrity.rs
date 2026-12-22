use serde_json::{Value, json};
use thaladex_memory::ann::AnnIndex;
use thaladex_memory::ann_disk::{DiskSearchParams, DiskSegmentBuildConfig, DiskSegmentBuilder, DiskSegmentStore};
use thaladex_memory::config::Config;
use thaladex_memory::embedding::Embedder;
use thaladex_memory::memory::{
    BatchIngestRequest, MemoryStore, NewEpisode, NewFact, VectorSearchStatus,
};

fn fact_ids_at(store: &MemoryStore, query: &str, layer: &str, corpus: &str, as_of: &str) -> Vec<i64> {
    let mut ids: Vec<i64> = store
        .search_records_hybrid(query, None, Some(layer), Some(corpus), Some(as_of), 20)
        .unwrap()
        .into_iter()
        .filter(|v| v["record_type"] == "fact")
        .map(|v| v["id"].as_i64().unwrap())
        .collect();
    ids.sort();
    ids
}

#[test]
fn m2_interval_rule_closes_at_min_end_and_rejects_invalid_intervals() {
    let tmp = tempfile::tempdir().unwrap();
    let store = MemoryStore::open(tmp.path()).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "interval_rule".into(),
            title: "Atlas interval test".into(),
            content: "Atlas status transitions.".into(),
            source: "test".into(),
        })
        .unwrap();

    // Invalid intervals rejected on single add
    assert!(
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Atlas: status = inverted".into(),
                valid_from: Some("2026-01-20T00:00:00Z".into()),
                valid_until: Some("2026-01-10T00:00:00Z".into()),
                ..Default::default()
            })
            .is_err()
    );
    assert!(
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Atlas: status = zero".into(),
                valid_from: Some("2026-01-10T00:00:00Z".into()),
                valid_until: Some("2026-01-10T00:00:00Z".into()),
                ..Default::default()
            })
            .is_err()
    );

    // Invalid interval rejected on batch ingest
    assert!(
        store
            .ingest_batch(
                &BatchIngestRequest {
                    episodes: vec![],
                    facts: vec![NewFact {
                        episode_id: ep.id,
                        statement: "Atlas: status = batch_inverted".into(),
                        valid_from: Some("2026-01-20T00:00:00Z".into()),
                        valid_until: Some("2026-01-10T00:00:00Z".into()),
                        ..Default::default()
                    }],
                },
                None,
                "",
            )
            .is_err()
    );

    // Case 1: Old [Jan 1, Jan 20) explicitly replaced on Jan 10 -> closes at Jan 10 (zero overlap)
    let f_old = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Atlas: status = alpha".into(),
            valid_from: Some("2026-01-01T00:00:00Z".into()),
            valid_until: Some("2026-01-20T00:00:00Z".into()),
            ..Default::default()
        })
        .unwrap();
    let f_new = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Atlas: status = beta".into(),
            valid_from: Some("2026-01-10T00:00:00Z".into()),
            supersedes_fact_id: Some(f_old.id),
            ..Default::default()
        })
        .unwrap();

    let listed = store
        .list_facts_with_options(Some("semantic"), Some("interval_rule"), None, None, true, 20)
        .unwrap();
    let old_after = listed.iter().find(|f| f.id == f_old.id).unwrap();
    assert_eq!(old_after.status, "superseded");
    assert_eq!(
        old_after.valid_until.as_deref(),
        Some("2026-01-10T00:00:00.000000000Z")
    );

    assert_eq!(fact_ids_at(&store, "Atlas", "semantic", "interval_rule", "2026-01-09T00:00:00Z"), vec![f_old.id]);
    assert_eq!(fact_ids_at(&store, "Atlas", "semantic", "interval_rule", "2026-01-10T00:00:00Z"), vec![f_new.id]);
    assert_eq!(fact_ids_at(&store, "Atlas", "semantic", "interval_rule", "2026-01-15T00:00:00Z"), vec![f_new.id]);
    assert_eq!(fact_ids_at(&store, "Atlas", "semantic", "interval_rule", "2026-01-20T00:00:00Z"), vec![f_new.id]);

    // Case 2: Earlier recorded end [Feb 1, Feb 10) replaced on Feb 15 -> never lengthens end (gap preserved)
    let ep_orion = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "interval_rule".into(),
            title: "Orion interval test".into(),
            content: "Orion status transitions.".into(),
            source: "test".into(),
        })
        .unwrap();
    let g_old = store
        .add_fact(&NewFact {
            episode_id: ep_orion.id,
            statement: "Orion: status = standby".into(),
            valid_from: Some("2026-02-01T00:00:00Z".into()),
            valid_until: Some("2026-02-10T00:00:00Z".into()),
            ..Default::default()
        })
        .unwrap();
    let g_new = store
        .add_fact(&NewFact {
            episode_id: ep_orion.id,
            statement: "Orion: status = online".into(),
            valid_from: Some("2026-02-15T00:00:00Z".into()),
            supersedes_fact_id: Some(g_old.id),
            ..Default::default()
        })
        .unwrap();

    let listed2 = store
        .list_facts_with_options(Some("semantic"), Some("interval_rule"), None, None, true, 20)
        .unwrap();
    let g_old_after = listed2.iter().find(|f| f.id == g_old.id).unwrap();
    assert_eq!(
        g_old_after.valid_until.as_deref(),
        Some("2026-02-10T00:00:00.000000000Z"),
        "existing earlier end must never be lengthened"
    );
    assert_eq!(fact_ids_at(&store, "Orion", "semantic", "interval_rule", "2026-02-05T00:00:00Z"), vec![g_old.id]);
    assert!(fact_ids_at(&store, "Orion", "semantic", "interval_rule", "2026-02-12T00:00:00Z").is_empty());
    assert_eq!(fact_ids_at(&store, "Orion", "semantic", "interval_rule", "2026-02-15T00:00:00Z"), vec![g_new.id]);
}

#[test]
fn m2_aba_repetitions_late_corrections_ties_timezones_and_cross_corpus() {
    let tmp = tempfile::tempdir().unwrap();
    let store = MemoryStore::open(tmp.path()).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "lineage".into(),
            title: "Lineage test".into(),
            content: "Transitions and corrections.".into(),
            source: "test".into(),
        })
        .unwrap();
    let ep_other = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "other_corpus".into(),
            title: "Other corpus".into(),
            content: "Isolated.".into(),
            source: "test".into(),
        })
        .unwrap();

    // 1. A -> B -> A with time zones (+02:00, -05:00, Z)
    let f1 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Delta: mode = alpha".into(),
            valid_from: Some("2026-03-01T02:00:00+02:00".into()), // 2026-03-01T00:00:00Z
            auto_supersede: true,
            ..Default::default()
        })
        .unwrap();
    let f2 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Delta: mode = beta".into(),
            valid_from: Some("2026-03-09T19:00:00-05:00".into()), // 2026-03-10T00:00:00Z
            auto_supersede: true,
            ..Default::default()
        })
        .unwrap();
    let f3 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Delta: mode = alpha".into(),
            valid_from: Some("2026-03-20T00:00:00Z".into()),
            auto_supersede: true,
            ..Default::default()
        })
        .unwrap();

    assert_eq!(f2.supersedes_fact_id, Some(f1.id));
    assert_eq!(f3.supersedes_fact_id, Some(f2.id));
    assert_eq!(fact_ids_at(&store, "Delta", "semantic", "lineage", "2026-03-05T00:00:00Z"), vec![f1.id]);
    assert_eq!(fact_ids_at(&store, "Delta", "semantic", "lineage", "2026-03-15T00:00:00Z"), vec![f2.id]);
    assert_eq!(fact_ids_at(&store, "Delta", "semantic", "lineage", "2026-03-25T00:00:00Z"), vec![f3.id]);

    // 2. Late explicit correction targeting already-superseded f1 returns conflict without altering f1..f3
    let conflict_err = store.add_fact(&NewFact {
        episode_id: ep.id,
        statement: "Delta: mode = stale_override".into(),
        valid_from: Some("2026-03-05T00:00:00Z".into()),
        supersedes_fact_id: Some(f1.id),
        ..Default::default()
    });
    assert!(conflict_err.is_err(), "superseding non-active predecessor must fail with conflict");

    // 3. Cross-corpus explicit supersede rejected
    assert!(
        store
            .add_fact(&NewFact {
                episode_id: ep_other.id,
                statement: "Delta: mode = hijacked".into(),
                valid_from: Some("2026-03-25T00:00:00Z".into()),
                supersedes_fact_id: Some(f3.id),
                ..Default::default()
            })
            .is_err()
    );

    // 4. Equal-value repetition does not supersede
    let f3_dup = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Delta: mode = alpha".into(),
            valid_from: Some("2026-03-22T00:00:00Z".into()),
            auto_supersede: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(f3_dup.supersedes_fact_id, None);
    let cons = store.consolidate(Some("semantic"), Some("lineage"), true).unwrap();
    assert_eq!(cons["supersessions_applied"], 0);

    // 5. Late auto_supersede correction must NOT overwrite a later independent update
    let ep_nova = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "lineage".into(),
            title: "Nova lineage".into(),
            content: "Nova tier transitions.".into(),
            source: "test".into(),
        })
        .unwrap();
    let late_a = store
        .add_fact(&NewFact {
            episode_id: ep_nova.id,
            statement: "Nova: tier = bronze".into(),
            valid_from: Some("2026-04-01T00:00:00Z".into()),
            auto_supersede: false,
            ..Default::default()
        })
        .unwrap();
    let late_c = store
        .add_fact(&NewFact {
            episode_id: ep_nova.id,
            statement: "Nova: tier = gold".into(),
            valid_from: Some("2026-04-20T00:00:00Z".into()),
            auto_supersede: false,
            ..Default::default()
        })
        .unwrap();
    let late_b = store
        .add_fact(&NewFact {
            episode_id: ep_nova.id,
            statement: "Nova: tier = silver".into(),
            valid_from: Some("2026-04-10T00:00:00Z".into()),
            auto_supersede: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(late_b.status, "superseded");
    assert_eq!(late_b.valid_until.as_deref(), Some("2026-04-20T00:00:00.000000000Z"));
    assert_eq!(fact_ids_at(&store, "Nova", "semantic", "lineage", "2026-04-05T00:00:00Z"), vec![late_a.id]);
    assert_eq!(fact_ids_at(&store, "Nova", "semantic", "lineage", "2026-04-15T00:00:00Z"), vec![late_b.id]);
    assert_eq!(fact_ids_at(&store, "Nova", "semantic", "lineage", "2026-04-25T00:00:00Z"), vec![late_c.id]);

    // 6. Tied timestamps: auto_supersede & consolidate do NOT retire ambiguous same-start ties;
    // explicit supersedes_fact_id establishes revision precedence with zero overlap.
    let ep_pulse = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "lineage".into(),
            title: "Pulse ties".into(),
            content: "Pulse state ties.".into(),
            source: "test".into(),
        })
        .unwrap();
    let tie1 = store
        .add_fact(&NewFact {
            episode_id: ep_pulse.id,
            statement: "Pulse: state = warm".into(),
            valid_from: Some("2026-05-01T00:00:00Z".into()),
            auto_supersede: true,
            ..Default::default()
        })
        .unwrap();
    let tie2 = store
        .add_fact(&NewFact {
            episode_id: ep_pulse.id,
            statement: "Pulse: state = cool".into(),
            valid_from: Some("2026-05-01T00:00:00Z".into()),
            auto_supersede: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(tie2.supersedes_fact_id, None, "tied auto_supersede must not guess precedence");
    let cons_tie = store.consolidate(Some("semantic"), Some("lineage"), true).unwrap();
    assert_eq!(cons_tie["supersessions_applied"], 0, "tied consolidate must not guess precedence");

    let tie_explicit = store
        .add_fact(&NewFact {
            episode_id: ep_pulse.id,
            statement: "Pulse: state = resolved".into(),
            valid_from: Some("2026-05-01T00:00:00Z".into()),
            supersedes_fact_id: Some(tie1.id),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(tie_explicit.supersedes_fact_id, Some(tie1.id));
    let ids_tie = fact_ids_at(&store, "Pulse", "semantic", "lineage", "2026-05-01T00:00:00Z");
    assert!(!ids_tie.contains(&tie1.id));
    assert!(ids_tie.contains(&tie_explicit.id));

    // 7. Missing times (valid_from = None) still commit cleanly
    let undated = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Helios: status = nominal".into(),
            valid_from: None,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(undated.status, "active");
}

#[test]
fn m2_passive_banking_pair_and_multivalued_batch_stay_independent() {
    let tmp = tempfile::tempdir().unwrap();
    let store = MemoryStore::open(tmp.path()).unwrap();
    let cfg = Config {
        state_root: tmp.path().to_path_buf(),
        ..Config::default()
    };
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "banking".into(),
            title: "Banking events".into(),
            content: "Withdrawal and purchase complaints.".into(),
            source: "test".into(),
        })
        .unwrap();

    // Exact banking TTL pair from RC audit (facts 3571 -> 3814)
    let w = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "The wrong exchange rate was used for my cash withdrawal".into(),
            valid_from: Some("2026-06-01T00:00:00Z".into()),
            auto_supersede: true,
            ..Default::default()
        })
        .unwrap();
    let p = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "The wrong exchange rate was used when I purchased an item.".into(),
            valid_from: Some("2026-06-02T00:00:00Z".into()),
            auto_supersede: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(p.supersedes_fact_id, None);

    // Even with cosine >= 0.99 vectors, sleep_consolidate must keep passive event pairs independent
    store.set_vector("fact", w.id, "test-384", &[1.0, 0.01, 0.0]).unwrap();
    store.set_vector("fact", p.id, "test-384", &[1.0, 0.02, 0.0]).unwrap();

    let cons = store.consolidate(Some("semantic"), Some("banking"), true).unwrap();
    assert_eq!(cons["supersessions_applied"], 0);

    let sleep = store
        .sleep_consolidate(&cfg, None, Some("semantic"), Some("banking"), true)
        .unwrap();
    assert_eq!(sleep["near_duplicates_superseded"], 0);

    let facts = store
        .list_facts(Some("semantic"), Some("banking"), None, None, 10)
        .unwrap();
    let w_after = facts.iter().find(|f| f.id == w.id).unwrap();
    let p_after = facts.iter().find(|f| f.id == p.id).unwrap();
    assert_eq!(w_after.status, "active");
    assert_eq!(p_after.status, "active");
    assert_eq!(
        w_after.statement,
        "The wrong exchange rate was used for my cash withdrawal"
    );
    assert_eq!(
        p_after.statement,
        "The wrong exchange rate was used when I purchased an item."
    );

    // Batch ingest multi-valued predicates must also stay independent (previously bypassed allowlist)
    let batch = store
        .ingest_batch(
            &BatchIngestRequest {
                episodes: vec![],
                facts: vec![
                    NewFact {
                        episode_id: ep.id,
                        statement: "Gateway connects to Echo".into(),
                        valid_from: Some("2026-06-01T00:00:00Z".into()),
                        auto_supersede: true,
                        ..Default::default()
                    },
                    NewFact {
                        episode_id: ep.id,
                        statement: "Gateway connects to Warp".into(),
                        valid_from: Some("2026-06-02T00:00:00Z".into()),
                        auto_supersede: true,
                        ..Default::default()
                    },
                ],
            },
            None,
            "",
        )
        .unwrap();
    let bfacts = batch["facts"].as_array().unwrap();
    assert_eq!(bfacts.len(), 2);
    assert!(bfacts[1]["supersedes_fact_id"].is_null());
    let bf0_id = bfacts[0]["id"].as_i64().unwrap();
    let bf1_id = bfacts[1]["id"].as_i64().unwrap();
    let after_batch = store
        .list_facts(Some("semantic"), Some("banking"), None, None, 20)
        .unwrap();
    assert!(after_batch.iter().any(|f| f.id == bf0_id && f.status == "active"));
    assert!(after_batch.iter().any(|f| f.id == bf1_id && f.status == "active"));
}

#[test]
fn m2_vector_model_and_dimension_isolation_across_scan_ram_disk_and_fallback() {
    let dim = 384usize;
    let mut vec_hot = vec![0.0f32; dim];
    vec_hot[0] = 1.0;
    let mut vec_filler = vec![0.0f32; dim];
    vec_filler[1] = 1.0;

    // --- 1. Exact scan + legacy fallback isolation (< 512 vectors) ---
    let tmp1 = tempfile::tempdir().unwrap();
    let store1 = MemoryStore::open(tmp1.path()).unwrap();
    let ep1 = store1
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "vec_exact".into(),
            title: "Exact scan".into(),
            content: "Equal width incompatible models.".into(),
            source: "test".into(),
        })
        .unwrap();
    let fa = store1
        .add_fact(&NewFact {
            episode_id: ep1.id,
            statement: "Committed alpha record text".into(),
            ..Default::default()
        })
        .unwrap();
    let ep1_b = store1
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "vec_exact".into(),
            title: "Exact scan B".into(),
            content: "Model B space.".into(),
            source: "test".into(),
        })
        .unwrap();
    let fb = store1
        .add_fact(&NewFact {
            episode_id: ep1_b.id,
            statement: "Committed beta record text".into(),
            ..Default::default()
        })
        .unwrap();
    store1.set_vector("fact", fa.id, "model-a-384", &vec_hot).unwrap();
    store1.set_vector("fact", fb.id, "model-b-384", &vec_hot).unwrap();

    // Query with model-a-384 -> ONLY fa, ZERO fb
    let out_a = store1
        .search_records_hybrid_detailed(
            "nomatchtokenxyz",
            Some(&vec_hot),
            Some("model-a-384"),
            Some("semantic"),
            Some("vec_exact"),
            None,
            10,
        )
        .unwrap();
    assert_eq!(out_a.vector_status, VectorSearchStatus::ExactScan);
    let ids_a: Vec<i64> = out_a.hits.iter().map(|h| h["id"].as_i64().unwrap()).collect();
    assert_eq!(ids_a, vec![fa.id]);

    // Query with model-b-384 -> ONLY fb, ZERO fa
    let out_b = store1
        .search_records_hybrid_detailed(
            "nomatchtokenxyz",
            Some(&vec_hot),
            Some("model-b-384"),
            Some("semantic"),
            Some("vec_exact"),
            None,
            10,
        )
        .unwrap();
    assert_eq!(out_b.vector_status, VectorSearchStatus::ExactScan);
    let ids_b: Vec<i64> = out_b.hits.iter().map(|h| h["id"].as_i64().unwrap()).collect();
    assert_eq!(ids_b, vec![fb.id]);

    // Legacy model-less query on ambiguous multi-model store -> explicit lexical fallback, zero vector guesses
    let out_ambig = store1
        .search_records_hybrid_detailed(
            "Committed alpha",
            Some(&vec_hot),
            None,
            Some("semantic"),
            Some("vec_exact"),
            None,
            10,
        )
        .unwrap();
    assert_eq!(out_ambig.vector_status, VectorSearchStatus::LexicalFallback);
    assert!(
        out_ambig
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("ambiguous_unverified_query_model_multiple_spaces")
    );
    assert!(out_ambig.hits.iter().any(|h| h["id"] == fa.id));

    // Index lag: query with model-c-384 (not yet indexed) -> explicit lexical fallback, committed text preserved
    let out_lag = store1
        .search_records_hybrid_detailed(
            "Committed beta",
            Some(&vec_hot),
            Some("model-c-384"),
            Some("semantic"),
            Some("vec_exact"),
            None,
            10,
        )
        .unwrap();
    assert_eq!(out_lag.vector_status, VectorSearchStatus::LexicalFallback);
    assert!(
        out_lag
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("no_compatible_vectors_for_model:model-c-384")
    );
    assert!(out_lag.hits.iter().any(|h| h["id"] == fb.id));

    // --- 2. RAM ANN isolation (>= 512 vectors per model) ---
    let tmp2 = tempfile::tempdir().unwrap();
    let store2 = MemoryStore::open(tmp2.path()).unwrap();
    let ep2 = store2
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "vec_ram".into(),
            title: "RAM ANN".into(),
            content: "RAM ANN space isolation.".into(),
            source: "test".into(),
        })
        .unwrap();
    let ram_a = store2
        .add_fact(&NewFact {
            episode_id: ep2.id,
            statement: "RAM target alpha".into(),
            ..Default::default()
        })
        .unwrap();
    let ep2_b = store2
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "vec_ram".into(),
            title: "RAM ANN B".into(),
            content: "RAM ANN model B space.".into(),
            source: "test".into(),
        })
        .unwrap();
    let ram_b = store2
        .add_fact(&NewFact {
            episode_id: ep2_b.id,
            statement: "RAM target beta".into(),
            ..Default::default()
        })
        .unwrap();
    let mut batch_vecs: Vec<(&str, i64, &str, Vec<f32>)> = Vec::new();
    batch_vecs.push(("fact", ram_a.id, "model-a-384", vec_hot.clone()));
    batch_vecs.push(("fact", ram_b.id, "model-b-384", vec_hot.clone()));
    for i in 0..520 {
        let f_a = store2
            .add_fact(&NewFact {
                episode_id: ep2.id,
                statement: format!("RAM filler A {i}"),
                ..Default::default()
            })
            .unwrap();
        let f_b = store2
            .add_fact(&NewFact {
                episode_id: ep2_b.id,
                statement: format!("RAM filler B {i}"),
                ..Default::default()
            })
            .unwrap();
        batch_vecs.push(("fact", f_a.id, "model-a-384", vec_filler.clone()));
        batch_vecs.push(("fact", f_b.id, "model-b-384", vec_filler.clone()));
    }
    let refs: Vec<(&str, i64, &str, &[f32])> = batch_vecs
        .iter()
        .map(|(t, id, m, v)| (*t, *id, *m, v.as_slice()))
        .collect();
    store2.set_vectors_batch(&refs).unwrap();

    let ram_out_a = store2
        .search_records_hybrid_detailed(
            "nomatchtokenxyz",
            Some(&vec_hot),
            Some("model-a-384"),
            Some("semantic"),
            Some("vec_ram"),
            None,
            5,
        )
        .unwrap();
    assert_eq!(ram_out_a.vector_status, VectorSearchStatus::RamAnn);
    let ram_ids_a: Vec<i64> = ram_out_a.hits.iter().map(|h| h["id"].as_i64().unwrap()).collect();
    assert!(ram_ids_a.contains(&ram_a.id));
    assert!(!ram_ids_a.contains(&ram_b.id), "RAM ANN leaked cross-model vector");

    // Direct AnnIndex space guard
    let mut idx = AnnIndex::new(dim, "model-a-384".into());
    idx.upsert((1, 1), &vec_hot);
    assert!(idx.search_candidates_for_space("model-a-384", &vec_hot, 5, 10).is_ok());
    assert!(idx.search_candidates_for_space("model-b-384", &vec_hot, 5, 10).is_err());

    // --- 3. Disk ANN + Delta + Model Switch Safety ---
    let tmp3 = tempfile::tempdir().unwrap();
    let store3 = MemoryStore::open(tmp3.path()).unwrap();
    let ep3 = store3
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "vec_disk".into(),
            title: "Disk ANN".into(),
            content: "Disk ANN space isolation.".into(),
            source: "test".into(),
        })
        .unwrap();
    let d_a1 = store3
        .add_fact(&NewFact {
            episode_id: ep3.id,
            statement: "Disk segment alpha".into(),
            ..Default::default()
        })
        .unwrap();
    store3.set_vector("fact", d_a1.id, "model-a-384", &vec_hot).unwrap();
    let rep_a = store3.compact_disk_ann("model-a-384").unwrap();
    assert_eq!(rep_a.vectors_compacted, 1);

    // Add a live delta vector for model-a-384 AND a competing vector for model-b-384
    let d_a2 = store3
        .add_fact(&NewFact {
            episode_id: ep3.id,
            statement: "Disk delta alpha".into(),
            ..Default::default()
        })
        .unwrap();
    let ep3_b = store3
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "vec_disk".into(),
            title: "Disk ANN B".into(),
            content: "Disk ANN model B space.".into(),
            source: "test".into(),
        })
        .unwrap();
    let d_b1 = store3
        .add_fact(&NewFact {
            episode_id: ep3_b.id,
            statement: "Disk competing beta".into(),
            ..Default::default()
        })
        .unwrap();
    store3.set_vector("fact", d_a2.id, "model-a-384", &vec_hot).unwrap();
    store3.set_vector("fact", d_b1.id, "model-b-384", &vec_hot).unwrap();

    // Compacting model-b-384 must NOT overwrite model-a-384's viable disk index
    let rep_b = store3.compact_disk_ann("model-b-384").unwrap();
    assert_eq!(rep_b.vectors_compacted, 1);
    assert_eq!(store3.disk_ann_status().segment_count, 2);

    // Query model-a-384 -> uses DiskAnn, returns d_a1 and d_a2, ZERO d_b1
    let disk_out_a = store3
        .search_records_hybrid_detailed(
            "nomatchtokenxyz",
            Some(&vec_hot),
            Some("model-a-384"),
            Some("semantic"),
            Some("vec_disk"),
            None,
            2,
        )
        .unwrap();
    assert_eq!(disk_out_a.vector_status, VectorSearchStatus::DiskAnn);
    let disk_ids_a: Vec<i64> = disk_out_a.hits.iter().map(|h| h["id"].as_i64().unwrap()).collect();
    assert!(disk_ids_a.contains(&d_a1.id));
    assert!(disk_ids_a.contains(&d_a2.id));
    assert!(!disk_ids_a.contains(&d_b1.id), "Disk ANN leaked cross-model vector");

    // Direct DiskSegmentStore space guard
    let seg_path = tmp3.path().join("direct.tseg");
    let mut builder = DiskSegmentBuilder::new(DiskSegmentBuildConfig::new(dim)).unwrap();
    builder.push(1, &vec_hot).unwrap();
    builder.finish(&seg_path).unwrap();
    let mut dstore = DiskSegmentStore::new(16 * 1024 * 1024);
    dstore.set_model("model-a-384").unwrap();
    assert!(dstore.upsert_delta_for_model("model-b-384", 2, &vec_hot, 1).is_err());
    assert!(dstore.search_with_params_for_model("model-b-384", &vec_hot, 5, DiskSearchParams::default()).is_err());

    // --- 4. Endpoint failure preserves committed text and lexical recall ---
    let mut fail_cfg = Config {
        state_root: tmp3.path().to_path_buf(),
        model: "model-a-384".into(),
        endpoints: vec!["http://127.0.0.1:1/v1/embeddings".into()],
        timeout_ms: 200,
        ..Config::default()
    };
    fail_cfg.endpoints = vec!["http://127.0.0.1:1/v1/embeddings".into()];
    let embedder = Embedder::new(&fail_cfg).unwrap();
    let unembedded = store3
        .add_fact_with_embedder(
            &NewFact {
                episode_id: ep3.id,
                statement: "ResilientCommittedToken survives embedding outage".into(),
                ..Default::default()
            },
            Some(&embedder),
            "model-a-384",
        )
        .unwrap();
    // embed_missing with unreachable endpoint returns 0 without failing or overwriting existing model-a vectors
    assert_eq!(store3.embed_missing(&embedder, "model-b-384").unwrap(), 0);
    // Querying lexically after failed query embedding still retrieves committed text
    let qvec = embedder.embed_query("ResilientCommittedToken", None).unwrap();
    assert!(qvec.is_none());
    let lex_hits = store3
        .search_records_hybrid_with_model(
            "ResilientCommittedToken",
            qvec.as_deref(),
            None,
            Some("semantic"),
            Some("vec_disk"),
            None,
            10,
        )
        .unwrap();
    assert!(lex_hits.iter().any(|h| h["id"] == unembedded.id));
}

#[test]
fn m2_http_full_stack_interval_supersession_and_conflict_rejection() {
    let tmp = tempfile::tempdir().unwrap();
    let vault = tmp.path().join("vault");
    let state = tmp.path().join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    let cfg_srv = Config {
        vault_root: vault,
        state_root: state,
        bind: addr,
        ..Config::default()
    };
    std::thread::spawn(move || {
        let _ = thaladex_memory::http::serve(cfg_srv);
    });

    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .unwrap();
    let base = format!("http://{addr}");

    // Wait for server readiness
    let mut ready = false;
    for _ in 0..40 {
        if client
            .get(format!("{base}/health"))
            .send()
            .is_ok_and(|r| r.status().is_success())
        {
            ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(ready, "HTTP server failed to start");

    let ep_resp: Value = client
        .post(format!("{base}/v1/memory/episodes"))
        .json(&json!({
            "layer": "semantic",
            "corpus": "http_m2",
            "title": "HTTP M2 test",
            "content": "Interval verification over HTTP.",
            "source": "http_test"
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let ep_id = ep_resp["id"].as_i64().unwrap();

    // Invalid interval rejected over HTTP (400)
    let bad_resp = client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ep_id,
            "statement": "AtlasHttp: status = inverted",
            "valid_from": "2026-01-20T00:00:00Z",
            "valid_until": "2026-01-10T00:00:00Z"
        }))
        .send()
        .unwrap();
    assert_eq!(bad_resp.status().as_u16(), 400);

    // Add old [Jan 1, Jan 20) and supersede on Jan 10
    let f1: Value = client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ep_id,
            "statement": "AtlasHttp: status = alpha",
            "valid_from": "2026-01-01T00:00:00Z",
            "valid_until": "2026-01-20T00:00:00Z"
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let f1_id = f1["id"].as_i64().unwrap();

    let f2: Value = client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ep_id,
            "statement": "AtlasHttp: status = beta",
            "valid_from": "2026-01-10T00:00:00Z",
            "supersedes_fact_id": f1_id
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let f2_id = f2["id"].as_i64().unwrap();

    // Second supersession of already-superseded f1 rejected over HTTP
    let conflict_resp = client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ep_id,
            "statement": "AtlasHttp: status = conflict",
            "valid_from": "2026-01-12T00:00:00Z",
            "supersedes_fact_id": f1_id
        }))
        .send()
        .unwrap();
    assert_eq!(conflict_resp.status().as_u16(), 400);

    // Verify exact boundary IDs via HTTP /v1/search
    let http_ids_at = |as_of: &str| -> Vec<i64> {
        let resp: Value = client
            .post(format!("{base}/v1/search"))
            .json(&json!({
                "query": "AtlasHttp",
                "layer": "semantic",
                "corpus": "http_m2",
                "as_of": as_of,
                "limit": 10
            }))
            .send()
            .unwrap()
            .json()
            .unwrap();
        let mut ids: Vec<i64> = resp["memory_records"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["record_type"] == "fact")
            .map(|v| v["id"].as_i64().unwrap())
            .collect();
        ids.sort();
        ids
    };

    assert_eq!(http_ids_at("2026-01-09T00:00:00Z"), vec![f1_id]);
    assert_eq!(http_ids_at("2026-01-10T00:00:00Z"), vec![f2_id]);
    assert_eq!(http_ids_at("2026-01-15T00:00:00Z"), vec![f2_id]);
    assert_eq!(http_ids_at("2026-01-20T00:00:00Z"), vec![f2_id]);
}
