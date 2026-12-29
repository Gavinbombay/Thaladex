#![forbid(unsafe_code)]

use std::fs;
use tempfile::tempdir;
use thaladex_memory::{
    compiler::{CompileRequest, compile_context},
    config::Config,
    index,
    memory::{BatchEpisodeInput, BatchIngestRequest, Fact, MemoryStore, NewEpisode, NewFact},
};

const T1: &str = "2026-01-01T00:00:00Z";
const T2: &str = "2026-02-01T00:00:00Z";
const T3: &str = "2026-03-01T00:00:00Z";

fn episode(store: &MemoryStore, layer: &str, corpus: &str, source: &str) -> i64 {
    store
        .add_episode(&NewEpisode {
            layer: layer.into(),
            corpus: corpus.into(),
            title: "State records".into(),
            content: "State observations from the service inventory.".into(),
            source: source.into(),
        })
        .unwrap()
        .id
}

fn fact_input(episode_id: i64, statement: &str, time: &str) -> NewFact {
    NewFact {
        episode_id,
        statement: statement.into(),
        valid_from: Some(time.into()),
        ..Default::default()
    }
}

fn fact(store: &MemoryStore, episode_id: i64, statement: &str, time: &str) -> Fact {
    let row = store
        .add_fact(&fact_input(episode_id, statement, time))
        .unwrap();
    assert_eq!(row.supersedes_fact_id, None);
    row
}

fn reload(store: &MemoryStore, id: i64) -> Fact {
    store
        .list_facts_with_options(None, None, None, None, true, 200)
        .unwrap()
        .into_iter()
        .find(|row| row.id == id)
        .unwrap_or_else(|| panic!("missing fact {id}"))
}

fn assert_independent(store: &MemoryStore, row: &Fact) {
    let row = reload(store, row.id);
    assert_eq!(row.status, "active", "{}", row.statement);
    assert_eq!(row.supersedes_fact_id, None, "{}", row.statement);
    assert_eq!(row.valid_until, None, "{}", row.statement);
}

fn assert_supersession(store: &MemoryStore, old: &Fact, new: &Fact) {
    let old = reload(store, old.id);
    let new = reload(store, new.id);
    assert_eq!(new.supersedes_fact_id, Some(old.id), "{}", new.statement);
    assert_eq!(new.status, "active");
    assert_eq!(old.status, "superseded");
    assert_eq!(old.valid_until.as_deref(), Some(new.valid_from.as_str()));
}

fn seed_feature_history(store: &MemoryStore) -> (Fact, Fact, Fact) {
    let old_ep = episode(store, "project", "feature-history", "inventory-initial");
    let new_ep = episode(store, "project", "feature-history", "inventory-update");
    let audit_ep = episode(store, "project", "feature-history", "inventory-audit");
    (
        fact(store, old_ep, "Feature alpha is disabled", T1),
        fact(store, new_ep, "Feature alpha is enabled", T2),
        fact(
            store,
            audit_ep,
            "Feature alpha was verified by AuditBot",
            T3,
        ),
    )
}

#[test]
fn consolidation_links_state_changes_and_preserves_passive_assurance() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let (old, new, audit) = seed_feature_history(&store);

    let preview = store.consolidate(None, None, false).unwrap();
    assert_eq!(preview["conflicts_detected"], 1);
    assert_eq!(preview["supersessions_applied"], 0);
    assert_independent(&store, &old);
    assert_independent(&store, &new);

    assert_eq!(
        store.consolidate(None, None, true).unwrap()["supersessions_applied"],
        1
    );
    assert_supersession(&store, &old, &new);
    assert_independent(&store, &audit);
    assert_eq!(
        store.consolidate(None, None, true).unwrap()["supersessions_applied"],
        0
    );

    for (instant, expected) in [("2026-01-31T23:59:59.999999999Z", old.id), (T2, new.id)] {
        let rows = store
            .list_facts(
                Some("project"),
                Some("feature-history"),
                None,
                Some(instant),
                20,
            )
            .unwrap();
        assert_eq!(
            rows.iter().map(|row| row.id).collect::<Vec<_>>(),
            [expected]
        );
    }
}

#[test]
fn consolidate_polarity_pairs_and_numeric_controls() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let ep = episode(&store, "project", "polarity", "inventory");
    let pairs: Vec<_> = [
        ("Relay arm is on", "Relay arm is off"),
        ("Bay hatch is open", "Bay hatch is closed"),
        ("Access review is required", "Access review is optional"),
        ("Freight panel is locked", "Freight panel is unlocked"),
        ("Health flag is true", "Health flag is false"),
        ("Spare channel is inactive", "Spare channel is active"),
        ("Guest signups are allowed", "Guest signups are denied"),
        ("Export worker is running", "Export worker is stopped"),
        (
            "Offline bundles are unavailable",
            "Offline bundles are available",
        ),
        ("Relay mesh is online", "Relay mesh is offline"),
        ("Relay port is 8080", "Relay port is 9443"),
        ("Export mode is incremental", "Export mode is full"),
    ]
    .into_iter()
    .map(|(old, new)| (fact(&store, ep, old, T1), fact(&store, ep, new, T2)))
    .collect();

    assert_eq!(
        store.consolidate(None, None, true).unwrap()["supersessions_applied"].as_u64(),
        Some(pairs.len() as u64)
    );
    for (old, new) in pairs {
        assert_supersession(&store, &old, &new);
    }
}

#[test]
fn passive_facts_cannot_replace_or_be_replaced_by_state_facts() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let ep = episode(&store, "project", "passive", "inventory");
    let explicit_audit = store
        .add_fact(&NewFact {
            subject: Some("Valve".into()),
            predicate: Some("port".into()),
            object: Some("Reviewers".into()),
            ..fact_input(ep, "Noted later, Valve port was audited by Reviewers", T2)
        })
        .unwrap();
    let rows = [
        fact(&store, ep, "Service beta is enabled", T1),
        fact(&store, ep, "Service beta was inspected by Ops", T2),
        fact(&store, ep, "Feature delta was checked by Reviewers", T1),
        fact(&store, ep, "Feature delta is disabled", T2),
        fact(&store, ep, "Valve port is 8080", T1),
        explicit_audit,
        fact(&store, ep, "Service beta is reviewed by Ops", T3),
        fact(&store, ep, "Service beta is disabled by Ops", T3),
    ];

    assert_eq!(
        store.consolidate(None, None, true).unwrap()["supersessions_applied"],
        0
    );
    for row in rows {
        assert_independent(&store, &row);
    }
}

#[test]
fn different_subjects_corpora_and_layers_preserve_both_facts() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let ep = episode(&store, "project", "north", "inventory");
    let other_corpus = episode(&store, "project", "south", "inventory");
    let other_layer = episode(&store, "semantic", "north", "inventory");
    let rows = [
        fact(&store, ep, "Channel alpha is enabled", T1),
        fact(&store, ep, "Channel beta is disabled", T2),
        fact(&store, other_corpus, "Channel alpha is disabled", T2),
        fact(&store, other_layer, "Channel alpha is disabled", T2),
    ];

    assert_eq!(
        store.consolidate(None, None, true).unwrap()["supersessions_applied"],
        0
    );
    for row in rows {
        assert_independent(&store, &row);
    }
}

#[test]
fn ambiguous_copula_values_remain_independent() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let ep = episode(&store, "project", "ambiguous", "inventory");
    let rows = [
        fact(&store, ep, "Feature alpha is enabled", T1),
        fact(&store, ep, "Feature alpha is not enabled", T2),
        fact(&store, ep, "Feature alpha is active", T2),
        fact(&store, ep, "Feature alpha is disabled or paused", T2),
        fact(&store, ep, "Feature alpha was disabled", T2),
        fact(&store, ep, "Feature alpha is disabled?", T2),
        fact(&store, ep, "Counter flag is true", T1),
        fact(&store, ep, "Counter flag is false", T1),
        fact(&store, ep, "Export status is enabled", T1),
        fact(&store, ep, "Export status is not enabled", T2),
        fact(&store, ep, "Control beam is wooden", T1),
        fact(&store, ep, "Control beam is horizontal", T2),
    ];

    assert_eq!(
        store.consolidate(None, None, true).unwrap()["supersessions_applied"],
        0
    );
    for row in rows {
        assert_independent(&store, &row);
    }
}

#[test]
fn auto_supersede_matches_full_subject_across_legacy_triple_splits() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let ep = episode(&store, "project", "legacy", "inventory");
    let old = fact(&store, ep, "Gateway delta feature is disabled", T1);
    // A longer entity alias changes the stored subject/predicate split for future facts.
    fact(&store, ep, "Gateway delta: port = 7070", T1);
    let new = store
        .add_fact(&NewFact {
            auto_supersede: true,
            ..fact_input(ep, "Gateway delta feature is enabled", T2)
        })
        .unwrap();

    assert_eq!(new.supersedes_fact_id, Some(old.id));
    assert_supersession(&store, &old, &new);
}

fn role_episode(store: &MemoryStore, role: &str) -> i64 {
    let result = store
        .ingest_batch(
            &BatchIngestRequest {
                episodes: vec![BatchEpisodeInput {
                    layer: "project".into(),
                    corpus: "roles".into(),
                    title: format!("{role} observation"),
                    content: format!("Inventory observation from the {role}."),
                    role: Some(role.into()),
                    ..Default::default()
                }],
                ..Default::default()
            },
            None,
            "",
        )
        .unwrap();
    result["episodes"][0]["id"].as_i64().unwrap()
}

#[test]
fn assistant_cannot_supersede_user_on_write_or_in_consolidation() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let user = role_episode(&store, "user");
    let assistant = role_episode(&store, "assistant");
    let user_old = fact(&store, user, "Relay alpha is on", T1);
    let assistant_new = store
        .add_fact(&NewFact {
            auto_supersede: true,
            ..fact_input(assistant, "Relay alpha is off", T2)
        })
        .unwrap();
    let assistant_old = fact(&store, assistant, "Relay beta is on", T1);
    let user_new = fact(&store, user, "Relay beta is off", T2);

    assert_eq!(
        store.consolidate(None, None, true).unwrap()["supersessions_applied"],
        1
    );
    assert_independent(&store, &user_old);
    assert_independent(&store, &assistant_new);
    assert_supersession(&store, &assistant_old, &user_new);
}

#[test]
fn withdrawn_facts_cannot_take_part_in_copula_supersession() {
    let dir = tempdir().unwrap();
    let store = MemoryStore::open(dir.path()).unwrap();
    let retained = episode(&store, "project", "withdrawal", "retained-inventory");
    let withdrawn = episode(&store, "project", "withdrawal", "withdrawn-inventory");
    let old = fact(&store, retained, "Relay alpha is on", T1);
    fact(&store, withdrawn, "Relay alpha is off", T2);
    fact(&store, withdrawn, "Relay beta is on", T1);
    store
        .withdraw_source_scoped(
            Some("withdrawn-inventory"),
            None,
            None,
            None,
            Some("project"),
            Some("withdrawal"),
        )
        .unwrap();
    let new = fact(&store, retained, "Relay beta is off", T2);

    assert_eq!(
        store.consolidate(None, None, true).unwrap()["supersessions_applied"],
        0
    );
    assert_independent(&store, &old);
    assert_independent(&store, &new);
    assert!(
        store
            .add_fact(&fact_input(withdrawn, "Relay beta is on", T3))
            .is_err()
    );
}

#[test]
fn compile_context_renders_clean_state_history() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        vault_root: dir.path().join("vault"),
        state_root: dir.path().join("state"),
        endpoints: Vec::new(),
        ..Default::default()
    };
    for path in [&cfg.vault_root, &cfg.state_root] {
        fs::create_dir_all(path).unwrap();
    }
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let (old, new, audit) = seed_feature_history(&store);
    store.consolidate(None, None, true).unwrap();
    index::build(&cfg).unwrap();

    let response = compile_context(
        &cfg,
        &CompileRequest {
            query: "Feature alpha current and previous state history and who verified it".into(),
            layer: Some("project".into()),
            corpus: Some("feature-history".into()),
            include_vault: false,
            token_budget: 2048,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!response.completeness.contradictory);
    assert!(response.completeness.has_superseded_history);
    assert!(
        response
            .completeness
            .resolved_supersessions
            .iter()
            .any(|link| { link.active_fact_id == new.id && link.superseded_fact_id == old.id })
    );
    let text = &response.compiled_text;
    let current = text
        .find(&format!("[CURRENT, supersedes {}]", old.citation))
        .unwrap();
    let previous = text
        .find(&format!("[SUPERSEDED by {}]", new.citation))
        .unwrap();
    assert!(current < previous);
    let assurance = text
        .lines()
        .find(|line| line.contains(&audit.statement))
        .unwrap();
    assert!(!assurance.contains("[CURRENT"));
    assert!(!assurance.contains("[SUPERSEDED"));
}
