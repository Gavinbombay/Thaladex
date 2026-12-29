//! Lever L1: clean supersession vs contradiction and history predecessor surfacing.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use tempfile::tempdir;
use thaladex_memory::{
    compiler::{self, CompileRequest, ItemProvenance, PackFormat, PackOptions},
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

fn seed_supersession_pair(
    store: &MemoryStore,
    corpus: &str,
    subject_token: &str,
) -> (thaladex_memory::memory::Fact, thaladex_memory::memory::Fact) {
    let ep_old = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: corpus.to_string(),
            title: format!("{subject_token} v1"),
            content: subject_token.to_string(),
            source: format!("{corpus}-old"),
        })
        .unwrap();
    let ep_new = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: corpus.to_string(),
            title: format!("{subject_token} v2"),
            content: subject_token.to_string(),
            source: format!("{corpus}-new"),
        })
        .unwrap();
    let old = store
        .add_fact(&NewFact {
            episode_id: ep_old.id,
            statement: format!("Relay endpoint for {subject_token} is AlphaSite"),
            valid_from: Some("2026-01-01T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();
    let new = store
        .add_fact(&NewFact {
            episode_id: ep_new.id,
            statement: format!("Relay endpoint for {subject_token} is BetaSite"),
            valid_from: Some("2026-03-01T00:00:00Z".to_string()),
            supersedes_fact_id: Some(old.id),
            ..Default::default()
        })
        .unwrap();
    (old, new)
}

#[test]
fn history_handover_query_keeps_all_six_facts_and_prefix_order() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let corpus = "handover_six";

    let (old_a, new_a) = seed_supersession_pair(&store, corpus, "RelayAlpha");
    let (old_b, new_b) = seed_supersession_pair(&store, corpus, "RelayBravo");

    let check_ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: corpus.to_string(),
            title: "Handover assurance".to_string(),
            content: "handover checks".to_string(),
            source: "handover-bank".to_string(),
        })
        .unwrap();
    let passive_a = store
        .add_fact(&NewFact {
            episode_id: check_ep.id,
            statement: "Morgan checked the RelayAlpha handover packet against the shipping manifest."
                .to_string(),
            valid_from: Some("2026-02-10T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();
    let passive_b = store
        .add_fact(&NewFact {
            episode_id: check_ep.id,
            statement: "Jordan checked the RelayBravo handover packet against the billing ledger."
                .to_string(),
            valid_from: Some("2026-02-11T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();
    index::build(&cfg).unwrap();

    let resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "handover details for RelayAlpha and RelayBravo: what each replaced, and who checked each item"
                .to_string(),
            layer: Some("project".to_string()),
            corpus: Some(corpus.to_string()),
            token_budget: 4096,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    let expected_ids: HashSet<String> = [
        old_a.id,
        new_a.id,
        old_b.id,
        new_b.id,
        passive_a.id,
        passive_b.id,
    ]
    .into_iter()
    .map(|id| format!("fact:{id}"))
    .collect();
    let sel_ids: HashSet<String> = resp.selected.iter().map(|s| s.id.clone()).collect();
    assert_eq!(
        sel_ids, expected_ids,
        "all six facts must survive MMR selection; missing: {:?}, extra: {:?}",
        expected_ids.difference(&sel_ids).collect::<Vec<_>>(),
        sel_ids.difference(&expected_ids).collect::<Vec<_>>()
    );

    assert!(!resp.completeness.contradictory);
    assert!(resp.completeness.has_superseded_history);
    assert!(resp.compiled_text.contains("[CURRENT, supersedes"));
    assert!(resp.compiled_text.contains("[SUPERSEDED by"));
    let cur_pos = resp.compiled_text.find("[CURRENT").unwrap_or(usize::MAX);
    let sup_pos = resp
        .compiled_text
        .find("[SUPERSEDED")
        .unwrap_or(usize::MAX);
    assert!(cur_pos < sup_pos, "CURRENT must precede SUPERSEDED");

    for line in resp.compiled_text.lines() {
        if line.contains("Morgan checked") || line.contains("Jordan checked") {
            assert!(
                !line.contains("[CURRENT")
                    && !line.contains("[SUPERSEDED"),
                "passive assurance line must have no supersession prefix: {line}"
            );
        }
    }
}

#[test]
fn clean_chain_not_contradictory_and_marks_current_before_superseded() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let (old, _new) = seed_supersession_pair(&store, "relay_chain", "Q08Relay");

    let bank_ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "relay_chain".to_string(),
            title: "Banking assurance".to_string(),
            content: "passive assurance".to_string(),
            source: "bank".to_string(),
        })
        .unwrap();
    let passive_a = store
        .add_fact(&NewFact {
            episode_id: bank_ep.id,
            statement: "The wrong exchange rate was used for my cash withdrawal".to_string(),
            valid_from: Some("2026-02-01T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();
    let passive_b = store
        .add_fact(&NewFact {
            episode_id: bank_ep.id,
            statement: "The wrong exchange rate was used when I purchased an item.".to_string(),
            valid_from: Some("2026-02-02T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(passive_b.supersedes_fact_id, None);
    index::build(&cfg).unwrap();

    let resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Q08Relay BetaSite relay what replaced previously".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("relay_chain".to_string()),
            token_budget: 2048,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(!resp.completeness.contradictory);
    assert!(resp.completeness.has_superseded_history);
    assert!(!resp.completeness.resolved_supersessions.is_empty());
    assert!(
        !resp
            .completeness
            .contradiction_reasons
            .contains(&"superseded_in_store".to_string())
    );
    assert!(resp.compiled_text.contains("[CURRENT, supersedes"));
    assert!(resp.compiled_text.contains("[SUPERSEDED by"));
    let cur_pos = resp.compiled_text.find("[CURRENT").unwrap_or(0);
    let sup_pos = resp
        .compiled_text
        .find("[SUPERSEDED")
        .unwrap_or(usize::MAX);
    assert!(cur_pos < sup_pos, "CURRENT must precede SUPERSEDED");

    let passive_a_after = store
        .list_facts(Some("project"), Some("relay_chain"), None, None, 20)
        .unwrap();
    let passive_rows: Vec<_> = passive_a_after
        .iter()
        .filter(|f| f.id == passive_a.id || f.id == passive_b.id)
        .collect();
    assert_eq!(passive_rows.len(), 2);
    assert!(passive_rows.iter().all(|f| f.status == "active"));
    assert!(passive_rows.iter().all(|f| f.supersedes_fact_id.is_none()));
    assert!(resp.compiled_text.contains("AlphaSite"));
    let old_after = store
        .list_facts_with_options(Some("project"), Some("relay_chain"), None, None, true, 20)
        .unwrap()
        .into_iter()
        .find(|f| f.id == old.id)
        .expect("superseded predecessor row");
    assert_eq!(old_after.status, "superseded");
}

#[test]
fn history_query_pulls_non_withdrawn_predecessor() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let (old, new) = seed_supersession_pair(&store, "hist_pull", "HistToken");
    index::build(&cfg).unwrap();

    let resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "HistToken BetaSite relay previous endpoint value".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("hist_pull".to_string()),
            token_budget: 1024,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    let ids: Vec<String> = resp.selected.iter().map(|s| s.id.clone()).collect();
    assert!(
        ids.contains(&format!("fact:{}", new.id)),
        "active successor must remain selected: {ids:?}"
    );
    assert!(
        ids.contains(&format!("fact:{}", old.id)),
        "history query must pull superseded predecessor: {ids:?}"
    );
}

#[test]
fn withdrawn_predecessor_never_surfaces_on_history_query() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let (old, new) = seed_supersession_pair(&store, "withdrawn_hist", "WithdrawRelay");
    store
        .withdraw_source_scoped(
            Some("withdrawn_hist-old"),
            None,
            None,
            Some("test withdrawal"),
            Some("project"),
            Some("withdrawn_hist"),
        )
        .unwrap();
    index::build(&cfg).unwrap();

    let resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "What did WithdrawRelay replace before?".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("withdrawn_hist".to_string()),
            token_budget: 1024,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(
        !resp
            .selected
            .iter()
            .any(|s| s.id == format!("fact:{}", old.id)),
        "withdrawn predecessor must never be selected"
    );
    assert!(!resp.compiled_text.contains("AlphaSite"));
    assert!(
        resp
            .selected
            .iter()
            .any(|s| s.id == format!("fact:{}", new.id))
    );
}

#[test]
fn unresolved_conflicting_active_facts_remain_contradictory() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep_a = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "conflict_l1".to_string(),
            title: "A".to_string(),
            content: "Widget torque".to_string(),
            source: "a".to_string(),
        })
        .unwrap();
    let ep_b = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "conflict_l1".to_string(),
            title: "B".to_string(),
            content: "Widget torque".to_string(),
            source: "b".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_a.id,
            statement: "Widget torque limit is 12 newton meters".to_string(),
            valid_from: Some("2026-04-01T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_b.id,
            statement: "Widget torque limit is 30 newton meters".to_string(),
            valid_from: Some("2026-04-01T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();
    index::build(&cfg).unwrap();

    let resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Widget torque limit".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("conflict_l1".to_string()),
            token_budget: 512,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(resp.completeness.contradictory);
    assert_eq!(resp.completeness.completeness_status, "contradictory");
}

#[test]
fn pack_without_superseded_facts_matches_legacy_compiled_text() {
    use std::collections::HashMap;
    use thaladex_memory::compiler::{CandidateItem, compile_candidates_with_options};

    let cands = vec![CandidateItem {
        id: "fact:9".into(),
        kind: "fact".into(),
        citation: "episode:9#fact:9".into(),
        text: "Standalone note without revision links.".into(),
        raw_score: 0.9,
        source_group: "fact",
        pinned: false,
        superseded: false,
    }];
    let opts = PackOptions {
        provenance: HashMap::new(),
        ..PackOptions::default()
    };
    let legacy = compile_candidates_with_options(
        "standalone note",
        cands.clone(),
        400,
        0.0,
        PackFormat::Compact,
        &opts,
    );
    assert!(!legacy.compiled_text.contains("[CURRENT"));
    assert!(!legacy.compiled_text.contains("[SUPERSEDED"));
    assert!(!legacy.completeness.has_superseded_history);
    assert!(legacy.completeness.resolved_supersessions.is_empty());

    let mut prov = HashMap::new();
    prov.insert(
        "fact:9".into(),
        ItemProvenance {
            fact_id: Some(9),
            layer: Some("project".into()),
            corpus: Some("plain".into()),
            ..ItemProvenance::default()
        },
    );
    let with_prov = compile_candidates_with_options(
        "standalone note",
        cands,
        400,
        0.0,
        PackFormat::Compact,
        &PackOptions {
            provenance: prov,
            ..PackOptions::default()
        },
    );
    assert_eq!(legacy.compiled_text, with_prov.compiled_text);
}