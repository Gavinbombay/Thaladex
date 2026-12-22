//! Owner B (Multi-hop / Breadth) tests for decoupled scored neighbor expansion
//! and post-selection same-episode adjacency coalescing.

use std::fs;
use tempfile::TempDir;
use thaladex_memory::{
    compiler::{CompileRequest, NEIGHBOR_CONTEXT_SCORE_FACTOR, PackFormat, compile_context},
    config::Config,
    memory::{MemoryStore, NewEpisode, NewFact},
};

fn test_config(dir: &TempDir) -> Config {
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        rerank_endpoint: None,
        llm_endpoint: None,
        ..Config::default()
    }
}

fn mem_req(query: &str, corpus: &str, token_budget: usize, max_candidates: usize) -> CompileRequest {
    CompileRequest {
        query: query.into(),
        corpus: Some(corpus.into()),
        layer: Some("project".into()),
        token_budget,
        max_candidates,
        diversity_lambda: 0.78,
        episode_decay: Some(0.88),
        min_score_ratio: Some(0.0),
        min_items: Some(1),
        pack_format: PackFormat::Markdown,
        include_core_blocks: false,
        include_vault: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        expand_neighbors: true,
        ..CompileRequest::default()
    }
}

#[test]
fn decoupled_neighbors_preserve_secondary_episode_under_tight_budget() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Episode 1: strong primary hit flanked by verbose irrelevant chatter turns.
    let ep1 = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "mh_breadth".into(),
            title: "Session 1".into(),
            content: "Harbor log session one.".into(),
            source: "test".into(),
        })
        .unwrap();
    let verbose_prev = "Weather preamble: overcast sky, drizzle along the outer seawall, gull flocks circling the empty docks, gulls squawking near warehouses, cargo barges idling quietly by buoy twelve before sunrise arrival checks and coffee breaks.";
    let primary_1 = "Harbor vessel Northwind docked at pier four for ballast maintenance.";
    let verbose_next = "Closing banter: everyone appreciated the sandwiches brought from the bakery down the street, chatted about weekend errands, mentioned borrowing a raincoat, and agreed to reconvene after afternoon traffic clears.";
    store
        .add_fact(&NewFact {
            episode_id: ep1.id,
            statement: verbose_prev.into(),
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            status: "active".into(),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep1.id,
            statement: primary_1.into(),
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            status: "active".into(),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep1.id,
            statement: verbose_next.into(),
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            status: "active".into(),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    // Episode 2: independent primary hit answering the same multi-hop question.
    let ep2 = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "mh_breadth".into(),
            title: "Session 2".into(),
            content: "Harbor log session two.".into(),
            source: "test".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep2.id,
            statement: "Harbor vessel Solaris docked at pier nine for sonar calibration.".into(),
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            status: "active".into(),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();
    drop(store);

    // Tight budget fits both primary hits (~35 tok total) easily, but NOT the verbose chatter.
    let resp = compile_context(
        &cfg,
        &mem_req("Which harbor vessels docked?", "mh_breadth", 64, 10),
    )
    .unwrap();
    assert!(
        resp.compiled_text.contains("Northwind"),
        "primary ep1 hit must survive: {}",
        resp.compiled_text
    );
    assert!(
        resp.compiled_text.contains("Solaris"),
        "secondary ep2 hit must NOT be starved by ep1 verbose neighbor chatter: {}",
        resp.compiled_text
    );
    assert!(
        !resp.compiled_text.contains("sandwiches"),
        "verbose closing chatter must not crowd tight budget: {}",
        resp.compiled_text
    );
}

#[test]
fn low_scoring_in_pool_reply_stays_monotonic_and_coalesces_with_anchor() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "mh_mono".into(),
            title: "Calibration chat".into(),
            content: "Calibration exchange.".into(),
            source: "test".into(),
        })
        .unwrap();
    let f_q = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Alice: How long has the observatory telescope been operating?".into(),
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            status: "active".into(),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();
    let f_a = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Bob: Nearly seven winters now.".into(),
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            status: "active".into(),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();
    // Seed 4 unrelated facts matching the query so f_a falls outside top-4 expand_targets
    // when max_candidates is wide (mirroring low-ranked in-pool replies in long dialogues).
    for i in 0..4 {
        let ep_d = store
            .add_episode(&NewEpisode {
                layer: "project".into(),
                corpus: "mh_mono".into(),
                title: format!("Distractor {i}"),
                content: "Observatory schedule note.".into(),
                source: "test".into(),
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep_d.id,
                statement: format!("Observatory telescope maintenance note {i}."),
                confidence: 1.0,
                valid_from: None,
                valid_until: None,
                supersedes_fact_id: None,
                status: "active".into(),
                subject: None,
                predicate: None,
                object: None,
                aliases: vec![],
                auto_supersede: false,
            })
            .unwrap();
    }
    drop(store);

    // Narrow pool (reply absent from mem_hits) vs wide pool (reply can enter at low rank).
    let narrow = compile_context(
        &cfg,
        &mem_req("How long has the observatory telescope been operating?", "mh_mono", 256, 1),
    )
    .unwrap();
    let wide = compile_context(
        &cfg,
        &mem_req("How long has the observatory telescope been operating?", "mh_mono", 256, 20),
    )
    .unwrap();

    for (label, resp) in [("narrow", &narrow), ("wide", &wide)] {
        assert!(
            resp.compiled_text.contains("seven winters"),
            "{label} pack lost immediate reply: {}",
            resp.compiled_text
        );
        let anchor_item = resp
            .selected
            .iter()
            .find(|s| s.id == format!("fact:{}", f_q.id))
            .expect("anchor fact must be selected");
        assert!(
            anchor_item.text.contains("seven winters"),
            "{label} reply must coalesce onto anchor block"
        );
        assert!(
            resp.joined_refs
                .get(&format!("fact:{}", f_q.id))
                .is_some_and(|v| v.contains(&format!("fact:{}", f_a.id))),
            "{label} joined_refs must record coalesced reply"
        );
    }
    const { assert!(NEIGHBOR_CONTEXT_SCORE_FACTOR > 0.0 && NEIGHBOR_CONTEXT_SCORE_FACTOR < 1.0); }
}

#[test]
fn negative_control_unrelated_episodes_never_coalesce_and_superseded_stays_dropped() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Episode A: active fact about cedar kayak + superseded sibling.
    let ep_a = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "mh_neg".into(),
            title: "Workshop A".into(),
            content: "Workshop A log.".into(),
            source: "test".into(),
        })
        .unwrap();
    let f_a1 = store
        .add_fact(&NewFact {
            episode_id: ep_a.id,
            statement: "Elena repaired the cedar kayak hull on Friday.".into(),
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            status: "active".into(),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();
    let old = store
        .add_fact(&NewFact {
            episode_id: ep_a.id,
            statement: "Elena canceled the cedar kayak trip permanently.".into(),
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            status: "active".into(),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_a.id,
            statement: "Elena rescheduled the cedar kayak trip for Sunday.".into(),
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: Some(old.id),
            status: "active".into(),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();

    // Episode B: plausible unrelated fact with similar surface phrasing in a DIFFERENT episode.
    let ep_b = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "mh_neg".into(),
            title: "Workshop B".into(),
            content: "Workshop B log.".into(),
            source: "test".into(),
        })
        .unwrap();
    let f_b1 = store
        .add_fact(&NewFact {
            episode_id: ep_b.id,
            statement: "Marcus repaired the fiberglass canoe paddle on Friday.".into(),
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            status: "active".into(),
            subject: None,
            predicate: None,
            object: None,
            aliases: vec![],
            auto_supersede: false,
        })
        .unwrap();
    drop(store);

    let resp = compile_context(&cfg, &mem_req("cedar kayak repair Friday", "mh_neg", 1024, 10)).unwrap();
    assert!(resp.compiled_text.contains("cedar kayak hull"));
    assert!(
        !resp.compiled_text.contains("canceled the cedar kayak"),
        "superseded sibling must never be revived via neighbor scoring: {}",
        resp.compiled_text
    );
    let elena_item = resp
        .selected
        .iter()
        .find(|s| s.id == format!("fact:{}", f_a1.id))
        .unwrap();
    assert!(
        !elena_item.text.contains("Marcus"),
        "unrelated episode fact must NEVER coalesce into Elena\x27s block: {}",
        elena_item.text
    );
    assert!(
        !resp
            .joined_refs
            .get(&format!("fact:{}", f_a1.id))
            .is_some_and(|v| v.contains(&format!("fact:{}", f_b1.id))),
        "cross-episode unrelated fact must never appear in joined_refs"
    );

    // Independent expand_neighbors=false control stays completely uncoalesced.
    let mut no_exp = mem_req("cedar kayak repair Friday", "mh_neg", 1024, 10);
    no_exp.expand_neighbors = false;
    let plain = compile_context(&cfg, &no_exp).unwrap();
    assert!(plain.selected.iter().all(|s| !s.text.contains('\n')));
}
