//! OPP-20 Evidence Eligibility Verification tests.
//!
//! Covers mixed positive/negative fixtures across all six qualifying dimensions:
//! 1. Qualifying outcome vs negated outcome (poker hands reaching showdown vs pre-flop/uncontested
//!    fold hands with `does not show` / `did not show`, reproducing `4ac7eaf6` Hand `#2542365777`).
//! 2. Paid/completed expenses vs estimated/quoted/cancelled expenses + honest shortfall.
//! 3. Confirmed/attended events vs proposed/tentative/cancelled events + bipolar comparison guard (`68c05823`).
//! 4. Purchased/owned products vs considered/wishlisted products + modal backstory guard (`0f6567b7`, `33f9d648`).
//! 5. User-authored preferences/statements vs assistant suggestions via zero-migration
//!    `episodes.role` (`facts.episode_id -> episodes.id`) + assistant-seeking safety control.
//! 6. Current/active knowledge vs explicitly deprecated/superseded records + transition preservation.

use std::fs;
use std::path::Path;
use serde_json::json;
use tempfile::tempdir;

use thaladex_memory::{
    compiler::{self, CompileRequest, PackFormat},
    config::Config,
    eligibility::QueryEligibilitySpec,
    memory::{BatchIngestRequest, MemoryStore, NewEpisode, NewFact},
};

#[test]
fn illustrative_outcomes_generalize_across_domains_and_word_boundaries() {
    for (query, term) in [
        ("Pick an illustrative showdown hand.", "showdown"),
        ("Pick an illustrative settlement.", "settlement"),
        ("Pick an illustrative trial.", "trial"),
        ("Pick an arbitration example.", "arbitration"),
        ("Pick a settlement case.", "settlement"),
    ] {
        let outcome = QueryEligibilitySpec::from_query(query, false).outcome.unwrap();
        assert_eq!(outcome.canonical_term, term, "{query}");
        assert!(outcome.expect_affirmative, "{query}");
    }
    for query in [
        "Pick a nonillustrative settlement.",
        "Pick an illustrative settlement_extra.",
        "Pick an arbitration examples.",
        "Pick a pre-arbitration example.",
    ] {
        assert!(QueryEligibilitySpec::from_query(query, false).outcome.is_none(), "{query}");
    }
}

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
fn poker_showdown_excludes_fold_hands_and_preserves_stitched_showdown_with_honest_shortfall() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "clb_poker".to_string(),
            title: "Poker Session History".to_string(),
            content: "Holdem 6-max hand history log".to_string(),
            source: "poker-log".to_string(),
        })
        .unwrap();

    // Qualifying showdown hand #1 (split across Chunk 1/4 and Chunk 2/4 like fact:840+841 in 4ac7eaf6)
    let f_sd1_a = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "[Chunk 1/4] Hand #2542362441 - Holdem (No Limit) - $0.05/$0.10\n*** HOLE CARDS ***\nDealt to Hero_Player [3h 3s]\nHero_Player calls $0.10\n*** SHOW DOWN ***\nHero_Player shows [3h".to_string(),
            ..Default::default()
        })
        .unwrap();
    let _f_sd1_b = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "[Chunk 2/4] Hero_Player shows [3h 3s] (two pair, Tens and Threes)\nPlayer_19 showed [Qd Js] and won $3.78 with two pair, Queens and Tens".to_string(),
            ..Default::default()
        })
        .unwrap();

    // Disqualifying uncontested fold hand (exact structure of Hand #2542365777 fact:846)
    let f_fold_846 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "[Chunk 3/4] Hand #2542365777 - Holdem (No Limit) - $0.05/$0.10\n*** HOLE CARDS ***\nDealt to Hero_Player [Qc Ad]\nHero_Player raises $0.25 to $0.25\nPlayer_16 folds\nPlayer_19 folds\nPlayer_15 folds\nUncalled bet ($0.15) returned to Hero_Player\nHero_Player does not show\n*** SUMMARY ***\nTotal pot $0.25\nSeat 2: Hero_Player did not show and won $0.25".to_string(),
            ..Default::default()
        })
        .unwrap();

    // Qualifying complete showdown hand #2
    let f_sd2 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "[Chunk 4/4] Hand #2535200281 - Holdem (No Limit) - $0.05/$0.10\n*** HOLE CARDS ***\nDealt to Hero_Player [Jh Jc]\n*** SHOW DOWN ***\nSeat 2: Hero_Player showed [Jh Jc] and won $4.20 with three of a kind, Jacks".to_string(),
            ..Default::default()
        })
        .unwrap();

    let query = "ok, from those hands that went to showdown, could you tell me one thing I did well and one thing I can improve? Reference specific hands in your analysis. Additionally, for the area I can improve, pick one illustrative showdown hand and tell me what I should have done differently.";

    let resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: query.to_string(),
            layer: Some("project".to_string()),
            corpus: Some("clb_poker".to_string()),
            token_budget: 2048,
            pack_format: PackFormat::Markdown,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(resp.compiled_text.contains("Hand #2542362441"));
    assert!(resp.compiled_text.contains("Hand #2535200281"));
    assert!(
        !resp.compiled_text.contains("Hand #2542365777"),
        "uncontested fold hand #2542365777 must not be selected as a showdown example:\n{}",
        resp.compiled_text
    );
    assert!(
        resp.dropped
            .iter()
            .any(|d| d.id == format!("fact:{}", f_fold_846.id) && d.why_dropped == "ineligible_condition"),
        "expected fact:846 equivalent to drop with ineligible_condition, got: {:?}",
        resp.dropped
    );

    // Honest shortfall proof: delete Hand #2535200281 so only ONE qualifying showdown hand
    // remains alongside the fold hand under an ample 2048-token budget.
    assert!(store.delete_fact(f_sd2.id).unwrap());
    let shortfall_1 = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: query.to_string(),
            layer: Some("project".to_string()),
            corpus: Some("clb_poker".to_string()),
            token_budget: 2048,
            pack_format: PackFormat::Markdown,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !shortfall_1.selected.is_empty() && shortfall_1.selected.len() <= 2,
        "must return only chunks of the 1 qualifying hand rather than padding with fold hand: {:?}",
        shortfall_1.selected
    );
    assert!(
        shortfall_1
            .selected
            .iter()
            .all(|s| s.id == format!("fact:{}", f_sd1_a.id) || s.id == format!("fact:{}", _f_sd1_b.id)),
        "unexpected non-qualifying item selected: {:?}",
        shortfall_1.selected
    );
    assert!(shortfall_1.tokens_used < 200, "honest shortfall must leave spare budget unused");
    assert!(!shortfall_1.compiled_text.contains("Hand #2542365777"));

    // Remove the remaining showdown chunks too -> 0 qualifying records -> empty honest shortfall.
    assert!(store.delete_fact(f_sd1_a.id).unwrap());
    assert!(store.delete_fact(_f_sd1_b.id).unwrap());
    let shortfall_0 = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: query.to_string(),
            layer: Some("project".to_string()),
            corpus: Some("clb_poker".to_string()),
            token_budget: 2048,
            pack_format: PackFormat::Markdown,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(shortfall_0.selected.is_empty());
    assert_eq!(
        shortfall_0.why_empty.as_deref(),
        Some("no_eligible_candidates")
    );
}

#[test]
fn paid_vs_estimated_expenses_and_honest_shortfall() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "finance".to_string(),
            title: "Q1 Vendor Ledger".to_string(),
            content: "Vendor invoices and cost estimates".to_string(),
            source: "ledger-q1".to_string(),
        })
        .unwrap();

    let f_paid1 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Invoice INV-101 for cloud hosting: paid $420.00 on 2026-02-10 (receipt confirmed)."
                .to_string(),
            ..Default::default()
        })
        .unwrap();
    let f_paid2 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Invoice INV-102 for TLS certificates: paid $95.00 on 2026-02-18 (settled)."
                .to_string(),
            ..Default::default()
        })
        .unwrap();
    let f_est = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Invoice INV-103 for GPU rack upgrade: rough estimate only at $1,800.00 (unpaid draft quote)."
                .to_string(),
            ..Default::default()
        })
        .unwrap();
    let f_cancel = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Invoice INV-104 for backup tape library: cancelled order for $650.00, never paid."
                .to_string(),
            ..Default::default()
        })
        .unwrap();

    let resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "List two paid invoices from the Q1 vendor ledger.".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("finance".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    let sel_ids: Vec<&str> = resp.selected.iter().map(|s| s.id.as_str()).collect();
    assert!(sel_ids.contains(&format!("fact:{}", f_paid1.id).as_str()));
    assert!(sel_ids.contains(&format!("fact:{}", f_paid2.id).as_str()));
    assert!(!sel_ids.contains(&format!("fact:{}", f_est.id).as_str()));
    assert!(!sel_ids.contains(&format!("fact:{}", f_cancel.id).as_str()));

    // Remove one paid invoice -> honest shortfall returns 1 item instead of substituting INV-103/104.
    assert!(store.delete_fact(f_paid2.id).unwrap());
    let shortfall = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "List two paid invoices from the Q1 vendor ledger.".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("finance".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(shortfall.selected.len(), 1);
    assert_eq!(shortfall.selected[0].id, format!("fact:{}", f_paid1.id));
}

#[test]
fn confirmed_vs_proposed_events_and_bipolar_comparative_guard() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "calendar".to_string(),
            title: "Team Schedule".to_string(),
            content: "Sprint events and meetings".to_string(),
            source: "cal-1".to_string(),
        })
        .unwrap();

    let f_att = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Architecture design review on March 4: confirmed and attended by the whole team."
                .to_string(),
            ..Default::default()
        })
        .unwrap();
    let f_prop = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Offsite summit in April: tentative hold only, proposed meeting pending confirmation."
                .to_string(),
            ..Default::default()
        })
        .unwrap();
    let f_can = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Friday vendor demo on March 6: cancelled meeting, fell through and did not happen."
                .to_string(),
            ..Default::default()
        })
        .unwrap();

    // Unipolar query asking only for meetings attended -> excludes tentative and cancelled.
    let uni = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Which meetings did I attend in March and April?".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("calendar".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(uni.selected.len(), 1);
    assert_eq!(uni.selected[0].id, format!("fact:{}", f_att.id));

    // Bipolar comparative query (68c05823 guard): asks BOTH which events happened AND which failed!
    let bi = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Which events actually happened and which ones failed in our schedule?"
                .to_string(),
            layer: Some("project".to_string()),
            corpus: Some("calendar".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    let bi_ids: Vec<String> = bi.selected.iter().map(|s| s.id.clone()).collect();
    assert!(bi_ids.contains(&format!("fact:{}", f_att.id)));
    assert!(bi_ids.contains(&format!("fact:{}", f_can.id)));
    assert!(bi_ids.contains(&format!("fact:{}", f_prop.id)));
}

#[test]
fn purchased_vs_considered_products_and_narrative_backstory_guards() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "shopping".to_string(),
            title: "Cycling Gear".to_string(),
            content: "Cycling purchases and research".to_string(),
            source: "gear-1".to_string(),
        })
        .unwrap();

    let f_bought = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "I bought a Bell Zephyr cycling helmet from the downtown bike shop for $120."
                .to_string(),
            ..Default::default()
        })
        .unwrap();
    let _f_considered = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "I have been thinking about getting a Saris Bones 2-Bike Trunk Rack, which I am going to order next week."
                .to_string(),
            ..Default::default()
        })
        .unwrap();

    let purchased = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "What cycling products did I buy?".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("shopping".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(purchased.selected.len(), 1);
    assert_eq!(purchased.selected[0].id, format!("fact:{}", f_bought.id));
    assert!(!purchased.compiled_text.contains("Saris Bones"));

    // Narrative backstory guard (33f9d648 & 0f6567b7): declarative "I canceled my subscription."
    // or modal "might have purchased" must NOT activate eligibility filtering!
    let backstory_query = "I follow cycling blogs closely. I even canceled my magazine subscription last winter. Given the gear I might have purchased or researched for my road trip, summarize my cycling gear notes.";
    let unfiltered = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: backstory_query.to_string(),
            layer: Some("project".to_string()),
            corpus: Some("shopping".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(unfiltered.selected.len(), 2);
    assert!(
        !unfiltered
            .dropped
            .iter()
            .any(|d| d.why_dropped == "ineligible_condition")
    );
}

#[test]
fn user_role_vs_assistant_suggestion_via_zero_migration_episodes_role() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Ingest via batch API setting zero-migration `episodes.role` ("user" vs "assistant")
    let batch: BatchIngestRequest = serde_json::from_value(json!({
        "episodes": [
            {
                "layer": "episodic",
                "corpus": "prefs",
                "title": "Turn 1 User",
                "content": "I prefer dark roast espresso and oat milk lattes in the morning.",
                "source": "chat-1",
                "role": "user",
                "facts": [
                    {"statement": "Coffee preference: I prefer dark roast espresso and oat milk lattes in the morning."}
                ]
            },
            {
                "layer": "episodic",
                "corpus": "prefs",
                "title": "Turn 2 Assistant",
                "content": "Here are some recommendations for coffee: I suggest trying light roast Ethiopian pour-over or matcha green tea!",
                "source": "chat-1",
                "role": "assistant",
                "facts": [
                    {"statement": "Here are some recommendations for coffee: I suggest trying light roast Ethiopian pour-over or matcha green tea!"}
                ]
            }
        ]
    }))
    .unwrap();
    store.ingest_batch(&batch, None, "none").unwrap();

    // 1. User-preference query selects only user-role fact and drops assistant suggestion with ineligible_role.
    let user_pref = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "What are my preferences for morning coffee?".to_string(),
            layer: Some("episodic".to_string()),
            corpus: Some("prefs".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(user_pref.compiled_text.contains("dark roast espresso"));
    assert!(
        !user_pref.compiled_text.contains("Ethiopian pour-over"),
        "assistant suggestion leaked as user preference:\n{}",
        user_pref.compiled_text
    );
    assert!(
        user_pref
            .dropped
            .iter()
            .any(|d| d.why_dropped == "ineligible_role")
    );

    // 2. Assistant-seeking query ("What did you recommend for coffee?") MUST preserve assistant response!
    let asst_q = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "What coffee options did you recommend to me?".to_string(),
            layer: Some("episodic".to_string()),
            corpus: Some("prefs".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        asst_q.compiled_text.contains("Ethiopian pour-over"),
        "assistant-seeking query must keep assistant recommendation:\n{}",
        asst_q.compiled_text
    );

    // 3. Honest shortfall when user record is withdrawn, leaving only assistant suggestion.
    let facts = store
        .list_facts(Some("episodic"), Some("prefs"), None, None, 10)
        .unwrap();
    for f in &facts {
        if f.statement.contains("dark roast espresso") {
            store.delete_fact(f.id).unwrap();
        }
    }
    // Also remove user episode if present
    store
        .connection()
        .execute("DELETE FROM episodes WHERE role = 'user'", [])
        .unwrap();

    let shortfall = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "What preferences did I state for morning coffee?".to_string(),
            layer: Some("episodic".to_string()),
            corpus: Some("prefs".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        shortfall.selected.is_empty(),
        "must report honest shortfall rather than attributing assistant suggestion to user: {:?}",
        shortfall.selected
    );
    assert_eq!(
        shortfall.why_empty.as_deref(),
        Some("no_eligible_candidates")
    );
}

#[test]
fn current_vs_deprecated_knowledge_preserves_transition_turns() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "infra".to_string(),
            title: "Ingress Routing".to_string(),
            content: "Ingress controller history".to_string(),
            source: "infra-1".to_string(),
        })
        .unwrap();

    let f_dep = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "[DEPRECATED] Legacy Envoy proxy on port 8443 has been decommissioned and is no longer active."
                .to_string(),
            ..Default::default()
        })
        .unwrap();
    let f_cur = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Ingress routing was previously on Envoy, and has now switched to Beacon TLS edge on port 443."
                .to_string(),
            ..Default::default()
        })
        .unwrap();

    let cur_resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "What is our current active ingress routing proxy?".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("infra".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(cur_resp.selected.len(), 1);
    assert_eq!(cur_resp.selected[0].id, format!("fact:{}", f_cur.id));
    assert!(
        cur_resp
            .dropped
            .iter()
            .any(|d| d.id == format!("fact:{}", f_dep.id) && d.why_dropped == "superseded")
    );
}
