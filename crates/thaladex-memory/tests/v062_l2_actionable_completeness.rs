//! Lever L2: actionable completeness recovery hints and cross-corpus scope exclusion.

use std::fs;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use serde_json::Value;
use tempfile::tempdir;

use thaladex_memory::{
    compiler::{CompileRequest, PackFormat, compile_context},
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
        compile_cache_entries: Some(0),
        ..Default::default()
    }
}

fn env_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn with_inline_notice_env<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _guard = env_lock().lock().unwrap();
    let prev = std::env::var("THALADEX_INCOMPLETE_INLINE_NOTICE").ok();
    // SAFETY: single-threaded env lock; restored before return.
    unsafe {
        if enabled {
            std::env::set_var("THALADEX_INCOMPLETE_INLINE_NOTICE", "1");
        } else {
            std::env::remove_var("THALADEX_INCOMPLETE_INLINE_NOTICE");
        }
    }
    let out = f();
    unsafe {
        match prev {
            Some(p) => std::env::set_var("THALADEX_INCOMPLETE_INLINE_NOTICE", p),
            None => std::env::remove_var("THALADEX_INCOMPLETE_INLINE_NOTICE"),
        }
    }
    out
}

fn serialized_no_foreign_leak(json_val: &Value, secret: &str) {
    let blob = json_val.to_string();
    assert!(
        !blob.contains(secret),
        "foreign-scope text leaked into response: {blob}"
    );
}

#[test]
fn cross_corpus_scope_exclusion_actionable_without_foreign_leaks() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let _pad = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "scope_pad".to_string(),
            title: "Parking logistics".to_string(),
            content: "Parking lot resurfacing scheduled for Tuesday.".to_string(),
            source: "pad-a".to_string(),
        })
        .unwrap();

    let ep_b = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "scope_truth".to_string(),
            title: "Relay service".to_string(),
            content: "Quasar relay calibration voltage 7.2 kV nominal for bay three.".to_string(),
            source: "truth-b".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_b.id,
            statement: "Quasar relay calibration voltage 7.2 kV nominal for bay three.".to_string(),
            ..Default::default()
        })
        .unwrap();

    const SECRET_B: &str = "7.2 kV nominal for bay three";

    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "Quasar relay calibration voltage".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("scope_pad".to_string()),
            token_budget: 1024,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(!resp.completeness.is_complete);
    assert_eq!(
        resp.completeness.completeness_status,
        "excluded_by_scope"
    );
    assert!(
        resp
            .completeness
            .exclusion_reasons
            .contains(&"excluded_by_scope".to_string())
    );
    assert_eq!(
        resp.completeness.recommended_action.as_deref(),
        Some("retry_broaden_scope")
    );
    assert!(resp.completeness.recovery_hint.is_some());
    assert!(
        !resp
            .completeness
            .other_matching_scopes
            .is_empty()
    );
    let top = &resp.completeness.other_matching_scopes[0];
    assert_eq!(top.corpus, "scope_truth");
    assert_eq!(top.layer, "project");
    assert!(top.match_count >= 1);

    serialized_no_foreign_leak(&serde_json::to_value(&resp.completeness).unwrap(), SECRET_B);

    with_inline_notice_env(false, || {
        assert!(
            !resp.compiled_text.contains(SECRET_B),
            "compiled_text leaked foreign scope"
        );
        assert!(!resp.compiled_text.contains("[INCOMPLETE_MEMORY:"));
    });
}

#[test]
fn withdrawn_foreign_scope_never_counted_in_other_matching_scopes() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let _pad = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "scope_pad".to_string(),
            title: "Neutral pad".to_string(),
            content: "Neutral padding content only.".to_string(),
            source: "pad-only".to_string(),
        })
        .unwrap();

    let wd_ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "scope_withdrawn".to_string(),
            title: "Withdrawn relay".to_string(),
            content: "SECRET_WITHDRAWN_ZEPHYR anchor bolt torque 42Nm.".to_string(),
            source: "wd-src".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: wd_ep.id,
            statement: "SECRET_WITHDRAWN_ZEPHYR anchor bolt torque 42Nm.".to_string(),
            ..Default::default()
        })
        .unwrap();
    store
        .withdraw_source_scoped(
            Some("wd-src"),
            None,
            None,
            Some("scope_withdrawn"),
            Some("project"),
            None,
        )
        .unwrap();

    let ep_ok = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "scope_active".to_string(),
            title: "Active torque".to_string(),
            content: "Zephyr anchor bolt torque spec 42Nm for gantry four.".to_string(),
            source: "ok-src".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_ok.id,
            statement: "Zephyr anchor bolt torque spec 42Nm for gantry four.".to_string(),
            ..Default::default()
        })
        .unwrap();

    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "Zephyr anchor bolt torque".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("scope_pad".to_string()),
            token_budget: 1024,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(
        resp
            .completeness
            .other_matching_scopes
            .iter()
            .all(|s| s.corpus != "scope_withdrawn"),
        "withdrawn scope must not appear: {:?}",
        resp.completeness.other_matching_scopes
    );
    assert!(
        !serde_json::to_string(&resp.completeness).unwrap().contains("SECRET_WITHDRAWN_ZEPHYR")
    );
    let active_hits: usize = resp
        .completeness
        .other_matching_scopes
        .iter()
        .filter(|s| s.corpus == "scope_active")
        .map(|s| s.match_count)
        .sum();
    assert!(active_hits >= 1);
}

#[test]
fn budget_displaced_emits_recommended_token_budget_and_recovery_hint() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    for i in 1..=6 {
        let ep = store
            .add_episode(&NewEpisode {
                layer: "project".to_string(),
                corpus: "pack_dense".to_string(),
                title: format!("Module {i}"),
                content: format!(
                    "Lattice module {i} documents thermal throttling threshold {i}00 watts per socket."
                ),
                source: format!("src-{i}"),
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!(
                    "Lattice module {i} documents thermal throttling threshold {i}00 watts per socket."
                ),
                ..Default::default()
            })
            .unwrap();
    }

    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "Lattice module thermal throttling threshold".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("pack_dense".to_string()),
            token_budget: 64,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(resp.completeness.budget_displaced);
    assert_eq!(
        resp.completeness.recommended_action.as_deref(),
        Some("retry_increase_budget")
    );
    let rec = resp
        .completeness
        .recommended_token_budget
        .expect("recommended_token_budget");
    assert!(rec > 64);
    assert!(rec <= 65_536);
    let hint = resp.completeness.recovery_hint.as_deref().unwrap();
    assert!(hint.contains("token_budget=64"));
    assert!(hint.contains(&format!("token_budget={rec}")));
}

#[test]
fn partial_container_includes_span_note_in_recovery_hint() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "partial_ep".to_string(),
            title: "Valve runbook".to_string(),
            content: "Valve maintenance runbook".to_string(),
            source: "valve-rb".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Step 1: isolate obsidian valve clearance gauge.".to_string(),
            ..Default::default()
        })
        .unwrap();
    for step in 2..=4 {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!(
                    "Step {step}: tighten panel fasteners on auxiliary rack {step}."
                ),
                ..Default::default()
            })
            .unwrap();
    }

    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "isolate obsidian valve clearance gauge".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("partial_ep".to_string()),
            token_budget: 512,
            min_score_ratio: Some(0.50),
            min_items: Some(1),
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(resp.completeness.partially_retrieved);
    assert_eq!(
        resp.completeness.recommended_action.as_deref(),
        Some("retry_refine_query")
    );
    let hint = resp.completeness.recovery_hint.as_deref().unwrap();
    assert!(hint.contains("token_budget will not add"));
    assert!(resp.completeness.recommended_token_budget.is_none());
}

#[test]
fn cross_episode_chunk_series_budget_partial_vs_complete_no_retry_loop() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    const SERIES: &str = "Cinder flux manifold calibration";
    for k in 1..=4usize {
        let ep = store
            .add_episode(&NewEpisode {
                layer: "project".to_string(),
                corpus: "chunk_series".to_string(),
                title: format!("Chunk episode {k}"),
                content: format!("{SERIES} segment documentation."),
                source: format!("chunk-src-{k}"),
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!(
                    "[Chunk {k}/4] {SERIES} segment {k} details thermal offset {k}40 millivolts and winding impedance table row {k} with repeated calibration notes."
                ),
                ..Default::default()
            })
            .unwrap();
    }

    let base_req = CompileRequest {
        query: "Cinder flux manifold calibration thermal offset".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("chunk_series".to_string()),
        min_score_ratio: Some(0.35),
        min_items: Some(1),
        expand_neighbors: false,
        include_vault: false,
        ..Default::default()
    };

    let tight = compile_context(
        &cfg,
        &CompileRequest {
            token_budget: 64,
            ..base_req.clone()
        },
    )
    .unwrap();
    assert!(
        tight.completeness.budget_displaced,
        "dropped={:?} selected={} tokens_used={}/{}",
        tight
            .dropped
            .iter()
            .map(|d| (&d.id, &d.why_dropped))
            .collect::<Vec<_>>(),
        tight.selected.len(),
        tight.tokens_used,
        tight.token_budget
    );
    assert!(tight.completeness.partially_retrieved);
    assert_eq!(
        tight.completeness.recommended_action.as_deref(),
        Some("retry_increase_budget")
    );
    assert!(tight.completeness.recommended_token_budget.unwrap() > 64);
    assert!(tight.dropped.iter().any(|d| d.why_dropped == "budget_exceeded"));

    let full = compile_context(
        &cfg,
        &CompileRequest {
            token_budget: 4096,
            ..base_req
        },
    )
    .unwrap();
    assert_eq!(full.selected.len(), 4);
    assert!(full.completeness.is_complete);
    assert!(!full.completeness.partially_retrieved);
    assert!(full.completeness.recommended_action.is_none());
    assert!(full.completeness.recommended_token_budget.is_none());
}

#[test]
fn low_overlap_filler_in_scope_triggers_cross_corpus_exclusion_without_leaks() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let _filler = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "scope_filler".to_string(),
            title: "Office note".to_string(),
            content: "Standing desk height adjustment memo.".to_string(),
            source: "filler-src".to_string(),
        })
        .unwrap();

    let ep_b = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "scope_signal".to_string(),
            title: "Relay calibration".to_string(),
            content: "Quasar relay calibration voltage 7.2 kV nominal for bay three.".to_string(),
            source: "signal-src".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_b.id,
            statement: "Quasar relay calibration voltage 7.2 kV nominal for bay three.".to_string(),
            ..Default::default()
        })
        .unwrap();

    const SECRET_B: &str = "7.2 kV nominal for bay three";

    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "Quasar relay calibration voltage".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("scope_filler".to_string()),
            token_budget: 1024,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(
        resp
            .completeness
            .exclusion_reasons
            .contains(&"excluded_by_scope".to_string())
    );
    assert!(
        resp
            .completeness
            .other_matching_scopes
            .iter()
            .any(|s| s.corpus == "scope_signal"),
        "{:?}",
        resp.completeness.other_matching_scopes
    );
    serialized_no_foreign_leak(&serde_json::to_value(&resp.completeness).unwrap(), SECRET_B);
    assert!(!resp.compiled_text.contains(SECRET_B));
}

#[test]
fn high_overlap_in_scope_negative_control_is_complete() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "scope_local".to_string(),
            title: "Torque spec".to_string(),
            content: "Cobalt girder torque 120Nm on grid seven.".to_string(),
            source: "local-src".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Cobalt girder torque 120Nm on grid seven.".to_string(),
            ..Default::default()
        })
        .unwrap();

    let _other = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "scope_remote".to_string(),
            title: "Unrelated".to_string(),
            content: "Parking logistics bay resurfacing.".to_string(),
            source: "remote-src".to_string(),
        })
        .unwrap();

    let req = CompileRequest {
        query: "Cobalt girder torque grid".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("scope_local".to_string()),
        token_budget: 1024,
        pack_format: PackFormat::Markdown,
        include_vault: false,
        ..Default::default()
    };

    let l2a = with_inline_notice_env(false, || compile_context(&cfg, &req).unwrap());
    assert!(l2a.completeness.is_complete);
    assert!(l2a.completeness.other_matching_scopes.is_empty());
    let l2b = with_inline_notice_env(true, || compile_context(&cfg, &req).unwrap());
    assert_eq!(l2a.compiled_text, l2b.compiled_text);
}

#[test]
fn complete_pack_has_no_recovery_fields_and_stable_compiled_text_l2a_l2b() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "clean_nc".to_string(),
            title: "Single fact".to_string(),
            content: "Mariner deck sealant cure time is 48 hours at 20C.".to_string(),
            source: "clean-one".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Mariner deck sealant cure time is 48 hours at 20C.".to_string(),
            ..Default::default()
        })
        .unwrap();

    let req = CompileRequest {
        query: "Mariner deck sealant cure time".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("clean_nc".to_string()),
        token_budget: 512,
        pack_format: PackFormat::Markdown,
        include_vault: false,
        ..Default::default()
    };

    let base = with_inline_notice_env(false, || compile_context(&cfg, &req).unwrap());
    assert!(base.completeness.is_complete);
    assert_eq!(base.completeness.completeness_status, "complete");
    assert!(base.completeness.recommended_action.is_none());
    assert!(base.completeness.recovery_hint.is_none());

    let l2a_again = with_inline_notice_env(false, || compile_context(&cfg, &req).unwrap());
    assert_eq!(base.compiled_text, l2a_again.compiled_text);

    let l2b = with_inline_notice_env(true, || compile_context(&cfg, &req).unwrap());
    assert_eq!(base.compiled_text, l2b.compiled_text);
    assert!(!l2b.compiled_text.contains("[INCOMPLETE_MEMORY:"));

    let nc = with_inline_notice_env(false, || {
        compile_context(
            &cfg,
            &CompileRequest {
                query: "unrelated quantum aquarium filter".to_string(),
                layer: Some("project".to_string()),
                corpus: Some("clean_nc".to_string()),
                token_budget: 512,
                include_vault: false,
                ..Default::default()
            },
        )
        .unwrap()
    });
    assert!(nc.completeness.missing || !nc.completeness.is_complete);
    assert!(!nc.compiled_text.contains("[INCOMPLETE_MEMORY:"));
}

#[test]
fn l2b_appends_trailing_notice_only_when_incomplete_with_recovery_hint() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "scope_truth".to_string(),
            title: "Torque line".to_string(),
            content: "Cobalt girder torque 120Nm on grid seven.".to_string(),
            source: "torque-src".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Cobalt girder torque 120Nm on grid seven.".to_string(),
            ..Default::default()
        })
        .unwrap();

    let req = CompileRequest {
        query: "Cobalt girder torque".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("scope_pad".to_string()),
        token_budget: 512,
        include_vault: false,
        ..Default::default()
    };

    let l2a = with_inline_notice_env(false, || compile_context(&cfg, &req).unwrap());
    assert!(!l2a.completeness.is_complete);
    assert!(!l2a.compiled_text.contains("[INCOMPLETE_MEMORY:"));

    let l2b = with_inline_notice_env(true, || compile_context(&cfg, &req).unwrap());
    assert!(l2b.compiled_text.starts_with(&l2a.compiled_text));
    assert!(l2b.compiled_text.contains("[INCOMPLETE_MEMORY: excluded_by_scope - "));
    assert_eq!(
        l2b.compiled_text.len(),
        l2a.compiled_text.len() + l2b.compiled_text[l2a.compiled_text.len()..].len()
    );
}