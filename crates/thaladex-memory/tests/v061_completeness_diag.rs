//! Integration and contract tests for Critical Memory Completeness Awareness
//! (`missing`, `excluded`, `partially_retrieved`, `contradictory`, `budget_displaced`,
//! `is_complete`, `completeness_status`, and strict `compiled_text` byte-identity).

use std::fs;
use std::path::Path;
use reqwest::StatusCode;
use serde_json::{Value, json};
use tempfile::tempdir;

use thaladex_memory::{
    compiler::{
        self, CandidateItem, CompileRequest, LengthPenaltyMode, PackFormat, PackOptions,
    },
    config::Config,
    http, index, mcp,
    memory::{
        BatchIngestRequest, MemoryStore, NewEpisode, NewFact,
    },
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

fn post_json_http(base_url: &str, path: &str, body: &Value) -> (StatusCode, Value) {
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    let resp = client
        .post(format!("{base_url}{path}"))
        .header("Content-Type", "application/json")
        .json(body)
        .send()
        .unwrap();
    let status = resp.status();
    let parsed: Value = resp.json().unwrap_or(Value::Null);
    (status, parsed)
}

#[test]
fn complete_vs_missing_and_compiled_text_byte_identity() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();

    // 1. Empty store + empty vault -> missing=true, excluded=false, is_complete=false.
    let empty_compile = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "nonexistent quantum blueprint".to_string(),
            token_budget: 512,
            pack_format: PackFormat::Markdown,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(empty_compile.why_empty.as_deref(), Some("no_candidates"));
    assert!(!empty_compile.completeness.is_complete);
    assert_eq!(empty_compile.completeness.completeness_status, "missing");
    assert!(empty_compile.completeness.missing);
    assert!(!empty_compile.completeness.excluded);
    assert!(!empty_compile.completeness.partially_retrieved);
    assert!(!empty_compile.completeness.contradictory);
    assert!(!empty_compile.completeness.budget_displaced);

    let empty_search = mcp::call(
        &cfg,
        "search",
        &json!({"query": "nonexistent_entity_xyz", "corpus": "other_book"}),
    )
    .unwrap();
    assert_eq!(empty_search["why_empty"], "empty_corpus");
    assert_eq!(empty_search["completeness"]["is_complete"], false);
    assert_eq!(empty_search["completeness"]["completeness_status"], "missing");
    assert_eq!(empty_search["completeness"]["missing"], true);
    assert_eq!(empty_search["completeness"]["excluded"], false);

    // 2. Single complete non-chunked fact -> is_complete=true, completeness_status="complete",
    //    and compiled_text HTML comment / formatting remain 100% byte-identical across formats.
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "core".to_string(),
            title: "Architecture Spec".to_string(),
            content: "Primary telemetry port is 5820 on loopback.".to_string(),
            source: "arch-doc".to_string(),
        })
        .unwrap();
    let f = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Primary telemetry port is 5820 on loopback.".to_string(),
            ..Default::default()
        })
        .unwrap();

    let query = "What is the primary telemetry port?";
    let md_resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: query.to_string(),
            layer: Some("project".to_string()),
            corpus: Some("core".to_string()),
            token_budget: 512,
            pack_format: PackFormat::Markdown,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(md_resp.completeness.is_complete, "expected complete: {:?}", md_resp.completeness);
    assert_eq!(md_resp.completeness.completeness_status, "complete");
    assert!(md_resp.completeness.flags.is_empty());
    assert!(!md_resp.completeness.missing);

    let expected_md = format!(
        "# Compiled Context\n<!-- query: {} | tokens: {}/512 | items: 1 -->\n\n## [1] episode:{}#fact:{} (fact)\nPrimary telemetry port is 5820 on loopback.\n",
        query, md_resp.tokens_used, ep.id, f.id
    );
    assert_eq!(
        md_resp.compiled_text, expected_md,
        "compiled_text HTML accounting comment and body must remain byte-identical"
    );

    let compact_resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: query.to_string(),
            layer: Some("project".to_string()),
            corpus: Some("core".to_string()),
            token_budget: 512,
            pack_format: PackFormat::Compact,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        compact_resp.compiled_text,
        "[1] Primary telemetry port is 5820 on loopback.\n"
    );
    assert!(compact_resp.completeness.is_complete);

    // 3. Redundant exact duplicates and below_relevance_floor tail items must NOT mark budget_displaced.
    let cands = vec![
        CandidateItem {
            id: "fact:1".to_string(),
            kind: "fact".to_string(),
            citation: "episode:1#fact:1".to_string(),
            text: "Beacon listens on loopback 127.0.0.1 port 5900.".to_string(),
            raw_score: 1.0,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:2".to_string(),
            kind: "fact".to_string(),
            citation: "episode:2#fact:2".to_string(),
            text: "Beacon listens on loopback 127.0.0.1 port 5900.".to_string(),
            raw_score: 0.95,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:3".to_string(),
            kind: "fact".to_string(),
            citation: "episode:3#fact:3".to_string(),
            text: "Unrelated cafeteria menu item.".to_string(),
            raw_score: 0.05,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
    ];
    let in_mem = compiler::compile_candidates_with_options(
        "Beacon loopback port",
        cands,
        512,
        0.72,
        PackFormat::Markdown,
        &PackOptions {
            min_score_ratio: Some(0.30),
            min_items: Some(1),
            length_penalty_mode: Some(LengthPenaltyMode::CurrentV04),
            ..Default::default()
        },
    );
    assert_eq!(in_mem.selected.len(), 1);
    assert!(!in_mem.completeness.budget_displaced);
    assert!(in_mem.completeness.is_complete);
    assert_eq!(in_mem.completeness.completeness_status, "complete");
}

#[test]
fn excluded_distinguishes_scope_temporal_withdrawn_and_active_tail_without_leaks() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep_alpha = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "alpha".to_string(),
            title: "Orion Launch".to_string(),
            content: "Orion launch window opens on 2026-07-15.".to_string(),
            source: "orion-plan".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_alpha.id,
            statement: "Orion launch window opens on 2026-07-15.".to_string(),
            valid_from: Some("2026-06-01T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();

    // A. Wrong corpus -> excluded by scope_filter (not missing).
    let wrong_corpus = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Orion launch window".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("beta".to_string()),
            token_budget: 512,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(wrong_corpus.selected.is_empty());
    assert_eq!(wrong_corpus.why_empty.as_deref(), Some("excluded_by_scope"));
    assert!(!wrong_corpus.completeness.is_complete);
    assert_eq!(
        wrong_corpus.completeness.completeness_status,
        "excluded_by_scope"
    );
    assert!(wrong_corpus.completeness.excluded);
    assert!(!wrong_corpus.completeness.missing);
    assert!(
        wrong_corpus
            .completeness
            .exclusion_reasons
            .contains(&"excluded_by_scope".to_string())
    );

    let search_wrong_corpus = mcp::call(
        &cfg,
        "search",
        &json!({"query": "Orion launch window", "layer": "project", "corpus": "beta"}),
    )
    .unwrap();
    assert_eq!(search_wrong_corpus["why_empty"], "excluded_by_scope");
    assert_eq!(
        search_wrong_corpus["completeness"]["completeness_status"],
        "excluded_by_scope"
    );
    assert_eq!(search_wrong_corpus["completeness"]["excluded"], true);
    assert_eq!(search_wrong_corpus["completeness"]["missing"], false);

    // B. Historical as_of before valid_from -> excluded by temporal_filter.
    let before_valid = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Orion launch window".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("alpha".to_string()),
            as_of: Some("2026-01-15T00:00:00Z".to_string()),
            token_budget: 512,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(before_valid.selected.is_empty());
    assert_eq!(before_valid.why_empty.as_deref(), Some("excluded_as_of"));
    assert_eq!(before_valid.completeness.completeness_status, "excluded");
    assert!(
        before_valid
            .completeness
            .exclusion_reasons
            .contains(&"temporal_filter".to_string())
    );

    // C. Caller active-tail exclude_texts -> excluded by active_tail.
    let active_tail = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Orion launch window".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("alpha".to_string()),
            token_budget: 512,
            include_vault: false,
            exclude_texts: vec![
                "Orion launch window opens on 2026-07-15.".to_string(),
                "Orion Launch: Orion launch window opens on 2026-07-15.".to_string(),
            ],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(active_tail.selected.is_empty());
    assert_eq!(
        active_tail.why_empty.as_deref(),
        Some("excluded_active_tail")
    );
    assert_eq!(active_tail.completeness.completeness_status, "excluded");
    assert!(
        active_tail
            .completeness
            .exclusion_reasons
            .contains(&"active_tail".to_string())
    );

    // D. Durable withdrawal on BOTH fact-bearing and episode-only sources -> excluded (withdrawn),
    //    with zero leakage of withdrawn text, title, or source_ref anywhere in serialized JSON.
    let ep_wd_only = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "vault_wd".to_string(),
            title: "CLASSIFIED_EPISODE_TITLE".to_string(),
            content: "Zephyr prototype codename REDACTED_PAYLOAD_7749.".to_string(),
            source: "secret-ref-99".to_string(),
        })
        .unwrap();
    assert!(ep_wd_only.id > 0);
    store
        .withdraw_source_scoped(
            Some("secret-ref-99"),
            None,
            None,
            Some("retracted"),
            Some("project"),
            Some("vault_wd"),
        )
        .unwrap();
    store
        .withdraw_source_scoped(
            Some("orion-plan"),
            None,
            None,
            Some("retracted"),
            Some("project"),
            Some("alpha"),
        )
        .unwrap();

    for (corpus_name, q_str) in [("vault_wd", "Zephyr prototype"), ("alpha", "Orion launch")] {
        let wd_comp = compiler::compile_context(
            &cfg,
            &CompileRequest {
                query: q_str.to_string(),
                layer: Some("project".to_string()),
                corpus: Some(corpus_name.to_string()),
                token_budget: 512,
                include_vault: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(wd_comp.selected.is_empty());
        assert_eq!(wd_comp.why_empty.as_deref(), Some("excluded_withdrawn"));
        assert_eq!(wd_comp.completeness.completeness_status, "excluded");
        assert!(
            wd_comp
                .completeness
                .exclusion_reasons
                .contains(&"withdrawn".to_string())
        );
        let serialized = serde_json::to_string(&wd_comp).unwrap();
        assert!(!serialized.contains("REDACTED_PAYLOAD_7749"));
        assert!(!serialized.contains("CLASSIFIED_EPISODE_TITLE"));
        assert!(!serialized.contains("secret-ref-99"));
        assert!(!serialized.contains("2026-07-15"));

        let wd_search = mcp::call(
            &cfg,
            "search",
            &json!({"query": q_str, "layer": "project", "corpus": corpus_name}),
        )
        .unwrap();
        assert_eq!(wd_search["why_empty"], "excluded_withdrawn");
        assert_eq!(wd_search["completeness"]["completeness_status"], "excluded");
        let s_json = serde_json::to_string(&wd_search).unwrap();
        assert!(!s_json.contains("REDACTED_PAYLOAD_7749"));
        assert!(!s_json.contains("CLASSIFIED_EPISODE_TITLE"));
        assert!(!s_json.contains("secret-ref-99"));
    }
}

#[test]
fn partially_retrieved_covers_chunked_facts_multifact_episodes_source_refs_and_vault() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // 1. Multi-fact episode (4 facts) where only 1 fact matches -> partially_retrieved=true.
    let ep_multi = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "multi".to_string(),
            title: "Runbook".to_string(),
            content: "Multi-step deployment runbook".to_string(),
            source: "runbook-1".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_multi.id,
            statement: "Step 1: drain ingress load balancer traffic.".to_string(),
            ..Default::default()
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_multi.id,
            statement: "Step 2: snapshot SQLite state via VACUUM INTO.".to_string(),
            ..Default::default()
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_multi.id,
            statement: "Step 3: swap daemon binary atomically.".to_string(),
            ..Default::default()
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_multi.id,
            statement: "Step 4: verify health endpoint and undrain worker.".to_string(),
            ..Default::default()
        })
        .unwrap();

    let partial_ep = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "drain ingress load balancer".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("multi".to_string()),
            token_budget: 512,
            min_score_ratio: Some(0.50),
            min_items: Some(1),
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(partial_ep.selected.len(), 1);
    assert!(!partial_ep.completeness.is_complete);
    assert!(partial_ep.completeness.partially_retrieved);
    assert_eq!(
        partial_ep.completeness.completeness_status,
        "partially_retrieved"
    );
    assert!(
        partial_ep
            .completeness
            .partial_containers
            .iter()
            .any(|p| p.container_kind == "episode" && p.retrieved_spans == 1 && p.total_spans == 4),
        "unexpected partial_containers: {:?}",
        partial_ep.completeness.partial_containers
    );

    // 2. Stitched 2-chunk continuation [Chunk 1/2] + [Chunk 2/2] covers 2/2 spans -> is_complete=true.
    let ep_stitch = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "stitch".to_string(),
            title: "Audit Log".to_string(),
            content: "Chunked audit record".to_string(),
            source: "audit-1".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_stitch.id,
            statement: "[Chunk 1/2] Audit record K-900 verification outcome [STATUS-"
                .to_string(),
            ..Default::default()
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_stitch.id,
            statement: "[Chunk 2/2] verification outcome [STATUS-VERIFIED] checksum ok."
                .to_string(),
            ..Default::default()
        })
        .unwrap();
    let stitched = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Audit record K-900 verification".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("stitch".to_string()),
            token_budget: 1024,
            expand_neighbors: false,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(stitched.compiled_text.contains("[STATUS-VERIFIED]"));
    assert!(
        !stitched.completeness.partially_retrieved,
        "stitched 2/2 chunks should be complete: {:?}",
        stitched.completeness
    );
    assert!(stitched.completeness.is_complete);

    // 3. Multi-episode chunked source_ref (chunk_pos 0..3) via ingest_batch -> partially_retrieved=true.
    let batch_req: BatchIngestRequest = serde_json::from_value(json!({
        "episodes": [
            {
                "layer": "project",
                "corpus": "batched_doc",
                "title": "Spec Part 0",
                "content": "Helios turbine rotor material is inconel alloy.",
                "source": "spec-v2",
                "producer_id": "doc_ingester",
                "event_id": "helios-ev-1",
                "source_ref": "doc://helios-spec-v2",
                "chunk_pos": 0,
                "facts": [{"statement": "Helios turbine rotor material is inconel alloy."}]
            },
            {
                "layer": "project",
                "corpus": "batched_doc",
                "title": "Spec Part 1",
                "content": "Cooling loop operating pressure is 14 bar.",
                "source": "spec-v2",
                "producer_id": "doc_ingester",
                "event_id": "helios-ev-1",
                "source_ref": "doc://helios-spec-v2",
                "chunk_pos": 1,
                "facts": [{"statement": "Cooling loop operating pressure is 14 bar."}]
            },
            {
                "layer": "project",
                "corpus": "batched_doc",
                "title": "Spec Part 2",
                "content": "Maintenance interval is every 4000 flight hours.",
                "source": "spec-v2",
                "producer_id": "doc_ingester",
                "event_id": "helios-ev-1",
                "source_ref": "doc://helios-spec-v2",
                "chunk_pos": 2,
                "facts": [{"statement": "Maintenance interval is every 4000 flight hours."}]
            }
        ]
    }))
    .unwrap();
    store.ingest_batch(&batch_req, None, "none").unwrap();

    let sref_partial = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Helios turbine rotor inconel".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("batched_doc".to_string()),
            token_budget: 512,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(sref_partial.completeness.partially_retrieved);
    assert!(
        sref_partial
            .completeness
            .partial_containers
            .iter()
            .any(|p| p.container_kind == "source_ref" && p.retrieved_spans == 1 && p.total_spans == 3),
        "expected source_ref partial: {:?}",
        sref_partial.completeness.partial_containers
    );

    // 4. Multi-chunk Vault Markdown document where only 1 section matches -> vault_page partial.
    let mut big_md = String::from("# System Guide\n\n## Section Alpha\nUniqueKeywordAlpha99 describes ingress routing.\n\n");
    for i in 1..=8 {
        big_md.push_str(&format!(
            "## Appendix {i}\n{} filler words for chunk splitting boundary.\n\n",
            "operational telemetry latency throughput ".repeat(35)
        ));
    }
    fs::write(cfg.vault_root.join("guide.md"), big_md).unwrap();
    index::build(&cfg).unwrap();

    let v_search = mcp::call(&cfg, "search", &json!({"query": "UniqueKeywordAlpha99", "limit": 1})).unwrap();
    assert_eq!(v_search["completeness"]["partially_retrieved"], true);
    let p_arr = v_search["completeness"]["partial_containers"].as_array().unwrap();
    assert!(p_arr.iter().any(|p| p["container_kind"] == "vault_page"));
}

#[test]
fn contradictory_covers_conflicting_triples_superseded_claims_and_vault_conflicts() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // 1. Two active conflicting triple facts sharing identical valid_from timestamp.
    let ep1 = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "conflicts".to_string(),
            title: "Config A".to_string(),
            content: "Gateway timeout".to_string(),
            source: "cfg-a".to_string(),
        })
        .unwrap();
    let ep2 = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "conflicts".to_string(),
            title: "Config B".to_string(),
            content: "Gateway timeout".to_string(),
            source: "cfg-b".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep1.id,
            statement: "Gateway timeout is 30 seconds".to_string(),
            valid_from: Some("2026-04-01T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep2.id,
            statement: "Gateway timeout is 90 seconds".to_string(),
            valid_from: Some("2026-04-01T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();

    let conf_resp = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Gateway timeout".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("conflicts".to_string()),
            token_budget: 512,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!conf_resp.completeness.is_complete);
    assert!(conf_resp.completeness.contradictory);
    assert_eq!(conf_resp.completeness.completeness_status, "contradictory");
    assert!(
        conf_resp
            .completeness
            .contradiction_reasons
            .contains(&"conflicting_active_triples".to_string()),
        "got reasons: {:?}",
        conf_resp.completeness.contradiction_reasons
    );

    // 2. Superseded claim: auto-superseded older value detected both when querying subject
    //    and when querying the obsolete value directly.
    let ep_sup1 = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "sup_corpus".to_string(),
            title: "Region v1".to_string(),
            content: "Failover region".to_string(),
            source: "reg-1".to_string(),
        })
        .unwrap();
    let ep_sup2 = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "sup_corpus".to_string(),
            title: "Region v2".to_string(),
            content: "Failover region".to_string(),
            source: "reg-2".to_string(),
        })
        .unwrap();
    let f_old = store
        .add_fact(&NewFact {
            episode_id: ep_sup1.id,
            statement: "Failover endpoint is BostonCluster".to_string(),
            valid_from: Some("2026-01-01T00:00:00Z".to_string()),
            ..Default::default()
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_sup2.id,
            statement: "Failover endpoint is SeattleCluster".to_string(),
            valid_from: Some("2026-03-01T00:00:00Z".to_string()),
            supersedes_fact_id: Some(f_old.id),
            ..Default::default()
        })
        .unwrap();

    let sup_active = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Failover endpoint".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("sup_corpus".to_string()),
            token_budget: 512,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!sup_active.completeness.contradictory);
    assert!(sup_active.completeness.has_superseded_history);
    assert!(!sup_active.completeness.resolved_supersessions.is_empty());

    let sup_obsolete_only = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "BostonCluster".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("sup_corpus".to_string()),
            token_budget: 512,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(sup_obsolete_only.selected.is_empty());
    assert_eq!(
        sup_obsolete_only.why_empty.as_deref(),
        Some("all_superseded")
    );
    assert!(sup_obsolete_only.completeness.contradictory);
    assert!(!sup_obsolete_only.completeness.missing);
    assert_eq!(
        sup_obsolete_only.completeness.completeness_status,
        "contradictory"
    );

    // 3. Vault explicit frontmatter conflict.
    fs::write(
        cfg.vault_root.join("adr.md"),
        "---\nconflicts_with: [old-adr.md]\n---\n# Storage Decision\nUse WAL mode with synchronous NORMAL.\n",
    )
    .unwrap();
    index::build(&cfg).unwrap();
    let v_conf = mcp::call(&cfg, "search", &json!({"query": "Storage Decision WAL"})).unwrap();
    assert_eq!(v_conf["completeness"]["contradictory"], true);
}

#[test]
fn budget_displaced_and_http_mcp_endpoints_expose_completeness() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    for i in 1..=8 {
        let ep = store
            .add_episode(&NewEpisode {
                layer: "project".to_string(),
                corpus: "budget_test".to_string(),
                title: format!("Subsystem {i}"),
                content: format!(
                    "Atlas subsystem module {i} enforces deterministic latency budget {} ms across worker pool alpha_{i}.",
                    i * 15
                ),
                source: format!("mod-{i}"),
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!(
                    "Atlas subsystem module {i} enforces deterministic latency budget {} ms across worker pool alpha_{i}.",
                    i * 15
                ),
                ..Default::default()
            })
            .unwrap();
    }

    let app = http::router(cfg.clone()).unwrap();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx_stop, rx_stop) = tokio::sync::oneshot::channel::<()>();
    rt.spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = rx_stop.await;
            })
            .await;
    });
    let base_url = format!("http://{addr}");

    // 1. HTTP /v1/context/compile under tight token_budget -> budget_displaced=true.
    let (status, comp_json) = post_json_http(
        &base_url,
        "/v1/context/compile",
        &json!({
            "query": "Atlas subsystem module deterministic latency budget",
            "layer": "project",
            "corpus": "budget_test",
            "token_budget": 80,
            "pack_format": "markdown",
            "include_vault": false
        }),
    );
    assert_eq!(status, StatusCode::OK);
    assert_eq!(comp_json["completeness"]["is_complete"], false);
    assert_eq!(comp_json["completeness"]["budget_displaced"], true);
    assert_eq!(
        comp_json["completeness"]["completeness_status"],
        "budget_displaced"
    );
    assert!(
        comp_json["completeness"]["budget_displaced_count"]
            .as_u64()
            .unwrap()
            >= 1
    );
    assert!(
        comp_json["completeness"]["budget_displaced_tokens"]
            .as_u64()
            .unwrap()
            >= 10
    );
    assert!(
        comp_json["compiled_text"]
            .as_str()
            .unwrap()
            .contains("<!-- query: Atlas subsystem module deterministic latency budget | tokens: ")
    );

    // 2. MCP delivery_envelope=true also surfaces completeness.
    let env_json = mcp::call(
        &cfg,
        "memory_compile_context",
        &json!({
            "query": "Atlas subsystem module deterministic latency budget",
            "layer": "project",
            "corpus": "budget_test",
            "token_budget": 80,
            "delivery_envelope": true,
            "include_vault": false
        }),
    )
    .unwrap();
    assert_eq!(env_json["completeness"]["budget_displaced"], true);
    assert_eq!(env_json["completeness"]["is_complete"], false);

    // 3. HTTP /v1/search with limit=2 over 8 matching facts -> budget_displaced=true.
    let (s_status, s_json) = post_json_http(
        &base_url,
        "/v1/search",
        &json!({
            "query": "Atlas subsystem module deterministic latency budget",
            "layer": "project",
            "corpus": "budget_test",
            "limit": 2
        }),
    );
    let _ = tx_stop.send(());
    assert_eq!(s_status, StatusCode::OK);
    assert_eq!(s_json["completeness"]["is_complete"], false);
    assert_eq!(s_json["completeness"]["budget_displaced"], true);
    assert_eq!(
        s_json["completeness"]["completeness_status"],
        "budget_displaced"
    );
}
