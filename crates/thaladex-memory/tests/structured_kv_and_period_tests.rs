use std::path::Path;
use tempfile::tempdir;
use thaladex_memory::{
    compiler::{self, CompileRequest, PackFormat},
    config::Config,
    memory::{MemoryStore, NewEpisode, NewFact},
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

fn seed_kv_facts(store: &MemoryStore, corpus: &str, chunks: &[&str]) {
    let ep = store
        .add_episode(&NewEpisode {
            layer: "ops".to_string(),
            corpus: corpus.to_string(),
            title: format!("{corpus}-kv"),
            content: "kv records".to_string(),
            source: "unit-test".to_string(),
        })
        .unwrap();
    for c in chunks {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: (*c).to_string(),
                ..Default::default()
            })
            .unwrap();
    }
}

#[test]
fn kv_records_filter_role_split_and_compact_projection() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Independent synthetic CI/deploy KV log (domain-independent).
    let chunk1 = concat!(
        "[Chunk 1/2] [Env \"prod release\"]\n",
        "[Site \"https://ci.internal/job_01\"]\n",
        "[Date \"2025.01.10\"]\n",
        "[Primary \"svc-core\"]\n",
        "[Secondary \"node-a\"]\n",
        "[Outcome \"1-0\"]\n",
        "[Code \"C10\"]\n",
        "[Reason \"Normal\"]\n\n",
        "[Env \"staging release\"]\n",
        "[Site \"https://ci.internal/job_02\"]\n",
        "[Date \"2025.01.11\"]\n",
        "[Primary \"svc-core\"]\n",
        "[Secondary \"node-b\"]\n",
        "[Outcome \"0-1\"]\n",
        "[Code \"C10\"]\n",
        "[Reason \"Timeout\"]\n\n",
        "[Env \"prod release\"]\n",
        "[Site \"https://ci.internal/job_03\"]\n",
        "[Date \"2025.01.12\"]\n",
        "[Primary \"node-a\"]\n",
        "[Secondary \"svc-core\"]\n",
        "[Outcome \"0-1\"]\n",
        "[Code \"C20\"]\n",
        "[Reason \"Timeout\"]\n",
    );
    let chunk2 = concat!(
        "[Chunk 2/2] [Code \"C20\"]\n",
        "[Reason \"Timeout\"]\n\n",
        "[Env \"prod release\"]\n",
        "[Site \"https://ci.internal/job_04\"]\n",
        "[Date \"2025.01.13\"]\n",
        "[Primary \"svc-core\"]\n",
        "[Secondary \"node-c\"]\n",
        "[Outcome \"1-0\"]\n",
        "[Code \"C10\"]\n",
        "[Reason \"Normal\"]\n\n",
        "[Env \"prod release\"]\n",
        "[Site \"https://ci.internal/job_05\"]\n",
        "[Date \"2025.01.14\"]\n",
        "[Primary \"node-b\"]\n",
        "[Secondary \"svc-core\"]\n",
        "[Outcome \"1-0\"]\n",
        "[Code \"C20\"]\n",
        "[Reason \"Normal\"]\n",
    );
    seed_kv_facts(&store, "ci_kv", &[chunk1, chunk2]);

    let req = CompileRequest {
        query: "Recompute svc-core record by Code for Primary and Secondary, only for prod jobs - exclude any staging jobs.".to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("ci_kv".to_string()),
        token_budget: 3200,
        max_core_block_tokens: Some(0),
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    let agg = resp
        .selected
        .iter()
        .find(|it| it.kind == "computed_aggregate")
        .expect("expected computed_aggregate for KV records");
    let txt = &agg.text;
    assert!(txt.contains("records=5, qualifying=4"), "bad counts:\n{txt}");
    assert!(txt.contains("Excluded: \"staging\""), "missing exclusion note:\n{txt}");
    assert!(txt.contains("Role split for \"svc-core\": Primary=2, Secondary=2"), "bad role split:\n{txt}");
    assert!(txt.contains("Primary by Code: C10: n=2 (1-0=2)"), "bad Primary tally:\n{txt}");
    assert!(txt.contains("Secondary by Code: C20: n=2 (0-1=1,1-0=1)"), "bad Secondary tally:\n{txt}");
    assert!(txt.contains("job_01") && txt.contains("job_03") && txt.contains("job_04") && txt.contains("job_05"), "missing qualifying rows:\n{txt}");
    assert!(!txt.contains("job_02"), "staging job leaked:\n{txt}");
    assert!(!txt.contains("https://ci.internal/"), "common URL prefix not stripped:\n{txt}");
    assert!(!txt.contains('\u{2014}') && !txt.contains('\u{2013}'), "em/en dash found");
}

#[test]
fn kv_records_negative_control_prose_with_bracket_quotes_does_not_trigger() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    seed_kv_facts(
        &store,
        "prose_kv",
        &[
            "The report mentions [citation \"Smith 2024\"] and notes the deadline.",
            "Another note references [tag \"draft\"] for the presentation.",
        ],
    );
    let req = CompileRequest {
        query: "Summarize the citation and tag mentioned in the report.".to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("prose_kv".to_string()),
        token_budget: 2048,
        max_core_block_tokens: Some(0),
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    assert!(
        resp.selected.iter().all(|it| it.kind != "computed_aggregate"),
        "prose falsely triggered KV record aggregate"
    );
}

#[test]
fn period_entity_delta_ranks_drops_and_gains_generically() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "ops".to_string(),
            corpus: "svc_yoy".to_string(),
            title: "svc-metrics".to_string(),
            content: "tsv metrics".to_string(),
            source: "unit-test".to_string(),
        })
        .unwrap();
    let tsv = concat!(
        "ts\tservice\tthroughput\n",
        "2023-06-01\talpha\t100\n",
        "2023-06-02\talpha\t100\n",
        "2023-06-03\talpha\t100\n",
        "2023-06-01\tbeta\t80\n",
        "2023-06-02\tbeta\t80\n",
        "2023-06-01\tgamma\t50\n",
        "2023-06-02\tgamma\t50\n",
        "2023-06-01\tdelta\t40\n",
        "2023-06-02\tdelta\t40\n",
        "2023-06-01\tepsilon\t30\n",
        "2024-06-01\talpha\t50\n",
        "2024-06-02\talpha\t50\n",
        "2024-06-03\talpha\t50\n",
        "2024-06-01\tbeta\t70\n",
        "2024-06-02\tbeta\t70\n",
        "2024-06-01\tgamma\t65\n",
        "2024-06-02\tgamma\t65\n",
        "2024-06-01\tdelta\t40\n",
        "2024-06-02\tdelta\t40\n",
        "2024-06-01\tepsilon\t30\n",
    );
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: tsv.to_string(),
            ..Default::default()
        })
        .unwrap();

    let req = CompileRequest {
        query: "Which services were affected most before returning in 2024, and should we adjust?".to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("svc_yoy".to_string()),
        token_budget: 2400,
        max_core_block_tokens: Some(0),
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    let agg = resp
        .selected
        .iter()
        .find(|it| it.kind == "computed_aggregate")
        .expect("expected period entity delta aggregate");
    let txt = &agg.text;
    assert!(txt.contains("2023 -> 2024"), "missing year span:\n{txt}");
    let pos_alpha = txt.find("- alpha: 2023 100.00 (n=3) -> 2024 50.00 (n=3) [-50.00]").expect("alpha drop missing");
    let pos_beta = txt.find("- beta: 2023 80.00 (n=2) -> 2024 70.00 (n=2) [-10.00]").expect("beta drop missing");
    assert!(pos_alpha < pos_beta, "largest drop should rank first:\n{txt}");
    assert!(txt.contains("- gamma: 2023 50.00 (n=2) -> 2024 65.00 (n=2) [+15.00]"), "gamma gain missing:\n{txt}");
}
