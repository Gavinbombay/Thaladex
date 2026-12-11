use chrono::Utc;
use tempfile::TempDir;
use thaladex_memory::compiler::{CompileRequest, LengthPenaltyMode, PackFormat, compile_context};
use thaladex_memory::config::{Config, RerankMode};
use thaladex_memory::memory::{
    BatchEpisodeInput, BatchFactInput, BatchIngestRequest, MemoryStore, NewEpisode, NewFact,
};

fn test_config(tmp: &TempDir) -> Config {
    let vault = tmp.path().join("vault");
    let state = tmp.path().join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        ..Config::default()
    }
}

#[test]
fn w1_stack_omitted_valid_from_uses_inline_date_and_never_stamps_wall_clock() {
    let tmp = TempDir::new().unwrap();
    let cfg = test_config(&tmp);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // 1. Batch ingest with valid_from=None and inline historical date "8 May, 2023".
    let batch = BatchIngestRequest {
        episodes: vec![BatchEpisodeInput {
            layer: "project".to_string(),
            corpus: "conv26".to_string(),
            title: "Session 1".to_string(),
            content: "Dialogue session".to_string(),
            source: "test".to_string(),
            facts: vec![
                BatchFactInput {
                    statement: "[1:56 pm on 8 May, 2023] Caroline: I went to a support group yesterday."
                        .to_string(),
                    confidence: 0.95,
                    status: "active".to_string(),
                    valid_from: None,
                    valid_until: None,
                    supersedes_fact_id: None,
                    subject: None,
                    predicate: None,
                    object: None,
                    aliases: Vec::new(),
                    auto_supersede: false,
                },
                BatchFactInput {
                    statement: "Melanie: That sounds wonderful, I went hiking yesterday too."
                        .to_string(),
                    confidence: 0.95,
                    status: "active".to_string(),
                    valid_from: None,
                    valid_until: None,
                    supersedes_fact_id: None,
                    subject: None,
                    predicate: None,
                    object: None,
                    aliases: Vec::new(),
                    auto_supersede: false,
                },
            ],
        }],
        facts: Vec::new(),
    };
    store.ingest_batch(&batch, None, &cfg.model).unwrap();

    // 2. Single add_fact with valid_from=None and NO inline date.
    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "conv26".to_string(),
            title: "Dateless Note".to_string(),
            content: "No date anywhere".to_string(),
            source: "test".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Alex bought ceramic glaze yesterday at the craft studio.".to_string(),
            confidence: 0.95,
            status: "active".to_string(),
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: Vec::new(),
            auto_supersede: false,
        })
        .unwrap();

    let today_yesterday = (Utc::now().date_naive() - chrono::Duration::days(1))
        .format("%Y-%m-%d")
        .to_string();

    // Search for the inline-dated turn: must resolve yesterday = May 7, 2023 (2023-05-07).
    let res_inline = compile_context(
        &cfg,
        &CompileRequest {
            query: "When did Caroline go to the support group May 7 2023?".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("conv26".to_string()),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: true,
            rerank_mode: Some(RerankMode::RustHeuristic),
            length_penalty_mode: Some(LengthPenaltyMode::LegacyV032),
            pack_format: PackFormat::Markdown,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        res_inline.compiled_text.contains("yesterday = May 7, 2023 (2023-05-07)"),
        "expected inline-date resolution 2023-05-07, got:\n{}",
        res_inline.compiled_text
    );
    assert!(
        !res_inline.compiled_text.contains(&today_yesterday),
        "must NEVER stamp wall-clock yesterday ({today_yesterday}) onto neighbor or matched facts:\n{}",
        res_inline.compiled_text
    );

    // Search for the dateless fact: must NOT stamp synthetic wall-clock [resolved dates: ...].
    let res_dateless = compile_context(
        &cfg,
        &CompileRequest {
            query: "What did Alex buy at the craft studio?".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("conv26".to_string()),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        res_dateless.compiled_text.contains("ceramic glaze"),
        "expected dateless fact to be retrieved:\n{}",
        res_dateless.compiled_text
    );
    assert!(
        !res_dateless.compiled_text.contains("[resolved dates:"),
        "dateless valid_from=None fact must NOT receive synthetic resolved dates:\n{}",
        res_dateless.compiled_text
    );
    assert!(
        !res_dateless.compiled_text.contains(&today_yesterday),
        "dateless fact must NOT contain wall-clock date {today_yesterday}:\n{}",
        res_dateless.compiled_text
    );
}
