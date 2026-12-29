use serde_json::json;
use tempfile::TempDir;
use thaladex_memory::compiler::{CompileRequest, compile_context};
use thaladex_memory::config::Config;
use thaladex_memory::http;
use thaladex_memory::mcp;
use thaladex_memory::memory::{
    BatchEpisodeInput, BatchFactInput, BatchIngestRequest, MemoryStore,
};
use thaladex_memory::reader_state::{
    AdaptiveBudgetDecision, EffectiveThinking, compute_adaptive_evidence_budget,
    resolve_reader_state, resolved_reasoning_reserve_tokens,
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

fn base_state(thinking: EffectiveThinking, shared: bool) -> thaladex_memory::reader_state::ResolvedReaderState {
    resolve_reader_state(
        None,
        None,
        Some(thinking),
        None,
        None,
        None,
        None,
        8192,
        0,
        shared,
    )
    .unwrap()
}

#[test]
fn thinking_on_off_unknown_reasoning_reserve_distinct() {
    assert_eq!(
        resolved_reasoning_reserve_tokens(EffectiveThinking::On, false, 256),
        256
    );
    assert_eq!(
        resolved_reasoning_reserve_tokens(EffectiveThinking::Off, false, 256),
        0
    );
    let unknown = resolved_reasoning_reserve_tokens(EffectiveThinking::Unknown, false, 256);
    assert_eq!(unknown, 120);
    assert_ne!(unknown, 0);
    assert_eq!(
        resolved_reasoning_reserve_tokens(EffectiveThinking::Unknown, true, 256),
        0
    );
}

#[test]
fn explicit_small_ceiling_never_exceeded() {
    let state = base_state(EffectiveThinking::Off, true);
    let decision = compute_adaptive_evidence_budget(
        &state,
        16_384,
        200,
        512,
        0,
        800,
        Some(420),
        true,
    );
    assert!(decision.effective_budget <= 420);
    assert_eq!(decision.available_after_reserves, 16_384 - 200 - 512);
}

#[test]
fn adaptive_skips_pruning_when_candidates_fit_available() {
    let state = base_state(EffectiveThinking::Off, true);
    let decision = compute_adaptive_evidence_budget(
        &state,
        4096,
        500,
        256,
        0,
        400,
        None,
        true,
    );
    assert!(decision.pruning_skipped);
    assert!(decision.effective_budget >= 400);
    assert!(decision.adaptive_budget_applied);
}

#[test]
fn overflow_and_tiny_ctx_yields_zero_available_without_panic() {
    let state = base_state(EffectiveThinking::Unknown, false);
    let huge = compute_adaptive_evidence_budget(
        &state,
        usize::MAX,
        usize::MAX,
        1,
        0,
        10,
        None,
        true,
    );
    assert_eq!(huge.available_after_reserves, 0);

    let tiny = compute_adaptive_evidence_budget(&state, 8, 4, 4, 0, 10, None, true);
    assert_eq!(tiny.available_after_reserves, 0);
    assert_eq!(tiny.effective_budget, 0);
}

fn seed_adaptive_corpus(cfg: &Config) {
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let batch = BatchIngestRequest {
        episodes: vec![BatchEpisodeInput {
            layer: "project".to_string(),
            corpus: "adp_budget".to_string(),
            title: "Adaptive budget corpus".to_string(),
            content: "Compact memory lines for budgeting.".to_string(),
            source: "test".to_string(),
            facts: vec![
                BatchFactInput {
                    statement: "Alpha token line one for adaptive budgeting.".to_string(),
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
                    statement: "Beta token line two for adaptive budgeting.".to_string(),
                    confidence: 0.9,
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
                    statement: "Gamma token line three for adaptive budgeting.".to_string(),
                    confidence: 0.85,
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
            ..Default::default()
        }],
        facts: Vec::new(),
    };
    store.ingest_batch(&batch, None, &cfg.model).unwrap();
}

#[test]
fn compile_omits_adaptive_metadata_without_ctx_or_flag() {
    let tmp = TempDir::new().unwrap();
    let cfg = test_config(&tmp);
    seed_adaptive_corpus(&cfg);
    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "adaptive budgeting alpha beta gamma".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("adp_budget".to_string()),
            token_budget: 128,
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(resp.resolved_policy.get("adaptive_budget").is_none());
}

#[test]
fn compile_adaptive_round_trip_and_http_mcp_accept_params() {
    let tmp = TempDir::new().unwrap();
    let cfg = test_config(&tmp);
    seed_adaptive_corpus(&cfg);

    let tight = compile_context(
        &cfg,
        &CompileRequest {
            query: "adaptive budgeting alpha beta gamma".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("adp_budget".to_string()),
            token_budget: 64,
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap();

    let adaptive = compile_context(
        &cfg,
        &CompileRequest {
            query: "adaptive budgeting alpha beta gamma".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("adp_budget".to_string()),
            token_budget: 64,
            adaptive_budget: true,
            context_window_tokens: Some(8192),
            used_prompt_tokens: Some(100),
            generation_reserve: Some(200),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(adaptive.selected.len() >= tight.selected.len());
    let meta = adaptive.resolved_policy.get("adaptive_budget").expect("adaptive metadata");
    assert_eq!(meta["adaptive_budget_applied"], json!(true));
    assert!(meta.get("effective_budget").is_some());
    assert!(meta.get("available_after_reserves").is_some());

    let capped = compile_context(
        &cfg,
        &CompileRequest {
            query: "adaptive budgeting alpha beta gamma".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("adp_budget".to_string()),
            token_budget: 64,
            adaptive_budget: true,
            context_window_tokens: Some(8192),
            evidence_budget_ceiling: Some(420),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap();
    let cap_meta = capped.resolved_policy["adaptive_budget"].as_object().unwrap();
    assert!(cap_meta["effective_budget"].as_u64().unwrap() <= 420);

    let mcp_json = mcp::call(
        &cfg,
        "memory_compile_context",
        &json!({
            "query": "adaptive budgeting alpha beta gamma",
            "layer": "project",
            "corpus": "adp_budget",
            "token_budget": 512,
            "ctx_size": 4096,
            "adaptive_budget": true,
            "used_prompt_tokens": 50,
            "generation_reserve": 128,
            "include_vault": false,
            "include_core_blocks": false,
            "expand_neighbors": false
        }),
    )
    .unwrap();
    assert!(mcp_json.get("resolved_policy").is_none() || mcp_json["token_budget"].is_number());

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
    let base = format!("http://{addr}");
    let client = reqwest::blocking::Client::new();
    let http_resp: serde_json::Value = client
        .post(format!("{base}/v1/context/compile"))
        .json(&json!({
            "query": "adaptive budgeting alpha beta gamma",
            "layer": "project",
            "corpus": "adp_budget",
            "context_window_tokens": 6000,
            "adaptive_budget": true,
            "generation_reserve": 256,
            "include_vault": false,
            "include_core_blocks": false
        }))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    let _ = tx_stop.send(());
    assert_eq!(
        http_resp["resolved_policy"]["adaptive_budget"]["adaptive_budget_applied"],
        json!(true)
    );
    assert!(http_resp["token_budget"].as_u64().unwrap() >= 64);
}

#[test]
fn adaptive_evidence_ceiling_16_never_raises_token_budget_above_16() {
    let tmp = TempDir::new().unwrap();
    let cfg = test_config(&tmp);
    seed_adaptive_corpus(&cfg);
    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "adaptive budgeting alpha beta gamma".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("adp_budget".to_string()),
            token_budget: 64,
            adaptive_budget: true,
            context_window_tokens: Some(8192),
            evidence_budget_ceiling: Some(16),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(resp.token_budget <= 16);
}

#[test]
fn adaptive_tiny_ctx_publishes_zero_token_budget_not_floor_64() {
    let tmp = TempDir::new().unwrap();
    let cfg = test_config(&tmp);
    seed_adaptive_corpus(&cfg);
    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "adaptive budgeting alpha beta gamma".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("adp_budget".to_string()),
            token_budget: 64,
            adaptive_budget: true,
            context_window_tokens: Some(8),
            used_prompt_tokens: Some(4),
            generation_reserve: Some(4),
            include_vault: false,
            include_core_blocks: false,
            expand_neighbors: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(resp.token_budget, 0);
}

#[test]
fn adaptive_decision_serializes_expected_fields() {
    let d = AdaptiveBudgetDecision {
        adaptive_budget_applied: true,
        effective_budget: 512,
        available_after_reserves: 600,
        generation_reserve: 100,
        reasoning_reserve: 120,
        pruning_skipped: true,
    };
    let v = serde_json::to_value(d).unwrap();
    assert_eq!(v["pruning_skipped"], json!(true));
    assert_eq!(v["reasoning_reserve"], json!(120));
}