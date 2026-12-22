//! Tests for A6 / V05-R01 (`commit 2ca8ce6` `length_penalty` ablation instrumentation).

use serde_json::{Value, json};
use std::{fs, net::TcpListener, thread, time::Duration};
use tempfile::TempDir;
use thaladex_memory::{
    compiler::{
        self, CandidateItem, CompileRequest, LengthPenaltyMode, PackFormat, PackOptions,
        classify_length_penalty_intent, length_penalty_for_mode, resolve_length_penalty_mode,
    },
    config::Config,
    http, index, mcp,
    memory::{MemoryStore, NewEpisode, NewFact},
};

fn unique_words(prefix: &str, count: usize) -> String {
    (0..count)
        .map(|i| format!("{prefix}w{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn a6_length_penalty_curves_match_exact_v04_and_v032_formulas() {
    for t in [0usize, 20, 64, 256, 512] {
        let cur = length_penalty_for_mode(t, LengthPenaltyMode::CurrentV04, "any query");
        let expected_cur = (1.0 + (t as f64) / 256.0).powf(0.25);
        assert!((cur - expected_cur).abs() < 1e-12);

        let leg = length_penalty_for_mode(t, LengthPenaltyMode::LegacyV032, "any query");
        let expected_leg = (1.0 + (t as f64) / 64.0).sqrt();
        assert!((leg - expected_leg).abs() < 1e-12);

        if t > 0 {
            assert!(
                leg > cur,
                "legacy v0.3.2 penalty ({leg}) must exceed current v0.4 penalty ({cur}) at t={t}"
            );
        }
    }
}

#[test]
fn a6_intent_gated_classifier_separates_factual_from_long_evidence_queries() {
    for factual in [
        "What did Alice buy in May 2025?",
        "How many days passed between Bob's trip to Rome and his promotion?",
        "Where does Sarah's sister work now?",
        "Which database port does Echo use?",
        "When did Melanie adopt her dog?",
        "",
    ] {
        assert_eq!(
            classify_length_penalty_intent(factual),
            LengthPenaltyMode::LegacyV032,
            "expected LegacyV032 for factual/multi-hop query: {factual}"
        );
        assert_eq!(
            resolve_length_penalty_mode(LengthPenaltyMode::IntentGated, factual),
            LengthPenaltyMode::LegacyV032
        );
    }

    for long_evidence in [
        "List all dietary rules from the weekly plan.",
        "Compare the markdown table of GPU benchmarks.",
        "Follow the behavioral pattern rubric for this user.",
        "Enumerate every step in the deployment checklist.",
        "Give a detailed breakdown of the schema policy.",
        "Line 1: constraint alpha\nLine 2: constraint beta\nLine 3: constraint gamma\nLine 4: summarize",
    ] {
        assert_eq!(
            classify_length_penalty_intent(long_evidence),
            LengthPenaltyMode::CurrentV04,
            "expected CurrentV04 for long-evidence query: {long_evidence}"
        );
        assert_eq!(
            resolve_length_penalty_mode(LengthPenaltyMode::IntentGated, long_evidence),
            LengthPenaltyMode::CurrentV04
        );
    }

    // Long > 60-word instruction prompt automatically routes to CurrentV04.
    let long_prompt = (0..65)
        .map(|i| format!("constraint{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(
        classify_length_penalty_intent(&long_prompt),
        LengthPenaltyMode::CurrentV04
    );
}

#[test]
fn a6_modes_control_long_vs_concise_packing_and_preserve_v04_default_parity() {
    let build_cands = || {
        vec![
            CandidateItem {
                id: "fact:verbose".into(),
                kind: "fact".into(),
                citation: "episode:1#fact:1".into(),
                text: unique_words("verb", 120),
                raw_score: 1.0,
                source_group: "memory",
                pinned: false,
                superseded: false,
            },
            CandidateItem {
                id: "fact:short1".into(),
                kind: "fact".into(),
                citation: "episode:2#fact:2".into(),
                text: unique_words("sa", 20),
                raw_score: 0.72,
                source_group: "memory",
                pinned: false,
                superseded: false,
            },
            CandidateItem {
                id: "fact:short2".into(),
                kind: "fact".into(),
                citation: "episode:3#fact:3".into(),
                text: unique_words("sb", 20),
                raw_score: 0.70,
                source_group: "memory",
                pinned: false,
                superseded: false,
            },
            CandidateItem {
                id: "fact:short3".into(),
                kind: "fact".into(),
                citation: "episode:4#fact:4".into(),
                text: unique_words("sc", 20),
                raw_score: 0.68,
                source_group: "memory",
                pinned: false,
                superseded: false,
            },
        ]
    };

    let factual_q = "What did Alice buy in May?";
    let list_q = "List all items from the inventory table";

    // Default (None) must match CurrentV04 bit-for-bit.
    let resp_default = compiler::compile_candidates_with_options(
        factual_q,
        build_cands(),
        1600,
        0.72,
        PackFormat::Compact,
        &PackOptions::default(),
    );
    let resp_v04 = compiler::compile_candidates_with_options(
        factual_q,
        build_cands(),
        1600,
        0.72,
        PackFormat::Compact,
        &PackOptions {
            length_penalty_mode: Some(LengthPenaltyMode::CurrentV04),
            ..PackOptions::default()
        },
    );
    assert_eq!(resp_default.compiled_text, resp_v04.compiled_text);
    assert_eq!(resp_default.selected[0].id, "fact:verbose");

    // LegacyV032 prioritizes all 3 concise facts ahead of the verbose chunk.
    let resp_v032 = compiler::compile_candidates_with_options(
        factual_q,
        build_cands(),
        1600,
        0.72,
        PackFormat::Compact,
        &PackOptions {
            length_penalty_mode: Some(LengthPenaltyMode::LegacyV032),
            ..PackOptions::default()
        },
    );
    assert_eq!(resp_v032.selected[0].id, "fact:short1");
    assert_eq!(resp_v032.selected[1].id, "fact:short2");
    assert_eq!(resp_v032.selected[2].id, "fact:short3");

    // IntentGated selects LegacyV032 on factual_q and CurrentV04 on list_q.
    let resp_intent_factual = compiler::compile_candidates_with_options(
        factual_q,
        build_cands(),
        1600,
        0.72,
        PackFormat::Compact,
        &PackOptions {
            length_penalty_mode: Some(LengthPenaltyMode::IntentGated),
            ..PackOptions::default()
        },
    );
    assert_eq!(resp_intent_factual.compiled_text, resp_v032.compiled_text);

    let resp_intent_list = compiler::compile_candidates_with_options(
        list_q,
        build_cands(),
        1600,
        0.72,
        PackFormat::Compact,
        &PackOptions {
            length_penalty_mode: Some(LengthPenaltyMode::IntentGated),
            ..PackOptions::default()
        },
    );
    assert_eq!(resp_intent_list.selected[0].id, "fact:verbose");
}

#[test]
fn a6_config_toml_validation_and_http_mcp_overrides_work_without_breaking_compat() {
    assert_eq!(
        LengthPenaltyMode::parse_label("LEGACY_V032"),
        Some(LengthPenaltyMode::LegacyV032)
    );
    assert_eq!(
        LengthPenaltyMode::parse_label("intent"),
        Some(LengthPenaltyMode::IntentGated)
    );
    assert_eq!(
        LengthPenaltyMode::parse_label("current_v04"),
        Some(LengthPenaltyMode::CurrentV04)
    );
    assert_eq!(LengthPenaltyMode::parse_label("unknown"), None);
    assert_eq!(PackFormat::parse_label("markdown"), Some(PackFormat::Markdown));
    assert_eq!(PackFormat::parse_label("compact"), Some(PackFormat::Compact));

    // Existing v0.4 TOML (without new fields) still parses with deny_unknown_fields intact.
    let base_toml = r#"
vault_root = "./vault"
state_root = "./state"
model = "bge-small-en-v1.5"
endpoints = []
timeout_ms = 2000
hourly_seconds = 3600
bind = "127.0.0.1:5890"
"#;
    let parsed_base: Config = toml::from_str(base_toml).unwrap();
    assert_eq!(parsed_base.length_penalty_mode, None);
    assert_eq!(parsed_base.default_pack_format, None);
    assert_eq!(parsed_base.default_episode_decay, None);
    assert_eq!(
        parsed_base.effective_length_penalty_mode(),
        LengthPenaltyMode::CurrentV04
    );

    // New optional fields parse and validate bounds.
    let extended_toml = format!(
        "{base_toml}\nlength_penalty_mode = \"legacy_v032\"\ndefault_pack_format = \"markdown\"\ndefault_episode_decay = 1.0\n"
    );
    let parsed_ext: Config = toml::from_str(&extended_toml).unwrap();
    assert!(parsed_ext.validate().is_ok());
    assert_eq!(
        parsed_ext.length_penalty_mode,
        Some(LengthPenaltyMode::LegacyV032)
    );
    assert_eq!(parsed_ext.default_pack_format, Some(PackFormat::Markdown));
    assert_eq!(parsed_ext.default_episode_decay, Some(1.0));

    let mut bad_cfg = parsed_ext.clone();
    for bad_decay in [0.0, 1.05, f64::NAN] {
        bad_cfg.default_episode_decay = Some(bad_decay);
        assert!(bad_cfg.validate().is_err());
    }

    // End-to-end MCP & HTTP: config defaults apply when omitted; explicit JSON fields win.
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    let store = MemoryStore::open(&state).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "a6_e2e".into(),
            title: "Session".into(),
            content: "Session body".into(),
            source: "test".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Alice bought a cobalt telescope in May.".into(),
            confidence: 0.95,
            ..Default::default()
        })
        .unwrap();
    drop(store);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    let cfg = Config {
        vault_root: vault,
        state_root: state,
        bind: addr,
        length_penalty_mode: Some(LengthPenaltyMode::LegacyV032),
        default_pack_format: Some(PackFormat::Markdown),
        default_episode_decay: Some(1.0),
        ..Config::default()
    };
    index::build(&cfg).unwrap();

    // MCP omits pack_format -> inherits Config.default_pack_format (Markdown).
    let mcp_inherited = mcp::call(
        &cfg,
        "memory_compile_context",
        &json!({"query": "cobalt telescope", "corpus": "a6_e2e", "include_vault": false}),
    )
    .unwrap();
    assert_eq!(mcp_inherited["pack_format"], "markdown");

    // MCP specifies explicit pack_format=compact & length_penalty_mode=intent_gated -> wins.
    let mcp_override = mcp::call(
        &cfg,
        "memory_compile_context",
        &json!({
            "query": "cobalt telescope",
            "corpus": "a6_e2e",
            "include_vault": false,
            "pack_format": "compact",
            "length_penalty_mode": "intent_gated"
        }),
    )
    .unwrap();
    assert_eq!(mcp_override["pack_format"], "compact");

    // HTTP /v1/context/compile inherits Markdown when omitted and honors explicit Compact.
    let cfg_bg = cfg.clone();
    thread::spawn(move || {
        let _ = http::serve(cfg_bg);
    });
    let base = format!("http://{addr}");
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    for _ in 0..40 {
        if client.get(format!("{base}/health")).send().is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }

    let http_inherited: Value = client
        .post(format!("{base}/v1/context/compile"))
        .json(&json!({"query": "cobalt telescope", "corpus": "a6_e2e", "include_vault": false}))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(http_inherited["pack_format"], "markdown");

    let http_override: Value = client
        .post(format!("{base}/v1/context/compile"))
        .json(&json!({
            "query": "cobalt telescope",
            "corpus": "a6_e2e",
            "include_vault": false,
            "pack_format": "compact",
            "length_penalty_mode": "current_v04"
        }))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(http_override["pack_format"], "compact");

    // CompileRequest::resolve_options_with_config honors config defaults & request overrides.
    let req_default = CompileRequest {
        query: "cobalt".into(),
        ..CompileRequest::default()
    };
    let resolved = req_default.resolve_options_with_config(&cfg).unwrap();
    assert_eq!(resolved.length_penalty_mode, LengthPenaltyMode::LegacyV032);
    assert_eq!(resolved.episode_decay, 1.0);
}
