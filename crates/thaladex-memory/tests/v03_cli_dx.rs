use serde_json::{Value, json};
use std::{
    fs,
    net::{Ipv4Addr, SocketAddr},
    os::unix::fs::{PermissionsExt, symlink},
    process::Command,
};
use tempfile::TempDir;
use thaladex_memory::{
    config::{Config, McpProfile},
    demo::{self, DEMO_HISTORICAL_AS_OF},
    index, mcp,
    memory::MemoryStore,
    scenes,
};

const BIN: &str = env!("CARGO_BIN_EXE_thaladex-memory");

#[test]
fn cli_init_creates_secure_workspace_refuses_overwrite_and_builds_index_and_ledger() {
    let parent = TempDir::new().expect("tempdir");
    let ws = parent.path().join("my-workspace");

    // 1. Initial `init <dir>`
    let out = Command::new(BIN)
        .args(["init", ws.to_str().unwrap()])
        .output()
        .expect("run init");
    assert!(
        out.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let summary: Value = serde_json::from_slice(&out.stdout).expect("parse init JSON");
    assert_eq!(summary["overwritten"], Value::Bool(false));
    assert_eq!(summary["welcome_created"], Value::Bool(true));

    let next_steps = summary["next_steps"]
        .as_array()
        .expect("next_steps array");
    let joined_steps: String = next_steps
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined_steps.contains("serve-http"));
    assert!(joined_steps.contains("serve"));
    assert!(joined_steps.contains("verify-ledger"));

    // 2. Check permissions: config.toml (0600) and state/ (0700)
    let config_path = ws.join("config.toml");
    let state_dir = ws.join("state");
    let welcome_path = ws.join("vault").join("welcome.md");
    assert!(config_path.is_file());
    assert!(state_dir.is_dir());
    assert!(welcome_path.is_file());

    let cfg_mode = fs::metadata(&config_path).unwrap().permissions().mode() & 0o777;
    let state_mode = fs::metadata(&state_dir).unwrap().permissions().mode() & 0o777;
    assert_eq!(cfg_mode, 0o600, "config.toml must be 0600");
    assert_eq!(state_mode, 0o700, "state/ must be 0700");

    let welcome = fs::read_to_string(&welcome_path).unwrap();
    assert!(welcome.starts_with("---\n"));
    assert!(welcome.contains("[["));

    // 3. Second `init <dir>` without --force must fail
    let second = Command::new(BIN)
        .args(["init", ws.to_str().unwrap()])
        .output()
        .expect("run second init");
    assert!(!second.status.success(), "init must refuse overwrite without --force");
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert!(stderr.contains("--force"), "stderr should hint --force: {stderr}");

    // 4. Customize welcome.md, then run `init <dir> --force`
    let custom_welcome = format!("{welcome}\nCustom operator line.\n");
    fs::write(&welcome_path, &custom_welcome).unwrap();

    let forced = Command::new(BIN)
        .args(["init", ws.to_str().unwrap(), "--force"])
        .output()
        .expect("run forced init");
    assert!(
        forced.status.success(),
        "forced init failed: {}",
        String::from_utf8_lossy(&forced.stderr)
    );
    let forced_summary: Value = serde_json::from_slice(&forced.stdout).expect("parse forced JSON");
    assert_eq!(forced_summary["overwritten"], Value::Bool(true));
    assert_eq!(forced_summary["welcome_created"], Value::Bool(false));
    assert_eq!(fs::read_to_string(&welcome_path).unwrap(), custom_welcome);
    assert_eq!(
        fs::metadata(&config_path).unwrap().permissions().mode() & 0o777,
        0o600
    );

    // 5. Generated config.toml loads cleanly and passes index::build + CLI index + CLI verify-ledger
    let cfg = Config::load(&config_path).expect("load generated config");
    assert!(cfg.endpoints.is_empty());
    assert_eq!(cfg.bind, "127.0.0.1:5890".parse::<SocketAddr>().unwrap());
    assert_eq!(cfg.mcp_profile, McpProfile::Full);

    let built = index::build(&cfg).expect("index::build on initialized workspace");
    assert_eq!(built.pages.len(), 1);

    let idx_out = Command::new(BIN)
        .args([config_path.to_str().unwrap(), "index"])
        .output()
        .expect("run CLI index");
    assert!(
        idx_out.status.success(),
        "CLI index failed: {}",
        String::from_utf8_lossy(&idx_out.stderr)
    );

    let ledger_out = Command::new(BIN)
        .args([config_path.to_str().unwrap(), "verify-ledger"])
        .output()
        .expect("run CLI verify-ledger");
    assert!(
        !ledger_out.status.success(),
        "empty ledger must fail closed on CLI verify-ledger"
    );
    let ledger_json: Value = serde_json::from_slice(&ledger_out.stdout).expect("parse ledger JSON");
    assert_eq!(ledger_json["ok"], Value::Bool(false));
    assert_eq!(ledger_json["status"], Value::String("empty".to_string()));

    // 6. Default directory when DIR is omitted (`./thaladex-workspace`)
    let default_cwd = TempDir::new().expect("default cwd");
    let default_out = Command::new(BIN)
        .arg("init")
        .current_dir(default_cwd.path())
        .output()
        .expect("run default init");
    assert!(
        default_out.status.success(),
        "default init failed: {}",
        String::from_utf8_lossy(&default_out.stderr)
    );
    assert!(default_cwd.path().join("thaladex-workspace/config.toml").is_file());

    // 7. Symlink rejection on target config.toml (both with and without --force)
    let sym_ws = parent.path().join("symlink-ws");
    fs::create_dir_all(&sym_ws).unwrap();
    let victim = parent.path().join("victim.toml");
    fs::write(&victim, "original-content").unwrap();
    symlink(&victim, sym_ws.join("config.toml")).unwrap();

    for extra in [&[][..], &["--force"][..]] {
        let mut cmd = Command::new(BIN);
        cmd.arg("init").arg(sym_ws.to_str().unwrap());
        cmd.args(extra);
        let res = cmd.output().expect("run symlink init");
        assert!(!res.status.success(), "init must reject symlink config.toml");
    }
    assert_eq!(fs::read_to_string(&victim).unwrap(), "original-content");
}

#[test]
fn cli_demo_seed_only_runs_end_to_end_and_supports_bitemporal_time_travel() {
    // 1. End-to-end binary test with `--seed-only`
    let out = Command::new(BIN)
        .args(["demo", "--seed-only"])
        .output()
        .expect("run demo --seed-only");
    assert!(
        out.status.success(),
        "demo --seed-only failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let summary: Value = serde_json::from_slice(&out.stdout).expect("parse demo JSON");
    assert_eq!(summary["mode"], "seed-only");
    assert_eq!(summary["vault_pages"], 3);
    assert_eq!(summary["foresight"], 2);
    assert_eq!(summary["trajectories"], 2);
    assert_eq!(summary["ledger_ok"], Value::Bool(true));
    assert!(summary["ledger_entries"].as_u64().unwrap() > 0);
    assert!(summary["scenes"].as_u64().unwrap() >= 1);
    assert!(summary["episodes"].as_u64().unwrap() >= 3);
    assert!(summary["facts"].as_u64().unwrap() >= 3);

    let core_blocks = summary["core_blocks"].as_array().unwrap();
    assert!(
        core_blocks
            .iter()
            .any(|v| v.as_str() == Some("operator_preferences"))
    );

    let compiled = &summary["compiled_context"];
    assert!(compiled["selected_count"].as_u64().unwrap() > 0);
    assert!(compiled["tokens_used"].as_u64().unwrap() > 0);
    assert!(
        compiled["tokens_used"].as_u64().unwrap() <= compiled["token_budget"].as_u64().unwrap()
    );
    assert!(!compiled["compiled_text"].as_str().unwrap().trim().is_empty());

    // 2. Reject invalid / 0 / non-loopback port specs
    for bad_port in ["0", "0.0.0.0:15830", "not-a-port"] {
        let bad = Command::new(BIN)
            .args(["demo", "--port", bad_port, "--seed-only"])
            .output()
            .expect("run bad demo port");
        assert!(
            !bad.status.success(),
            "demo should reject --port {bad_port}"
        );
    }

    // 3. Direct seed check: verify bi-temporal as_of time-travel and Bayesian trajectory stats
    let dir = TempDir::new().expect("tempdir");
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).unwrap();

    let cfg = Config {
        vault_root: fs::canonicalize(&vault).unwrap(),
        state_root: fs::canonicalize(&state).unwrap(),
        endpoints: Vec::new(),
        bind: SocketAddr::from((Ipv4Addr::LOCALHOST, 15831)),
        ..Config::default()
    };
    let seeded = demo::seed_demo_workspace(&cfg).expect("seed_demo_workspace");
    assert!(seeded.ledger_ok);
    assert!(seeded.scenes >= 1);
    assert_eq!(seeded.foresight, 2);
    assert_eq!(seeded.trajectories, 2);

    let store = MemoryStore::open(&cfg.state_root).expect("open seeded store");
    let historical = store
        .search_records_hybrid(
            "Helios Router Valkey Cache",
            None,
            None,
            Some("default"),
            Some(DEMO_HISTORICAL_AS_OF),
            10,
        )
        .expect("historical as_of search");
    assert!(
        historical
            .iter()
            .any(|h| h["record_type"] == "fact" && h["id"].as_i64() == Some(seeded.superseded_fact_id)),
        "as_of={DEMO_HISTORICAL_AS_OF} should surface historical superseded fact"
    );
    assert!(
        !historical
            .iter()
            .any(|h| h["record_type"] == "fact" && h["id"].as_i64() == Some(seeded.current_fact_id)),
        "as_of={DEMO_HISTORICAL_AS_OF} must not surface future superseding fact"
    );

    let current = store
        .search_records_hybrid(
            "Helios Router Valkey Cache",
            None,
            None,
            Some("default"),
            None,
            10,
        )
        .expect("current search");
    assert!(
        current
            .iter()
            .any(|h| h["record_type"] == "fact" && h["id"].as_i64() == Some(seeded.current_fact_id)),
        "current search should surface active superseding fact"
    );

    let trajectories =
        scenes::list_trajectories(store.connection(), Some("default"), 10).expect("list trajs");
    assert_eq!(trajectories.len(), 2);
    for t in &trajectories {
        assert!(t.success_count > 0);
        assert!(t.confidence > 0.0 && t.confidence < 1.0);
    }
}

#[test]
fn mcp_profile_lean_exposes_five_essential_tools_and_full_exposes_twenty_one() {
    let dir = TempDir::new().expect("tempdir");
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).unwrap();

    let vault_canon = fs::canonicalize(&vault).unwrap();
    let state_canon = fs::canonicalize(&state).unwrap();

    // 1. Default full profile -> 21 tools
    let full_cfg = Config {
        vault_root: vault_canon.clone(),
        state_root: state_canon.clone(),
        endpoints: Vec::new(),
        ..Config::default()
    };
    assert_eq!(full_cfg.mcp_profile, McpProfile::Full);

    let list_req = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"});
    let full_resp = mcp::dispatch(&full_cfg, &list_req).expect("full tools/list");
    let full_tools = full_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(full_tools.len(), 21);
    assert_eq!(mcp::tools().as_array().unwrap().len(), 21);

    // 2. Lean profile loaded via TOML -> exactly 5 essential tools
    let lean_toml_path = dir.path().join("lean.toml");
    let lean_toml = format!(
        "vault_root = {}\nstate_root = {}\nmodel = \"bge-small-en-v1.5\"\nendpoints = []\ntimeout_ms = 2000\nhourly_seconds = 3600\nbind = \"127.0.0.1:5890\"\nmcp_profile = \"lean\"\n",
        toml::Value::String(vault_canon.to_str().unwrap().to_string()),
        toml::Value::String(state_canon.to_str().unwrap().to_string()),
    );
    fs::write(&lean_toml_path, lean_toml).unwrap();
    let lean_cfg = Config::load(&lean_toml_path).expect("load lean config");
    assert_eq!(lean_cfg.mcp_profile, McpProfile::Lean);

    let lean_resp = mcp::dispatch(&lean_cfg, &list_req).expect("lean tools/list");
    let lean_tools = lean_resp["result"]["tools"].as_array().unwrap();
    let lean_names: Vec<&str> = lean_tools
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(
        lean_names,
        vec![
            "memory_compile_context",
            "memory_add_episode",
            "memory_foresight",
            "memory_trajectories",
            "memory_sleep",
        ]
    );

    // 3. Verify sharpened memory_compile_context description
    let compile_tool = lean_tools
        .iter()
        .find(|t| t["name"] == "memory_compile_context")
        .expect("memory_compile_context present");
    let desc = compile_tool["description"].as_str().unwrap();
    assert_eq!(
        desc,
        "Start here before answering: compiles a single token-budgeted context pack from Core Blocks, active Foresight reminders, Memory Scenes, Procedural Trajectories, hybrid Facts/Episodes, and Vault docs with citations and why_dropped diagnostics."
    );

    // 4. Verify tools/call continues working cleanly under lean profile
    index::build(&lean_cfg).expect("build empty index");
    let call_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "memory_verify_ledger",
            "arguments": {}
        }
    });
    let call_resp = mcp::dispatch(&lean_cfg, &call_req).expect("tools/call response");
    assert_eq!(call_resp["result"]["isError"], Value::Bool(false));
}
