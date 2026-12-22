#![forbid(unsafe_code)]

use rusqlite::{Connection, params};
use serde_json::{Value, json};
use std::fs;
use std::process::Command;
use std::sync::Arc;
use tempfile::TempDir;
use thaladex_memory::{
    compiler::{
        self, CandidateItem, CompileRequest, MAX_TOKEN_BUDGET, MIN_TOKEN_BUDGET, PackFormat,
        compile_candidates, compile_context, estimate_tokens,
    },
    config::Config,
    http, index,
    ledger::{GENESIS_PREV_HASH, ensure_ledger_columns, verify_ledger},
    mcp,
    memory::{MemoryStore, NewEpisode, NewFact, UpsertMemoryBlock},
    scenes::{self, DEFAULT_TEMPORAL_WINDOW_SECS, NewForesightState, RecordTrajectoryRequest},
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

fn write_config_toml(dir: &TempDir, cfg: &Config) -> std::path::PathBuf {
    let path = dir.path().join("config.json");
    fs::write(&path, serde_json::to_string_pretty(cfg).unwrap()).unwrap();
    path
}

fn spawn_test_http_server(cfg: Config) -> (String, std::thread::JoinHandle<()>) {
    let router = http::router(cfg).unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let listener = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let handle = std::thread::spawn(move || {
        rt.block_on(async move {
            let _ = axum::serve(listener, router).await;
        });
    });
    std::thread::sleep(std::time::Duration::from_millis(40));
    (base, handle)
}

#[test]
fn compiler_enforces_strict_token_budget_and_clamping() {
    let topics = [
        "Beacon reverse proxy terminates ACME TLS certificates for loopback web dashboards on port 443.",
        "Echo workstation hosts an RTX 3060 graphics card with 12 gigabytes VRAM and Blender LTS rendering.",
        "Warp worker executes quantized embedding jobs with aggressive thermal fan curves and 125 watt limit.",
        "Columbus cloud adapter tracks pod spend ledgers and enforces orphan container cleanup automatically.",
        "Streamline orchestrates multi-agent requirements through design, implementation, and verification phases.",
        "SQLite write-ahead logging preserves durability across abrupt process termination without corruption.",
        "Bi-temporal fact graphs resolve historical point-in-time queries using canonical UTC RFC 3339 timestamps.",
        "Deterministic secret redaction blocks API keys and private PEM headers prior to database persistence.",
    ];
    let mut candidates = Vec::new();
    for (i, text) in topics.iter().enumerate() {
        candidates.push(CandidateItem {
            id: format!("fact:{i}"),
            kind: "fact".into(),
            citation: format!("fact:{i}"),
            text: (*text).to_string(),
            raw_score: 1.0 - (i as f64) * 0.08,
            source_group: "memory",
            pinned: false,
            superseded: false,
        });
    }

    // Tight budget (clamped to MIN_TOKEN_BUDGET = 64 when 16 is passed).
    let tight = compile_candidates("telemetry checkpoint", candidates.clone(), 16, 0.72, PackFormat::Markdown);
    assert_eq!(tight.token_budget, MIN_TOKEN_BUDGET);
    assert!(tight.tokens_used <= tight.token_budget);
    assert_eq!(
        tight.tokens_used,
        tight.selected.iter().map(|s| s.tokens).sum::<usize>()
    );
    assert!(!tight.selected.is_empty());
    assert!(
        tight.dropped.iter().any(|d| d.why_dropped == "budget_exceeded"),
        "expected budget_exceeded drops under tight budget"
    );
    assert!(tight.budget_utilization > 0.0 && tight.budget_utilization <= 1.0);
    assert!(tight.why_empty.is_none());

    // Upper clamp check.
    let huge = compile_candidates("telemetry", candidates, 500_000, 0.72, PackFormat::Markdown);
    assert_eq!(huge.token_budget, MAX_TOKEN_BUDGET);
    assert!(huge.tokens_used <= huge.token_budget);
    assert_eq!(estimate_tokens(""), 0);
    assert_eq!(estimate_tokens("   \n\t "), 0);
    assert!(estimate_tokens("hello world") >= 2);
}

#[test]
fn compiler_suppresses_near_duplicates_superseded_and_empty_items() {
    let candidates = vec![
        CandidateItem {
            id: "fact:1".into(),
            kind: "fact".into(),
            citation: "fact:1".into(),
            text: "NUC controller runs Diffuser router on loopback port 5820 with Beacon reverse proxy.".into(),
            raw_score: 0.95,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:2".into(),
            kind: "fact".into(),
            citation: "fact:2".into(),
            text: "NUC controller runs Diffuser router on loopback port 5820 with Beacon reverse proxy today.".into(),
            raw_score: 0.92,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:3".into(),
            kind: "fact".into(),
            citation: "fact:3".into(),
            text: "Echo GPU node hosts RTX 3060 12GB with 130W power cap and Blender LTS.".into(),
            raw_score: 0.78,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:4".into(),
            kind: "fact".into(),
            citation: "fact:4".into(),
            text: "Legacy port 8080 was retired after migration.".into(),
            raw_score: 0.99,
            source_group: "memory",
            pinned: false,
            superseded: true,
        },
        CandidateItem {
            id: "fact:5".into(),
            kind: "fact".into(),
            citation: "fact:5".into(),
            text: "   \t  ".into(),
            raw_score: 0.50,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
    ];

    let resp = compile_candidates("Diffuser NUC Echo", candidates, 512, 0.72, PackFormat::Markdown);
    let selected_ids: Vec<&str> = resp.selected.iter().map(|s| s.id.as_str()).collect();
    assert!(selected_ids.contains(&"fact:1"));
    assert!(selected_ids.contains(&"fact:3"));
    assert!(!selected_ids.contains(&"fact:2"), "near-duplicate must be suppressed");
    assert!(!selected_ids.contains(&"fact:4"), "superseded must be skipped");
    assert!(!selected_ids.contains(&"fact:5"), "empty item must be skipped");

    let drop_reason = |id: &str| {
        resp.dropped
            .iter()
            .find(|d| d.id == id)
            .map(|d| d.why_dropped.as_str())
    };
    assert_eq!(drop_reason("fact:2"), Some("redundant"));
    assert_eq!(drop_reason("fact:4"), Some("superseded"));
    assert_eq!(drop_reason("fact:5"), Some("empty"));
    assert!(resp.diversity_score > 0.75, "selected items should be diverse: {}", resp.diversity_score);

    // Empty pool reports why_empty cleanly.
    let empty_resp = compile_candidates("nothing", Vec::new(), 256, 0.72, PackFormat::Markdown);
    assert!(empty_resp.selected.is_empty());
    assert_eq!(empty_resp.tokens_used, 0);
    assert_eq!(empty_resp.why_empty.as_deref(), Some("no_candidates"));
}

#[test]
fn compiler_supports_markdown_xml_and_json_formats_and_bi_temporal_as_of() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);

    fs::write(
        cfg.vault_root.join("ops.md"),
        "# Operations\nBeacon serves TLS on port 443 for <internal> & \"local\" apps.\n",
    )
    .unwrap();
    index::build(&cfg).unwrap();

    let store = MemoryStore::open(&cfg.state_root).unwrap();
    store
        .set_memory_block(&UpsertMemoryBlock {
            namespace: "fleet".into(),
            block_key: "rules".into(),
            content: "Always bind dashboards to 127.0.0.1 and route via Beacon.".into(),
            max_chars: None,
            expected_version: None,
        })
        .unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "fleet".into(),
            title: "Router update".into(),
            content: "Beacon TLS routing migration timeline.".into(),
            source: "test".into(),
        })
        .unwrap();

    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Beacon frontend uses nginx reverse proxy.".into(),
            subject: Some("Beacon".into()),
            predicate: Some("frontend".into()),
            object: Some("nginx".into()),
            valid_from: Some("2026-01-01T00:00:00Z".into()),
            ..Default::default()
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Beacon frontend uses native Rust ACME edge.".into(),
            subject: Some("Beacon".into()),
            predicate: Some("frontend".into()),
            object: Some("native Rust ACME edge".into()),
            valid_from: Some("2026-06-01T00:00:00Z".into()),
            auto_supersede: true,
            ..Default::default()
        })
        .unwrap();

    for format in [
        PackFormat::Markdown,
        PackFormat::Xml,
        PackFormat::Json,
        PackFormat::Compact,
    ] {
        let resp = compile_context(
            &cfg,
            &CompileRequest {
                query: "Beacon frontend TLS".into(),
                token_budget: 1024,
                diversity_lambda: 0.72,
                corpus: Some("fleet".into()),
                include_core_blocks: true,
                include_vault: true,
                pack_format: format,
                ..CompileRequest::default()
            },
        )
        .unwrap();
        assert!(resp.tokens_used <= resp.token_budget);
        assert!(resp.selected.iter().any(|s| s.kind == "core_block"));
        assert!(
            resp.selected
                .iter()
                .any(|s| s.text.contains("native Rust ACME edge"))
        );
        // Superseded fact must not appear in current-time selected output.
        assert!(
            !resp.selected.iter().any(|s| s.text.contains("nginx reverse proxy"))
        );

        match format {
            PackFormat::Markdown => {
                assert!(resp.compiled_text.contains("# Compiled Context"));
                assert!(resp.compiled_text.contains("block:fleet:rules@v1"));
            }
            PackFormat::Xml => {
                assert!(resp.compiled_text.starts_with("<compiled_context "));
                assert!(resp.compiled_text.trim_end().ends_with("</compiled_context>"));
                assert!(resp.compiled_text.contains("<item "));
            }
            PackFormat::Json => {
                let parsed: Value = serde_json::from_str(&resp.compiled_text).unwrap();
                assert_eq!(parsed["tokens_used"].as_u64().unwrap() as usize, resp.tokens_used);
                assert_eq!(parsed["items"].as_array().unwrap().len(), resp.selected.len());
            }
            PackFormat::Compact => {
                assert!(resp.compiled_text.starts_with("[1] "));
                assert!(!resp.compiled_text.contains("# Compiled Context"));
                assert!(!resp.compiled_text.contains("block:fleet:rules@v1"));
                for (i, item) in resp.selected.iter().enumerate() {
                    let entry = format!("[{}] {}", i + 1, item.text.trim());
                    assert!(resp.compiled_text.contains(&entry));
                }
            }
        }
    }

    // XML escaping check on vault content with < > & "
    let xml_vault = compile_context(
        &cfg,
        &CompileRequest {
            query: "Beacon serves TLS".into(),
            token_budget: 1024,
            include_core_blocks: false,
            include_vault: true,
            pack_format: PackFormat::Xml,
            ..CompileRequest::default()
        },
    )
    .unwrap();
    assert!(xml_vault.compiled_text.contains("&lt;internal&gt; &amp; &quot;local&quot;"));

    // Historical as_of time-travel must select the nginx fact valid in March 2026!
    let past = compile_context(
        &cfg,
        &CompileRequest {
            query: "Beacon frontend".into(),
            token_budget: 512,
            as_of: Some("2026-03-01T00:00:00Z".into()),
            corpus: Some("fleet".into()),
            include_core_blocks: false,
            include_vault: false,
            pack_format: PackFormat::Markdown,
            ..CompileRequest::default()
        },
    )
    .unwrap();
    assert!(
        past.selected
            .iter()
            .any(|s| s.text.contains("nginx reverse proxy")),
        "historical as_of should include the fact active at that timestamp"
    );
}

#[test]
fn ledger_valid_chain_legacy_migration_and_tamper_detection() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);

    // 1. Seed a legacy v5-like folio_audit table WITHOUT prev_hash / entry_hash columns.
    let db_path = MemoryStore::db_path(&cfg.state_root);
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE folio_audit (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 ts TEXT NOT NULL,
                 action TEXT NOT NULL,
                 layer TEXT NOT NULL,
                 corpus TEXT NOT NULL,
                 entity_id TEXT NOT NULL,
                 summary TEXT NOT NULL
             );
             INSERT INTO folio_audit(ts, action, layer, corpus, entity_id, summary)
             VALUES ('2026-01-01T00:00:00Z', 'legacy_init', 'semantic', 'default', 'ep:1', 'Legacy row 1');
             INSERT INTO folio_audit(ts, action, layer, corpus, entity_id, summary)
             VALUES ('2026-01-01T00:01:00Z', 'legacy_write', 'semantic', 'default', 'ep:2', 'Legacy row 2');
             PRAGMA user_version = 5;",
        )
        .unwrap();
        // Calling verify_ledger before migration handles missing columns cleanly.
        let pre = verify_ledger(&conn).unwrap();
        assert!(!pre.ok);
        assert_eq!(pre.status, "unchained");
        assert_eq!(pre.total_entries, 2);
        assert_eq!(pre.legacy_unchained_entries, 2);
        assert_eq!(pre.chained_entries, 0);
        // Idempotent ensure_ledger_columns check.
        ensure_ledger_columns(&conn).unwrap();
        ensure_ledger_columns(&conn).unwrap();
    }

    // 2. Open MemoryStore (migrates to v6 cleanly) and write multiple new chained entries.
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "audit".into(),
            title: "Ledger test".into(),
            content: "Hash chain verification run.".into(),
            source: "test".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Audit ledger uses SHA-256 hash chaining.".into(),
            ..Default::default()
        })
        .unwrap();
    store
        .record_audit("manual_check", "semantic", "audit", "check:1", "Manual audit checkpoint")
        .unwrap();

    let v_ok = store.verify_ledger().unwrap();
    assert!(v_ok.first_broken_seq.is_none(), "expected intact chain links: {v_ok:?}");
    assert_eq!(v_ok.status, "partial");
    assert_eq!(v_ok.legacy_unchained_entries, 2);
    assert_eq!(v_ok.chained_entries, 3);
    assert_eq!(v_ok.total_entries, 5);
    assert!(v_ok.head_hash.as_ref().is_some_and(|h| h.len() == 64));
    assert_eq!(v_ok.first_broken_seq, None);
    assert!(v_ok.reason.as_deref().unwrap_or("").contains("legacy unchained prefix"));

    // Check genesis marker on first chained row (seq 3).
    {
        let conn = Connection::open(&db_path).unwrap();
        let prev3: String = conn
            .query_row("SELECT prev_hash FROM folio_audit WHERE id = 3", [], |r| r.get(0))
            .unwrap();
        assert_eq!(prev3, GENESIS_PREV_HASH);
    }

    // 3. Tamper detection (a): UPDATE payload on row 4 -> ok == false, first_broken_seq == Some(4).
    {
        let conn = Connection::open(&db_path).unwrap();
        let orig_summary: String = conn
            .query_row("SELECT summary FROM folio_audit WHERE id = 4", [], |r| r.get(0))
            .unwrap();
        conn.execute(
            "UPDATE folio_audit SET summary = 'TAMPERED PAYLOAD' WHERE id = 4",
            [],
        )
        .unwrap();
        let v_tampered = verify_ledger(&conn).unwrap();
        assert!(!v_tampered.ok);
        assert_eq!(v_tampered.first_broken_seq, Some(4));
        assert!(v_tampered.reason.is_some());

        // Restore row 4 summary, verify valid again.
        conn.execute(
            "UPDATE folio_audit SET summary = ?1 WHERE id = 4",
            params![orig_summary],
        )
        .unwrap();
        assert!(verify_ledger(&conn).unwrap().first_broken_seq.is_none());

        // 4. Tamper detection (b): tampering entry_hash on row 3 -> first_broken_seq == Some(3).
        let orig_hash3: String = conn
            .query_row("SELECT entry_hash FROM folio_audit WHERE id = 3", [], |r| r.get(0))
            .unwrap();
        conn.execute(
            "UPDATE folio_audit SET entry_hash = 'deadbeef' WHERE id = 3",
            [],
        )
        .unwrap();
        let v_bad_hash = verify_ledger(&conn).unwrap();
        assert!(!v_bad_hash.ok);
        assert_eq!(v_bad_hash.first_broken_seq, Some(3));
        conn.execute(
            "UPDATE folio_audit SET entry_hash = ?1 WHERE id = 3",
            params![orig_hash3],
        )
        .unwrap();
        assert!(verify_ledger(&conn).unwrap().first_broken_seq.is_none());

        // 5. Tamper detection (c): DELETE middle chained row (id = 4) -> breaks linkage at id = 5!
        conn.execute("DELETE FROM folio_audit WHERE id = 4", [])
            .unwrap();
        let v_deleted = verify_ledger(&conn).unwrap();
        assert!(!v_deleted.ok);
        assert_eq!(v_deleted.first_broken_seq, Some(5));
        assert!(v_deleted.reason.is_some());
    }
}

#[test]
fn ledger_concurrent_writers_preserve_unbroken_hash_chain() {
    let dir = TempDir::new().unwrap();
    let state_root = Arc::new(dir.path().join("state"));
    // Initialize schema once before concurrent hammer.
    let _init = MemoryStore::open(&state_root).unwrap();

    let threads = 8usize;
    let ops_per_thread = 15usize;
    let mut handles = Vec::with_capacity(threads);

    for tid in 0..threads {
        let root = Arc::clone(&state_root);
        handles.push(std::thread::spawn(move || {
            let store = MemoryStore::open(&root).unwrap();
            for op in 0..ops_per_thread {
                if op % 3 == 0 {
                    let ep = store
                        .add_episode(&NewEpisode {
                            layer: "episodic".into(),
                            corpus: "concurrent".into(),
                            title: format!("T{tid}-E{op}"),
                            content: format!("Concurrent content from thread {tid} op {op}."),
                            source: "stress".into(),
                        })
                        .unwrap();
                    store
                        .add_fact(&NewFact {
                            episode_id: ep.id,
                            statement: format!("Thread {tid} recorded fact {op}."),
                            ..Default::default()
                        })
                        .unwrap();
                } else {
                    store
                        .record_audit(
                            "concurrent_audit",
                            "episodic",
                            "concurrent",
                            &format!("t{tid}:op{op}"),
                            &format!("Audit event {tid}/{op}"),
                        )
                        .unwrap();
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("worker thread must not panic");
    }

    let store = MemoryStore::open(&state_root).unwrap();
    let report = store.verify_ledger().unwrap();
    // Each thread does 5 episodes (5 audits) + 5 facts (5 audits) + 10 direct audits = 20 per thread = 160 total.
    let expected = threads * (5 * 2 + 10);
    assert!(report.ok, "concurrent hash chain broke: {report:?}");
    assert_eq!(report.total_entries, expected);
    assert_eq!(report.chained_entries, expected);
    assert_eq!(report.legacy_unchained_entries, 0);
    assert_eq!(report.first_broken_seq, None);
    assert!(report.head_hash.is_some());
}

#[test]
fn http_mcp_and_cli_endpoints_for_compiler_and_ledger() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    fs::write(
        cfg.vault_root.join("fleet.md"),
        "# Fleet\nWarp node has RTX 2070 8GB capped at 125W.\n",
    )
    .unwrap();
    index::build(&cfg).unwrap();

    let store = MemoryStore::open(&cfg.state_root).unwrap();
    store
        .set_memory_block(&UpsertMemoryBlock {
            namespace: "default".into(),
            block_key: "identity".into(),
            content: "Thaladex cognitive memory compiler.".into(),
            max_chars: None,
            expected_version: None,
        })
        .unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "default".into(),
            title: "Warp GPU".into(),
            content: "Warp runs RTX 2070 TU106 at 125W cap.".into(),
            source: "test".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Warp RTX 2070 power cap is 125W with aggressive fan curve.".into(),
            ..Default::default()
        })
        .unwrap();
    drop(store);

    // 1. MCP tools/list + memory_compile_context + memory_verify_ledger.
    let tools_resp = mcp::dispatch(
        &cfg,
        &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
    )
    .unwrap();
    let names: Vec<&str> = tools_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(names.contains(&"memory_compile_context"));
    assert!(names.contains(&"memory_verify_ledger"));

    let mcp_compile = mcp::dispatch(
        &cfg,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_compile_context",
                "arguments": {
                    "query": "Warp RTX 2070 power cap",
                    "token_budget": 256,
                    "pack_format": "json"
                }
            }
        }),
    )
    .unwrap();
    assert_eq!(mcp_compile["result"]["isError"], json!(false));
    let mcp_payload: Value =
        serde_json::from_str(mcp_compile["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap();
    assert!(mcp_payload["tokens_used"].as_u64().unwrap() <= 256);
    assert!(!mcp_payload["selected"].as_array().unwrap().is_empty());

    let mcp_verify = mcp::dispatch(
        &cfg,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_verify_ledger",
                "arguments": {}
            }
        }),
    )
    .unwrap();
    assert_eq!(mcp_verify["result"]["isError"], json!(false));
    let mcp_ledger: Value =
        serde_json::from_str(mcp_verify["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap();
    assert_eq!(mcp_ledger["ok"], json!(true));
    assert!(mcp_ledger["chained_entries"].as_u64().unwrap() >= 4);

    // 2. HTTP POST /v1/context/compile & GET /v1/ledger/verify.
    let (base, _handle) = spawn_test_http_server(cfg.clone());
    let client = reqwest::blocking::Client::new();

    let compile_http = client
        .post(format!("{base}/v1/context/compile"))
        .json(&json!({
            "query": "Warp RTX 2070",
            "token_budget": 200,
            "pack_format": "xml"
        }))
        .send()
        .unwrap();
    assert_eq!(compile_http.status(), 200);
    let compile_body: Value = compile_http.json().unwrap();
    assert!(compile_body["tokens_used"].as_u64().unwrap() <= 200);
    assert!(
        compile_body["compiled_text"]
            .as_str()
            .unwrap()
            .starts_with("<compiled_context ")
    );

    // Bad request check on invalid JSON / invalid as_of.
    let bad_http = client
        .post(format!("{base}/v1/context/compile"))
        .json(&json!({
            "query": "Warp",
            "as_of": "not-a-timestamp"
        }))
        .send()
        .unwrap();
    assert_eq!(bad_http.status(), 400);

    let ledger_http = client
        .get(format!("{base}/v1/ledger/verify"))
        .send()
        .unwrap();
    assert_eq!(ledger_http.status(), 200);
    let ledger_body: Value = ledger_http.json().unwrap();
    assert_eq!(ledger_body["ok"], json!(true));
    assert_eq!(ledger_body["first_broken_seq"], Value::Null);

    // 3. CLI `thaladex-memory CONFIG verify-ledger` exit status (0 on valid, non-zero on tampered).
    let bin = env!("CARGO_BIN_EXE_thaladex-memory");
    let cfg_path = write_config_toml(&dir, &cfg);

    let usage_out = Command::new(bin).output().unwrap();
    assert!(!usage_out.status.success());
    let usage_stderr = String::from_utf8_lossy(&usage_out.stderr);
    assert!(
        usage_stderr.contains("thaladex-memory") && !usage_stderr.contains("crew-vault-mcp"),
        "expected updated usage string, got: {usage_stderr}"
    );

    let ok_out = Command::new(bin)
        .arg(&cfg_path)
        .arg("verify-ledger")
        .output()
        .unwrap();
    assert!(
        ok_out.status.success(),
        "CLI verify-ledger should exit 0 on valid ledger; stderr={}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let cli_ok_json: Value = serde_json::from_slice(&ok_out.stdout).unwrap();
    assert_eq!(cli_ok_json["ok"], json!(true));

    // Tamper with row 2 in SQLite and verify BOTH HTTP and CLI detect it!
    {
        let conn = Connection::open(MemoryStore::db_path(&cfg.state_root)).unwrap();
        conn.execute(
            "UPDATE folio_audit SET action = 'forged_action' WHERE id = 2",
            [],
        )
        .unwrap();
    }

    let tampered_http: Value = client
        .get(format!("{base}/v1/ledger/verify"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(tampered_http["ok"], json!(false));
    assert_eq!(tampered_http["first_broken_seq"], json!(2));

    let bad_out = Command::new(bin)
        .arg(&cfg_path)
        .arg("verify-ledger")
        .output()
        .unwrap();
    assert!(
        !bad_out.status.success(),
        "CLI verify-ledger must exit non-zero on tampered ledger"
    );
    let cli_bad_json: Value = serde_json::from_slice(&bad_out.stdout).unwrap();
    assert_eq!(cli_bad_json["ok"], json!(false));
    assert_eq!(cli_bad_json["first_broken_seq"], json!(2));
}

#[test]
fn compiler_masks_secrets_in_audit_ledger() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    index::build(&cfg).unwrap();

    let secret = format!("{}{}", "ghp_", "1234567890abcdefghijklmnopqrstuvwxyzABCD");
    let _ = compile_context(
        &cfg,
        &CompileRequest {
            query: format!("lookup {secret}"),
            token_budget: 128,
            ..CompileRequest::default()
        },
    )
    .unwrap();

    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let entries = store.folio_entries(10).unwrap();
    assert!(!entries.is_empty());
    assert!(entries.iter().all(|e| !e.summary.contains(&secret)));
    assert!(entries.iter().any(|e| e.summary.contains("[REDACTED QUERY]")));
    assert!(store.verify_ledger().unwrap().ok);
}

#[test]
fn compiler_deterministic_across_repeated_runs() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    index::build(&cfg).unwrap();

    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "det".into(),
            title: "Deterministic check".into(),
            content: "Repeated compiler invocations must yield identical output.".into(),
            source: "test".into(),
        })
        .unwrap();
    for i in 0..5 {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!("Subsystem alpha-{i} handles deterministic storage lane {i}."),
                ..Default::default()
            })
            .unwrap();
    }

    let req = CompileRequest {
        query: "deterministic storage lane".into(),
        token_budget: 256,
        corpus: Some("det".into()),
        pack_format: PackFormat::Markdown,
        ..CompileRequest::default()
    };
    let a = compiler::compile_context(&cfg, &req).unwrap();
    let b = compiler::compile_context(&cfg, &req).unwrap();
    assert_eq!(a.compiled_text, b.compiled_text);
    assert_eq!(a.tokens_used, b.tokens_used);
    assert_eq!(a.selected.len(), b.selected.len());
    assert_eq!(a.dropped.len(), b.dropped.len());
}

const PROACTIVE_KINDS: [&str; 3] = ["foresight", "scene", "trajectory"];

struct CognitiveSeed {
    foresight_citation: String,
    scene_citation: String,
    trajectory_citation: String,
}

/// Seeds the full cognitive stack in corpus `fleet`: a core block, an episode with a
/// fact, a rebuilt memory scene, an open high-priority foresight state, and a
/// successful procedural agent trajectory, plus one vault note.
fn seed_cognitive_stack(cfg: &Config) -> CognitiveSeed {
    fs::write(
        cfg.vault_root.join("colab.md"),
        "# Colab\nColab Ultra G4 Blackwell VMs expose 96 GB of VRAM for inference.\n",
    )
    .unwrap();
    index::build(cfg).unwrap();

    let store = MemoryStore::open(&cfg.state_root).unwrap();
    store
        .set_memory_block(&UpsertMemoryBlock {
            namespace: "fleet".into(),
            block_key: "guardrails".into(),
            content: "Never buy Colab compute units; keep a 200 CU floor.".into(),
            max_chars: None,
            expected_version: None,
        })
        .unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "fleet".into(),
            title: "Colab Blackwell job setup".into(),
            content: "Configured HF_HUB_DISABLE_XET=1 on the Colab G4 Blackwell runner.".into(),
            source: "test".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Colab G4 jobs require HF_HUB_DISABLE_XET=1.".into(),
            subject: Some("Colab G4".into()),
            predicate: Some("requires".into()),
            object: Some("HF_HUB_DISABLE_XET=1".into()),
            ..Default::default()
        })
        .unwrap();

    let report =
        scenes::rebuild_scenes(store.connection(), Some("fleet"), DEFAULT_TEMPORAL_WINDOW_SECS)
            .unwrap();
    assert!(!report.scenes.is_empty(), "scene rebuild must cluster the seeded episode");

    let foresight = scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: "fleet".into(),
            title: "Check Colab compute unit balance before Blackwell run".into(),
            description: "Confirm the reserve stays above the hard floor before launching."
                .into(),
            trigger_entities: vec!["Colab".into(), "Blackwell".into()],
            due_at: Some("2030-01-01T00:00:00Z".into()),
            priority: 5,
            source_episode_id: Some(ep.id),
        },
    )
    .unwrap();

    let trajectory = scenes::record_trajectory(
        store.connection(),
        &RecordTrajectoryRequest {
            corpus: "fleet".into(),
            task_pattern: "Run Colab G4 Blackwell inference job".into(),
            trigger_entities: vec!["Colab".into(), "Blackwell".into()],
            steps: vec![
                "Base64-encode the remote bash script".into(),
                "Export the Xet download toggle".into(),
                "Verify zero leaked sessions after exit".into(),
            ],
            outcome: "success".into(),
            lesson: "Prefer the idle watchdog over tight walltime guesses.".into(),
        },
    )
    .unwrap();

    let signals = store
        .proactive_context_signals(
            "Launch Colab Blackwell G4 inference job",
            Some("fleet"),
            None,
            10,
        )
        .unwrap();
    assert_eq!(signals.foresight.len(), 1);
    assert_eq!(signals.scenes.len(), 1);
    assert_eq!(signals.trajectories.len(), 1);
    let scene_id = signals.scenes[0].scene.id;
    drop(store);

    CognitiveSeed {
        foresight_citation: format!("foresight:{}", foresight.id),
        scene_citation: format!("scene:{scene_id}"),
        trajectory_citation: format!("trajectory:{}", trajectory.id),
    }
}

/// Shared invariants for every compile response, regardless of transport.
fn assert_compile_invariants(resp: &Value, budget: u64) {
    let used = resp["tokens_used"].as_u64().unwrap();
    assert!(used <= budget, "tokens_used {used} exceeds budget {budget}");
    assert_eq!(resp["token_budget"].as_u64().unwrap(), budget);
    let selected = resp["selected"].as_array().unwrap();
    let sum: u64 = selected.iter().map(|s| s["tokens"].as_u64().unwrap()).sum();
    assert_eq!(sum, used);
    for item in selected.iter().chain(resp["dropped"].as_array().unwrap()) {
        let score = item["score"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&score), "score {score} out of range: {item}");
    }
    for d in resp["dropped"].as_array().unwrap() {
        let why = d["why_dropped"].as_str().unwrap();
        assert!(
            matches!(why, "budget_exceeded" | "redundant" | "superseded" | "empty"),
            "unexpected why_dropped {why}"
        );
    }
}

fn selected_kinds(resp: &Value) -> Vec<String> {
    resp["selected"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap().to_string())
        .collect()
}

fn selected_citation_of(resp: &Value, kind: &str) -> Option<String> {
    resp["selected"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["kind"] == kind)
        .map(|s| s["citation"].as_str().unwrap().to_string())
}

fn mcp_compile(cfg: &Config, id: u64, arguments: Value) -> Value {
    let resp = mcp::dispatch(
        cfg,
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {"name": "memory_compile_context", "arguments": arguments}
        }),
    )
    .unwrap();
    assert_eq!(resp["result"]["isError"], json!(false), "mcp error: {resp}");
    serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
}

#[test]
fn compiler_pulls_foresight_scenes_and_trajectories_within_budget_over_http_and_mcp() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    let seed = seed_cognitive_stack(&cfg);
    let query = "Launch Colab Blackwell G4 inference job";
    let budget = 1024u64;

    // MCP schema advertises the new toggles with default true.
    let tools = mcp::tools();
    let compile_tool = tools
        .as_array()
        .or_else(|| tools["tools"].as_array())
        .unwrap()
        .iter()
        .find(|t| t["name"] == "memory_compile_context")
        .unwrap()
        .clone();
    for flag in ["include_foresight", "include_scenes", "include_trajectories"] {
        let prop = &compile_tool["inputSchema"]["properties"][flag];
        assert_eq!(prop["type"], json!("boolean"), "{flag} missing from schema");
        assert_eq!(prop["default"], json!(true));
    }

    let check_full_stack = |resp: &Value| {
        assert_compile_invariants(resp, budget);
        assert!(resp["why_empty"].is_null());
        let kinds = selected_kinds(resp);
        assert!(kinds.iter().any(|k| k == "core_block"), "kinds: {kinds:?}");
        assert!(
            kinds.iter().any(|k| k == "fact" || k == "episode"),
            "kinds: {kinds:?}"
        );
        assert_eq!(
            selected_citation_of(resp, "foresight").as_deref(),
            Some(seed.foresight_citation.as_str())
        );
        assert_eq!(
            selected_citation_of(resp, "scene").as_deref(),
            Some(seed.scene_citation.as_str())
        );
        assert_eq!(
            selected_citation_of(resp, "trajectory").as_deref(),
            Some(seed.trajectory_citation.as_str())
        );
        let selected = resp["selected"].as_array().unwrap();
        let foresight = selected.iter().find(|s| s["kind"] == "foresight").unwrap();
        let text = foresight["text"].as_str().unwrap();
        assert!(text.starts_with("Foresight (open, priority 5/5"), "{text}");
        assert!(!text.contains('\n'));
        // Top-matched priority-5 open foresight is boosted to the top of the 0..1 band.
        assert!(foresight["score"].as_f64().unwrap() >= 0.95);
        let traj = selected.iter().find(|s| s["kind"] == "trajectory").unwrap();
        assert!(traj["text"].as_str().unwrap().contains("Steps: 1) "));
        let scene = selected.iter().find(|s| s["kind"] == "scene").unwrap();
        assert!(scene["text"].as_str().unwrap().starts_with("Scene ("));
    };

    // 1. Library + JSON pack.
    let lib = compile_context(
        &cfg,
        &CompileRequest {
            query: query.into(),
            token_budget: budget as usize,
            corpus: Some("fleet".into()),
            pack_format: PackFormat::Json,
            ..CompileRequest::default()
        },
    )
    .unwrap();
    let lib_val = serde_json::to_value(&lib).unwrap();
    check_full_stack(&lib_val);
    let packed: Value = serde_json::from_str(&lib.compiled_text).unwrap();
    let packed_kinds: Vec<&str> = packed["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["kind"].as_str())
        .collect();
    for kind in PROACTIVE_KINDS {
        assert!(packed_kinds.contains(&kind), "json pack missing {kind}");
    }

    // 2. MCP + markdown pack.
    let mcp_md = mcp_compile(
        &cfg,
        11,
        json!({"query": query, "token_budget": budget, "corpus": "fleet", "pack_format": "markdown"}),
    );
    check_full_stack(&mcp_md);
    let md = mcp_md["compiled_text"].as_str().unwrap();
    assert!(md.starts_with("# Compiled Context"));
    assert!(md.contains(&format!("{} (foresight)", seed.foresight_citation)));
    assert!(md.contains(&format!("{} (scene)", seed.scene_citation)));
    assert!(md.contains(&format!("{} (trajectory)", seed.trajectory_citation)));

    // 3. HTTP + xml pack.
    let (base, _handle) = spawn_test_http_server(cfg.clone());
    let http_resp = reqwest::blocking::Client::new()
        .post(format!("{base}/v1/context/compile"))
        .json(&json!({"query": query, "token_budget": budget, "corpus": "fleet", "pack_format": "xml"}))
        .send()
        .unwrap();
    assert_eq!(http_resp.status(), 200);
    let http_body: Value = http_resp.json().unwrap();
    check_full_stack(&http_body);
    let xml = http_body["compiled_text"].as_str().unwrap();
    assert!(xml.starts_with("<compiled_context "));
    assert!(xml.trim_end().ends_with("</compiled_context>"));
    for (kind, citation) in [
        ("foresight", &seed.foresight_citation),
        ("scene", &seed.scene_citation),
        ("trajectory", &seed.trajectory_citation),
    ] {
        assert!(
            xml.contains(&format!("kind=\"{kind}\" citation=\"{citation}\"")),
            "xml missing {kind}"
        );
    }

    // 4. Tight budget: strict token invariant and clean drop reasons across all kinds.
    let tight = mcp_compile(
        &cfg,
        12,
        json!({"query": query, "token_budget": 64, "corpus": "fleet", "pack_format": "json"}),
    );
    assert_compile_invariants(&tight, 64);
    let dropped_proactive: Vec<&Value> = tight["dropped"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|d| PROACTIVE_KINDS.contains(&d["kind"].as_str().unwrap()))
        .collect();
    assert!(
        !dropped_proactive.is_empty(),
        "tight budget should drop at least one proactive candidate"
    );
    assert!(
        dropped_proactive
            .iter()
            .all(|d| matches!(d["why_dropped"].as_str().unwrap(), "budget_exceeded" | "redundant"))
    );
}

#[test]
fn compiler_proactive_toggles_cleanly_exclude_each_kind() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    seed_cognitive_stack(&cfg);
    let query = "Launch Colab Blackwell G4 inference job";

    let all_kinds = |resp: &Value| -> Vec<String> {
        resp["selected"]
            .as_array()
            .unwrap()
            .iter()
            .chain(resp["dropped"].as_array().unwrap())
            .map(|s| s["kind"].as_str().unwrap().to_string())
            .collect()
    };

    for (flag, excluded) in [
        ("include_foresight", "foresight"),
        ("include_scenes", "scene"),
        ("include_trajectories", "trajectory"),
    ] {
        let mut args = json!({"query": query, "token_budget": 1024, "corpus": "fleet"});
        args[flag] = json!(false);
        let resp = mcp_compile(&cfg, 20, args.clone());
        assert_compile_invariants(&resp, 1024);
        let kinds = all_kinds(&resp);
        assert!(
            !kinds.iter().any(|k| k == excluded),
            "{flag}=false must exclude {excluded}: {kinds:?}"
        );
        for other in PROACTIVE_KINDS.iter().filter(|k| **k != excluded) {
            assert!(
                selected_kinds(&resp).iter().any(|k| k == other),
                "{flag}=false must keep {other}"
            );
        }
        // The library path honors the same toggle via the typed request.
        let mut req: CompileRequest = serde_json::from_value(args).unwrap();
        req.pack_format = PackFormat::Xml;
        let lib = compile_context(&cfg, &req).unwrap();
        assert!(!lib.compiled_text.contains(&format!("kind=\"{excluded}\"")));
        assert!(lib.selected.iter().all(|s| s.kind != excluded));
    }

    // All proactive kinds off: classic stack only, still non-empty and within budget.
    let off = compile_context(
        &cfg,
        &CompileRequest {
            query: query.into(),
            token_budget: 1024,
            corpus: Some("fleet".into()),
            include_foresight: false,
            include_scenes: false,
            include_trajectories: false,
            ..CompileRequest::default()
        },
    )
    .unwrap();
    assert!(off.tokens_used <= off.token_budget);
    assert!(off.why_empty.is_none());
    assert!(off.selected.iter().any(|s| s.kind == "core_block"));
    assert!(off.selected.iter().all(|s| !PROACTIVE_KINDS.contains(&s.kind.as_str())));
    assert!(off.dropped.iter().all(|d| !PROACTIVE_KINDS.contains(&d.kind.as_str())));

    // Defaults remain backwards-compatible: omitting the flags includes every kind.
    let defaults: CompileRequest = serde_json::from_value(json!({"query": query})).unwrap();
    assert!(defaults.include_foresight && defaults.include_scenes && defaults.include_trajectories);

    // Empty proactive tables never error and never mask why_empty.
    let empty_dir = TempDir::new().unwrap();
    let empty_cfg = test_config(&empty_dir);
    index::build(&empty_cfg).unwrap();
    let empty = compile_context(
        &empty_cfg,
        &CompileRequest {
            query: query.into(),
            token_budget: 256,
            ..CompileRequest::default()
        },
    )
    .unwrap();
    assert!(empty.selected.is_empty());
    assert_eq!(empty.why_empty.as_deref(), Some("no_candidates"));
}


#[test]
fn relative_date_fts_and_episode_neighbor_expansion_work_end_to_end() {
    let tmp = TempDir::new().unwrap();
    let vault = tmp.path().join("vault");
    let state = tmp.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    let cfg = Config {
        vault_root: vault.clone(),
        state_root: state.clone(),
        ..Config::default()
    };
    index::build(&cfg).unwrap();

    let store = MemoryStore::open(&state).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "dialogue".into(),
            title: "Session 1 (May 8, 2023)".into(),
            content: "Dialogue between Melanie and Caroline.".into(),
            source: "dialogue:s1".into(),
        })
        .unwrap();

    // Turn 1: introduces the subject ("Yellowstone camping trip")
    let f1 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Melanie: How was your camping trip to Yellowstone?".into(),
            confidence: 0.95,
            valid_from: Some("2023-05-08T13:56:00Z".into()),
            ..Default::default()
        })
        .unwrap();
    // Turn 2: answers with a pronoun + relative date ("yesterday")
    let f2 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Caroline: I went to the LGBTQ support group yesterday and loved it there!".into(),
            confidence: 0.95,
            valid_from: Some("2023-05-08T13:56:00Z".into()),
            ..Default::default()
        })
        .unwrap();
    // Turn 3: follow-up turn in same episode
    let f3 = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Melanie: That sounds awesome, glad you enjoyed the group!".into(),
            confidence: 0.95,
            valid_from: Some("2023-05-08T13:56:00Z".into()),
            ..Default::default()
        })
        .unwrap();
    // Turn 4: superseded fact after Turn 3 must NOT leak into neighbor expansion
    let _f4_old = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Caroline: Actually I canceled everything (superseded).".into(),
            confidence: 0.95,
            status: "superseded".into(),
            valid_from: Some("2023-05-08T13:56:00Z".into()),
            ..Default::default()
        })
        .unwrap();

    // 1. Searching by resolved calendar date ("May 7 2023") must find Turn 2 which only said "yesterday"!
    let hits = store
        .search_records_hybrid("May 7 2023", None, Some("project"), Some("dialogue"), None, 10)
        .unwrap();
    let hit_f2 = hits
        .iter()
        .find(|h| h["record_type"] == "fact" && h["id"].as_i64() == Some(f2.id))
        .expect("Turn 2 must be retrieved via resolved calendar date FTS5 match");
    assert!(
        hit_f2["resolved_date_note"]
            .as_str()
            .unwrap_or("")
            .contains("2023-05-07"),
        "expected resolved_date_note with 2023-05-07, got: {hit_f2:?}"
    );
    // Stored statement itself remains 100% verbatim
    assert_eq!(
        hit_f2["excerpt"].as_str().unwrap(),
        "Caroline: I went to the LGBTQ support group yesterday and loved it there!"
    );

    // 2. episode_neighbor_facts on Turn 2 returns (Turn 1, Turn 3); on Turn 3 returns (Turn 2, None) since Turn 4 is superseded!
    let (p2, n2) = store
        .episode_neighbor_facts(ep.id, f2.id, Some("project"), Some("dialogue"), None)
        .unwrap();
    assert_eq!(p2.unwrap().id, f1.id);
    assert_eq!(n2.unwrap().id, f3.id);

    let (p3, n3) = store
        .episode_neighbor_facts(ep.id, f3.id, Some("project"), Some("dialogue"), None)
        .unwrap();
    assert_eq!(p3.unwrap().id, f2.id);
    assert!(n3.is_none(), "superseded neighbor must be excluded when as_of is None");

    // 3. compile_context with expand_neighbors=true expands Turn 2 with Turn 1 (Yellowstone) + Turn 3 + resolved date note!
    let compiled = compile_context(
        &cfg,
        &CompileRequest {
            query: "LGBTQ support group".into(),
            token_budget: 1024,
            layer: Some("project".into()),
            corpus: Some("dialogue".into()),
            include_core_blocks: false,
            include_vault: false,
            include_foresight: false,
            include_scenes: false,
            include_trajectories: false,
            expand_neighbors: true,
            ..CompileRequest::default()
        },
    )
    .unwrap();
    assert!(compiled.compiled_text.contains("Yellowstone"));
    assert!(compiled.compiled_text.contains("2023-05-07"));
    assert!(compiled.compiled_text.contains("glad you enjoyed"));
    assert!(!compiled.compiled_text.contains("canceled everything"));

    // 4. MCP search with expand_neighbors=true attaches context_before & context_after
    let mcp_res = mcp::call(
        &cfg,
        "search",
        &json!({
            "query": "LGBTQ support group",
            "layer": "project",
            "corpus": "dialogue",
            "limit": 5,
            "expand_neighbors": true
        }),
    )
    .unwrap();
    let m_hit = mcp_res["memory_records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|h| h["id"].as_i64() == Some(f2.id))
        .expect("Turn 2 in MCP search");
    assert!(m_hit["context_before"].as_str().unwrap().contains("Yellowstone"));
    assert!(m_hit["context_after"].as_str().unwrap().contains("glad you enjoyed"));
}
