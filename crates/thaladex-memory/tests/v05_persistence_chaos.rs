#![forbid(unsafe_code)]

//! v0.5 Phase 1 persistence, crash recovery, concurrency, backup, migration,
//! fail-open and deletion-propagation chaos suite.

use rusqlite::Connection;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    net::{SocketAddr, TcpListener},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Barrier},
    thread,
    time::{Duration, Instant},
};
use tempfile::TempDir;
use thaladex_memory::{
    compiler::{CompileRequest, compile_context},
    config::{Config, RerankMode},
    memory::{MemoryStore, NewEpisode, NewFact},
};

const MODEL: &str = "chaos-model";

fn reserve_addr() -> SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind");
    let a = l.local_addr().expect("addr");
    drop(l);
    a
}

fn cfg_for(root: &Path) -> Config {
    let vault = root.join("vault");
    let state = root.join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        ..Config::default()
    }
}

fn sha_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn integrity_ok(state: &Path) -> String {
    let conn = Connection::open(MemoryStore::db_path(state)).expect("raw open");
    conn.query_row("PRAGMA integrity_check", [], |r| r.get::<_, String>(0))
        .expect("integrity_check")
}

fn count(conn: &Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |r| r.get(0)).expect(sql)
}

fn new_episode(store: &MemoryStore, corpus: &str, title: &str) -> i64 {
    store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: corpus.to_string(),
            title: title.to_string(),
            content: format!("Episode body for {title}"),
            source: "chaos".to_string(),
        })
        .expect("add episode")
        .id
}

fn new_fact(store: &MemoryStore, ep: i64, statement: String) -> i64 {
    store
        .add_fact(&NewFact {
            episode_id: ep,
            statement,
            confidence: 0.95,
            valid_from: Some("2026-03-01T00:00:00Z".to_string()),
            ..NewFact::default()
        })
        .expect("add fact")
        .id
}

/// Owns a spawned server process; always killed and reaped on drop.
struct ServerGuard(Child);

impl ServerGuard {
    fn kill_9(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn spawn_server(bin: &str, root: &Path) -> (ServerGuard, String) {
    let addr = reserve_addr();
    let cfg = json!({
        "vault_root": root.join("vault"),
        "state_root": root.join("state"),
        "endpoints": [],
        "model": MODEL,
        "timeout_ms": 5000,
        "hourly_seconds": 86400,
        "bind": addr.to_string(),
        "http_request_timeout_secs": 30
    });
    fs::create_dir_all(root.join("vault")).unwrap();
    fs::create_dir_all(root.join("state")).unwrap();
    let cfg_path = root.join("config.json");
    fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    let mut guard = ServerGuard(
        Command::new(bin)
            .arg(&cfg_path)
            .arg("serve-http")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn server"),
    );
    let base = format!("http://{addr}");
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    for _ in 0..200 {
        if let Ok(r) = client.get(format!("{base}/health")).send()
            && r.status().is_success()
        {
            return (guard, base);
        }
        thread::sleep(Duration::from_millis(50));
    }
    guard.kill_9();
    panic!("server {bin} did not become healthy");
}

fn http_ingest(base: &str, corpus: &str, facts: Vec<Value>) {
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap();
    let body = json!({"episodes": [{
        "layer": "project", "corpus": corpus,
        "title": "chaos batch", "content": "chaos batch content",
        "source": "chaos", "facts": facts
    }]});
    client
        .post(format!("{base}/v1/memory/ingest/batch"))
        .json(&body)
        .send()
        .expect("ingest send")
        .error_for_status()
        .expect("ingest status");
}

#[test]
fn chaos_a_sigkill_wal_crash_recovery_preserves_every_acknowledged_write() {
    let dir = TempDir::new().unwrap();
    let bin = env!("CARGO_BIN_EXE_thaladex-memory");
    let (mut child, base) = spawn_server(bin, dir.path());
    let mut acked = 0usize;
    for batch in 0..6 {
        let facts: Vec<Value> = (0..40)
            .map(|i| {
                json!({
                    "statement": format!("crashmark_{batch}_{i} reactor telemetry sample"),
                    "confidence": 0.9,
                    "valid_from": "2026-02-01T00:00:00Z"
                })
            })
            .collect();
        http_ingest(&base, "crash", facts);
        acked += 40;
    }
    // Unclean termination (SIGKILL): no WAL checkpoint, no graceful shutdown.
    child.kill_9();

    let state = dir.path().join("state");
    assert_eq!(integrity_ok(&state), "ok");
    let store = MemoryStore::open(&state).expect("reopen after kill");
    let conn = Connection::open(MemoryStore::db_path(&state)).unwrap();
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM facts") as usize, acked);
    assert_eq!(
        count(&conn, "SELECT COUNT(*) FROM facts_fts") as usize,
        acked,
        "FTS rows must match facts after crash recovery"
    );
    assert!(store.store_gen().unwrap() >= acked as i64);
    for (b, i) in [(0, 0), (3, 17), (5, 39)] {
        let hits = store
            .search_records_hybrid(
                &format!("crashmark_{b}_{i}"),
                None,
                Some("project"),
                Some("crash"),
                None,
                5,
            )
            .unwrap();
        assert!(
            hits.iter().any(|h| h["excerpt"]
                .as_str()
                .is_some_and(|e| e.contains(&format!("crashmark_{b}_{i} ")))),
            "acknowledged fact crashmark_{b}_{i} lost after SIGKILL"
        );
    }
}

#[test]
fn chaos_b_sixteen_thread_contention_zero_panics_zero_corrupt_rows() {
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state");
    fs::create_dir_all(&state).unwrap();
    let ep = {
        let s = MemoryStore::open(&state).unwrap();
        new_episode(&s, "contend", "contention episode")
    };
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::new();
    for t in 0..16usize {
        let state = state.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<usize, String> {
            let store = MemoryStore::open(&state).map_err(|e| format!("open {t}: {e:#}"))?;
            barrier.wait();
            let mut writes = 0usize;
            if t % 2 == 0 {
                for i in 0..40 {
                    store
                        .add_fact(&NewFact {
                            episode_id: ep,
                            statement: format!("contendmark_{t}_{i} pressure valve log"),
                            valid_from: Some("2026-04-01T00:00:00Z".to_string()),
                            ..NewFact::default()
                        })
                        .map_err(|e| format!("write {t}/{i}: {e:#}"))?;
                    writes += 1;
                }
            } else {
                for _ in 0..60 {
                    store
                        .search_records_hybrid(
                            "pressure valve log",
                            None,
                            Some("project"),
                            Some("contend"),
                            None,
                            20,
                        )
                        .map_err(|e| format!("read {t}: {e:#}"))?;
                    store.store_gen().map_err(|e| format!("gen {t}: {e:#}"))?;
                }
            }
            Ok(writes)
        }));
    }
    let mut total_writes = 0usize;
    let mut errors = Vec::new();
    let mut panics = 0usize;
    for h in handles {
        match h.join() {
            Ok(Ok(w)) => total_writes += w,
            Ok(Err(e)) => errors.push(e),
            Err(_) => panics += 1,
        }
    }
    assert_eq!(panics, 0, "thread panics");
    assert!(errors.is_empty(), "contention errors: {errors:?}");
    assert_eq!(total_writes, 8 * 40);
    assert_eq!(integrity_ok(&state), "ok");
    let conn = Connection::open(MemoryStore::db_path(&state)).unwrap();
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM facts"), total_writes as i64);
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM facts_fts"), total_writes as i64);
    assert_eq!(
        count(
            &conn,
            "SELECT COUNT(*) FROM facts WHERE statement IS NULL OR trim(statement) = ''"
        ),
        0,
        "corrupt rows"
    );
    assert_eq!(
        count(
            &conn,
            "SELECT COUNT(*) FROM facts f WHERE NOT EXISTS (SELECT 1 FROM episodes e WHERE e.id = f.episode_id)"
        ),
        0,
        "orphan facts"
    );
}

fn dump_facts(conn: &Connection) -> String {
    let mut stmt = conn
        .prepare("SELECT id, statement, valid_from, status, confidence FROM facts ORDER BY id")
        .unwrap();
    let rows = stmt
        .query_map([], |r| {
            Ok(format!(
                "{}|{}|{}|{}|{}",
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, f64>(4)?
            ))
        })
        .unwrap();
    rows.map(|r| r.unwrap()).collect::<Vec<_>>().join("\n")
}

fn query_ids(store: &MemoryStore, q: &str, qv: Option<&[f32]>) -> Vec<(i64, String)> {
    store
        .search_records_hybrid(q, qv, Some("project"), Some("backup"), None, 10)
        .unwrap()
        .into_iter()
        .map(|h| {
            (
                h["id"].as_i64().unwrap(),
                h["excerpt"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect()
}

#[test]
fn chaos_c_backup_restore_byte_and_query_parity() {
    let dir = TempDir::new().unwrap();
    let src_state = dir.path().join("src");
    fs::create_dir_all(&src_state).unwrap();
    let store = MemoryStore::open(&src_state).unwrap();
    let ep = new_episode(&store, "backup", "backup episode");
    let topics = ["thermal", "ledger", "gateway", "scheduler", "vacuum", "firmware"];
    for i in 0..120usize {
        let id = new_fact(
            &store,
            ep,
            format!("backupmark_{i} {} subsystem report number {i}", topics[i % topics.len()]),
        );
        let v: Vec<f32> = (0..8).map(|d| ((i * 7 + d * 3) % 11) as f32 + 1.0).collect();
        store.set_vector("fact", id, MODEL, &v).unwrap();
    }
    let queries = ["thermal subsystem report", "ledger backupmark_42", "firmware number 99"];
    let qv: Vec<f32> = (0..8).map(|d| (d % 5) as f32 + 1.0).collect();
    for q in queries {
        let _ = query_ids(&store, q, Some(&qv));
    }

    // (1) checkpoint + file copy => byte parity
    {
        let conn = Connection::open(MemoryStore::db_path(&src_state)).unwrap();
        conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get::<_, i64>(0))
            .unwrap();
    }
    let copy_state = dir.path().join("copy");
    fs::create_dir_all(&copy_state).unwrap();
    fs::copy(MemoryStore::db_path(&src_state), MemoryStore::db_path(&copy_state)).unwrap();
    assert_eq!(
        sha_hex(&fs::read(MemoryStore::db_path(&src_state)).unwrap()),
        sha_hex(&fs::read(MemoryStore::db_path(&copy_state)).unwrap()),
        "checkpointed file copy must be byte identical"
    );

    // (2) VACUUM INTO => logical parity
    let vac_state = dir.path().join("vac");
    fs::create_dir_all(&vac_state).unwrap();
    {
        let conn = Connection::open(MemoryStore::db_path(&src_state)).unwrap();
        conn.execute(
            "VACUUM INTO ?1",
            [MemoryStore::db_path(&vac_state).to_string_lossy().to_string()],
        )
        .unwrap();
    }

    let src_conn = Connection::open(MemoryStore::db_path(&src_state)).unwrap();
    let src_dump = dump_facts(&src_conn);
    let src_vecs = count(&src_conn, "SELECT COUNT(*) FROM memory_vectors");
    let src_gen = store.store_gen().unwrap();
    for restored_state in [&copy_state, &vac_state] {
        assert_eq!(integrity_ok(restored_state), "ok");
        let restored = MemoryStore::open(restored_state).expect("open restored");
        let rconn = Connection::open(MemoryStore::db_path(restored_state)).unwrap();
        assert_eq!(dump_facts(&rconn), src_dump, "fact dump parity");
        assert_eq!(count(&rconn, "SELECT COUNT(*) FROM memory_vectors"), src_vecs);
        assert_eq!(restored.store_gen().unwrap(), src_gen, "store_gen parity");
        assert_eq!(
            count(&rconn, "SELECT COUNT(*) FROM facts_fts"),
            count(&rconn, "SELECT COUNT(*) FROM facts")
        );
        for q in queries {
            assert_eq!(
                query_ids(&store, q, Some(&qv)),
                query_ids(&restored, q, Some(&qv)),
                "query parity for {q:?}"
            );
        }
    }
}

#[test]
fn chaos_d_genuine_v040_schema_v7_upgrades_to_v8_in_place() {
    let frozen = std::env::var("THALADEX_FROZEN_V040_BIN").ok().filter(|p| Path::new(p).is_file());
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state");
    if let Some(frozen_bin) = frozen.as_deref() {
        let (mut child, base) = spawn_server(frozen_bin, dir.path());
        let mut facts = Vec::new();
        for i in 0..60 {
            facts.push(json!({
                "statement": format!("upgrademark_{i} legacy record about turbine {i}"),
                "confidence": 0.9,
                "valid_from": "2025-11-01T00:00:00Z",
                "subject": format!("turbine_{}", i % 6),
                "predicate": "status",
                "object": format!("state_{i}"),
                "auto_supersede": true
            }));
        }
        http_ingest(&base, "upgrade", facts);
        child.kill_9();
    } else {
        // Portable CI fallback: build a synthetic schema-v7 database (no store_gen key or triggers).
        std::fs::create_dir_all(&state).unwrap();
        {
            let store = MemoryStore::open(&state).expect("seed synthetic v7");
            let ep = new_episode(&store, "upgrade", "synthetic v7 seed");
            for i in 0..60 {
                store
                    .add_fact(&NewFact {
                        episode_id: ep,
                        statement: format!("upgrademark_{i} legacy record about turbine {i}"),
                        confidence: 0.9,
                        valid_from: Some("2025-11-01T00:00:00Z".to_string()),
                        subject: Some(format!("turbine_{}", i % 6)),
                        predicate: Some("status".to_string()),
                        object: Some(format!("state_{i}")),
                        auto_supersede: true,
                        ..NewFact::default()
                    })
                    .unwrap();
            }
        }
        let conn = Connection::open(MemoryStore::db_path(&state)).unwrap();
        let triggers: Vec<String> = {
            let mut stmt = conn
                .prepare("SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'trg_sgen_%'")
                .unwrap();
            stmt.query_map([], |r| r.get(0))
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
        };
        for trg in triggers {
            conn.execute_batch(&format!("DROP TRIGGER IF EXISTS {trg};")).unwrap();
        }
        conn.execute("DELETE FROM memory_meta WHERE key = 'store_gen'", []).unwrap();
        conn.execute_batch("PRAGMA user_version = 7;").unwrap();
    }
    {
        let conn = Connection::open(MemoryStore::db_path(&state)).unwrap();
        let ver: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
        assert_eq!(ver, 7, "genuine v0.4.0 database must be schema v7");
        let has_gen: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memory_meta WHERE key = 'store_gen'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(has_gen, 0, "v7 must not carry store_gen");
    }
    let (facts_before, fts_before, active_before, superseded_before) = {
        let c = Connection::open(MemoryStore::db_path(&state)).unwrap();
        (
            count(&c, "SELECT COUNT(*) FROM facts"),
            count(&c, "SELECT COUNT(*) FROM facts_fts"),
            count(&c, "SELECT COUNT(*) FROM facts WHERE status = 'active'"),
            count(&c, "SELECT COUNT(*) FROM facts WHERE status = 'superseded'"),
        )
    };
    assert_eq!(facts_before, 60);

    let store = MemoryStore::open(&state).expect("upgrade open");
    let conn = Connection::open(MemoryStore::db_path(&state)).unwrap();
    let ver: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
    assert_eq!(ver, 8, "upgraded to schema v8");
    assert_eq!(integrity_ok(&state), "ok");
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM facts"), facts_before);
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM facts_fts"), fts_before);
    assert_eq!(
        count(&conn, "SELECT COUNT(*) FROM facts WHERE status = 'active'"),
        active_before
    );
    assert_eq!(
        count(&conn, "SELECT COUNT(*) FROM facts WHERE status = 'superseded'"),
        superseded_before
    );
    assert!(
        count(
            &conn,
            "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND name LIKE 'trg_sgen_%'"
        ) >= 21,
        "store_gen triggers installed"
    );
    let g0 = store.store_gen().unwrap();
    let hits = store
        .search_records_hybrid("upgrademark_7 turbine", None, Some("project"), Some("upgrade"), None, 5)
        .unwrap();
    assert!(hits.iter().any(|h| h["excerpt"].as_str().is_some_and(|e| e.contains("upgrademark_7 "))));
    let ep = new_episode(&store, "upgrade", "post upgrade");
    new_fact(&store, ep, "upgrademark_new post upgrade write".to_string());
    assert!(store.store_gen().unwrap() > g0, "post-upgrade writes bump store_gen");

    // Re-open is idempotent and compile works with cache on.
    drop(store);
    let mut cfg = cfg_for(dir.path());
    cfg.state_root = state.clone();
    cfg.compile_cache_entries = Some(4);
    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "upgrademark_new post upgrade".to_string(),
            layer: Some("project".to_string()),
            corpus: Some("upgrade".to_string()),
            include_vault: false,
            include_core_blocks: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(resp.compiled_text.contains("upgrademark_new"));
}

#[test]
fn chaos_e_dead_cadence_combined_mode_fails_open_to_rust_heuristic() {
    fn build(root: &Path, mode: RerankMode, endpoint: Option<String>) -> (Config, PathBuf) {
        let mut cfg = cfg_for(root);
        cfg.rerank_mode = Some(mode);
        cfg.rerank_endpoint = endpoint;
        cfg.rerank_model = Some("dead-cadence".to_string());
        cfg.timeout_ms = 1500;
        let store = MemoryStore::open(&cfg.state_root).unwrap();
        let ep = new_episode(&store, "failopen", "fail open episode");
        for i in 0..14usize {
            let topics = [
                "gearbox torque calibration procedure uses wrench alpha",
                "gearbox torque calibration log recorded by inspector bravo",
                "cafeteria lunch schedule moved to noon for staff",
                "parking permit renewal deadline posted in lobby",
                "gearbox torque specification sheet revision charlie",
                "quarterly budget memo covers travel and training",
                "network switch firmware upgrade window on weekend",
                "calibration certificate for torque wrench expires soon",
                "holiday rota published by facilities team",
                "elevator inspection completed without findings",
                "gearbox lubricant viscosity grade documented delta",
                "visitor badge policy updated for contractors",
                "printer toner order placed with vendor echo",
                "torque calibration interval extended to twelve months",
            ];
            let body = format!("failopenmark_{i} {}", topics[i % topics.len()]);
            new_fact(&store, ep, body);
        }
        let state = cfg.state_root.clone();
        (cfg, state)
    }
    let req = CompileRequest {
        query: "gearbox torque calibration".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("failopen".to_string()),
        include_vault: false,
        include_core_blocks: false,
        expand_neighbors: false,
        ..Default::default()
    };
    let ids = |resp: &thaladex_memory::compiler::CompileResponse| {
        let mut v: Vec<String> = resp.selected.iter().map(|s| s.id.clone()).collect();
        let top = v.first().cloned();
        v.sort();
        (top, v)
    };

    let base_dir = TempDir::new().unwrap();
    let (cfg_ref, _) = build(&base_dir.path().join("ref"), RerankMode::RustHeuristic, None);
    let reference = ids(&compile_context(&cfg_ref, &req).unwrap());
    assert!(!reference.1.is_empty());

    // Dead endpoint 1: connection refused.
    let dead = reserve_addr();
    let (cfg_dead, _) = build(
        &base_dir.path().join("dead"),
        RerankMode::Combined,
        Some(format!("http://{dead}/v1/rerank")),
    );
    let t0 = Instant::now();
    let got_dead = ids(&compile_context(&cfg_dead, &req).expect("combined must fail open"));
    assert!(t0.elapsed() < Duration::from_secs(8), "fail-open must be prompt");
    assert_eq!(got_dead, reference, "dead endpoint must equal RustHeuristic");

    // Dead endpoint 2: server answering HTTP 500.
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr500 = l.local_addr().unwrap();
    thread::spawn(move || {
        use std::io::{Read, Write};
        for s in l.incoming().flatten() {
            let mut s = s;
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            let _ = s.write_all(
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
        }
    });
    let (cfg_500, _) = build(
        &base_dir.path().join("e500"),
        RerankMode::Combined,
        Some(format!("http://{addr500}/v1/rerank")),
    );
    let got_500 = ids(&compile_context(&cfg_500, &req).expect("500 must fail open"));
    assert_eq!(got_500, reference, "HTTP 500 must equal RustHeuristic");
}

#[test]
fn chaos_f_delete_fact_propagates_to_fts_vectors_entities_and_compile_cache() {
    let dir = TempDir::new().unwrap();
    let mut cfg = cfg_for(dir.path());
    cfg.compile_cache_entries = Some(16);
    cfg.rerank_mode = Some(RerankMode::RustHeuristic);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = new_episode(&store, "deltest", "delete episode");

    let n = 40usize;
    let mut ids = Vec::new();
    for i in 0..n {
        let id = store
            .add_fact(&NewFact {
                episode_id: ep,
                statement: format!("zqxdelmark{i} confidential vendor contract clause {i}"),
                valid_from: Some("2026-01-15T00:00:00Z".to_string()),
                subject: Some(format!("vendor_{i}")),
                predicate: Some("clause".to_string()),
                object: Some(format!("value_{i}")),
                ..NewFact::default()
            })
            .unwrap()
            .id;
        let v: Vec<f32> = (0..8).map(|d| ((i + d * 5) % 13) as f32 + 1.0).collect();
        store.set_vector("fact", id, MODEL, &v).unwrap();
        ids.push((id, i, v));
    }
    let compile = |token: &str| {
        compile_context(
            &cfg,
            &CompileRequest {
                query: token.trim().to_string(),
                layer: Some("project".to_string()),
                corpus: Some("deltest".to_string()),
                include_vault: false,
                include_core_blocks: false,
                expand_neighbors: false,
                ..Default::default()
            },
        )
        .unwrap()
        .compiled_text
    };
    let conn = Connection::open(MemoryStore::db_path(&cfg.state_root)).unwrap();
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM memory_vectors"), n as i64);
    assert!(count(&conn, "SELECT COUNT(*) FROM fact_triples") >= n as i64);

    for (id, i, v) in &ids {
        let token = format!("zqxdelmark{i} ");
        let fts_token = format!("zqxdelmark{i}");
        let before = compile(&token);
        assert!(before.contains(&token), "sanity: {token} visible before delete");
        let _warm = compile(&token); // populate / hit compile LRU
        let gen_before = store.store_gen().unwrap();
        assert!(store.delete_fact(*id).unwrap());
        assert!(store.store_gen().unwrap() > gen_before, "delete bumps store_gen");
        let after = compile(&token);
        assert!(!after.contains(&token), "deleted fact {token} resurfaced via compile cache");
        let hits = store
            .search_records_hybrid(&fts_token, Some(v), Some("project"), Some("deltest"), None, 10)
            .unwrap();
        assert!(
            hits.iter().all(|h| !h["excerpt"].as_str().unwrap_or("").contains(&token)),
            "deleted fact {token} resurfaced via hybrid search"
        );
        assert_eq!(
            count(&conn, &format!("SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH '{fts_token}'")),
            0,
            "FTS still indexes {token}"
        );
        assert_eq!(
            count(&conn, &format!("SELECT COUNT(*) FROM memory_vectors WHERE record_type='fact' AND record_id={id}")),
            0
        );
        assert_eq!(count(&conn, &format!("SELECT COUNT(*) FROM fact_triples WHERE fact_id={id}")), 0);
        assert!(!store.delete_fact(*id).unwrap(), "double delete is a no-op");
    }
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM facts"), 0);
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM facts_fts"), 0);
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM memory_vectors"), 0);
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM fact_entities"), 0);
    assert!(
        count(&conn, "SELECT COUNT(*) FROM memory_vector_delta WHERE op = 'delete'") >= n as i64
    );

    // Durable across reopen.
    drop(store);
    let reopened = MemoryStore::open(&cfg.state_root).unwrap();
    for (_, i, v) in &ids {
        let hits = reopened
            .search_records_hybrid(
                &format!("zqxdelmark{i}"),
                Some(v),
                Some("project"),
                Some("deltest"),
                None,
                10,
            )
            .unwrap();
        assert!(hits.iter().all(|h| !h["excerpt"].as_str().unwrap_or("").contains(&format!("zqxdelmark{i} "))));
    }
    assert_eq!(integrity_ok(&cfg.state_root), "ok");
}
