#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::Duration,
};
use tempfile::TempDir;
use thaladex_memory::{
    config::Config,
    http, index,
    memory::{Fact, MemoryStore, NewEpisode, NewFact},
    rerank::prune_episode_stubs_with_facts,
};

fn store_at(dir: &TempDir) -> MemoryStore {
    MemoryStore::open(dir.path()).unwrap()
}

fn episode(store: &MemoryStore, corpus: &str) -> i64 {
    store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: corpus.into(),
            title: format!("{corpus} episode"),
            content: format!("{corpus} notes"),
            source: "opp07".into(),
        })
        .unwrap()
        .id
}

fn add_fact(
    store: &MemoryStore,
    episode_id: i64,
    statement: &str,
    valid_from: &str,
    auto_supersede: bool,
) -> Fact {
    store
        .add_fact(&NewFact {
            episode_id,
            statement: statement.into(),
            valid_from: Some(valid_from.into()),
            auto_supersede,
            ..Default::default()
        })
        .unwrap()
}

fn add_fact_explicit(
    store: &MemoryStore,
    episode_id: i64,
    statement: &str,
    triple: (&str, &str, &str),
    valid_from: &str,
    auto_supersede: bool,
) -> Fact {
    let (subject, predicate, object) = triple;
    store
        .add_fact(&NewFact {
            episode_id,
            statement: statement.into(),
            subject: Some(subject.into()),
            predicate: Some(predicate.into()),
            object: Some(object.into()),
            valid_from: Some(valid_from.into()),
            auto_supersede,
            ..Default::default()
        })
        .unwrap()
}

fn reload(store: &MemoryStore, id: i64) -> Fact {
    store
        .list_facts_with_options(None, None, None, None, true, 200)
        .unwrap()
        .into_iter()
        .find(|fact| fact.id == id)
        .unwrap_or_else(|| panic!("missing fact {id}"))
}

fn assert_still_active(store: &MemoryStore, fact: &Fact) {
    let row = reload(store, fact.id);
    assert_eq!(
        row.status, "active",
        "fact {} was retired: {}",
        fact.id, fact.statement
    );
    assert_eq!(row.supersedes_fact_id, None, "{}", fact.statement);
}

#[test]
fn passive_copula_does_not_supersede_unrelated_active_facts() {
    let dir = TempDir::new().unwrap();
    let store = store_at(&dir);
    let ep = episode(&store, "ports");

    let port = add_fact(
        &store,
        ep,
        "Server port is 8080",
        "2026-07-01T00:00:00Z",
        false,
    );
    let limit = add_fact(
        &store,
        ep,
        "Echo power limit is 130W.",
        "2026-07-01T00:00:00Z",
        false,
    );

    // Same subject shape, but the copula complement is a passive participle.
    // Explicit predicate/object would otherwise look like a scalar replacement.
    let built = add_fact_explicit(
        &store,
        ep,
        "Server port is built by Forge",
        ("Server", "port", "built by Forge"),
        "2026-07-02T00:00:00Z",
        true,
    );
    let moved = add_fact(
        &store,
        ep,
        "Server port was moved to 9090",
        "2026-07-03T00:00:00Z",
        true,
    );
    let stored = add_fact(
        &store,
        ep,
        "Server port is stored in Vault",
        "2026-07-04T00:00:00Z",
        true,
    );
    let reviewed = add_fact(
        &store,
        ep,
        "Server port was reviewed by Quinn",
        "2026-07-05T00:00:00Z",
        true,
    );
    let moved_after_comma = add_fact(
        &store,
        ep,
        "Noted Monday, Server port was moved to 9090",
        "2026-07-06T00:00:00Z",
        true,
    );
    let stored_limit = add_fact_explicit(
        &store,
        ep,
        "Echo power limit is stored in the rack file",
        ("Echo", "power_limit", "stored in the rack file"),
        "2026-07-02T00:00:00Z",
        true,
    );

    for passive in [
        &built,
        &moved,
        &stored,
        &reviewed,
        &moved_after_comma,
        &stored_limit,
    ] {
        assert_eq!(
            passive.supersedes_fact_id, None,
            "passive statement superseded an active fact: {}",
            passive.statement
        );
    }
    assert_still_active(&store, &port);
    assert_still_active(&store, &limit);

    let report = store
        .consolidate(Some("semantic"), Some("ports"), true)
        .unwrap();
    assert_eq!(report["supersessions_applied"], 0);
    assert_eq!(report["conflicts_detected"], 0);
    assert_still_active(&store, &port);
    assert_still_active(&store, &limit);
    assert_eq!(reload(&store, built.id).status, "active");
    assert_eq!(reload(&store, stored_limit.id).status, "active");
}

#[test]
fn active_supersession_respects_comma_boundaries_and_known_relations() {
    let dir = TempDir::new().unwrap();
    let store = store_at(&dir);
    let ep = episode(&store, "active");

    let port = add_fact(
        &store,
        ep,
        "Server port is 8080",
        "2026-07-01T00:00:00Z",
        false,
    );
    let replaced = add_fact(
        &store,
        ep,
        "Server port is 9090",
        "2026-07-02T00:00:00Z",
        true,
    );
    assert_eq!(replaced.supersedes_fact_id, Some(port.id));
    assert_eq!(reload(&store, port.id).status, "superseded");
    assert_eq!(reload(&store, replaced.id).status, "active");

    let limit = add_fact(
        &store,
        ep,
        "Echo power limit is 130W.",
        "2026-07-01T00:00:00Z",
        false,
    );
    let limit_set = add_fact(
        &store,
        ep,
        "Echo power limit is set to 140W.",
        "2026-07-02T00:00:00Z",
        true,
    );
    assert_eq!(limit_set.supersedes_fact_id, Some(limit.id));

    // Trailing passive or corrective clause must not cancel the active assignment.
    let relay = add_fact(
        &store,
        ep,
        "Relay port is 8080",
        "2026-07-01T00:00:00Z",
        false,
    );
    let relay_not = add_fact(
        &store,
        ep,
        "Relay port is 9090, not 8080",
        "2026-07-02T00:00:00Z",
        true,
    );
    assert_eq!(relay_not.supersedes_fact_id, Some(relay.id));

    let edge = add_fact(
        &store,
        ep,
        "Edge port is 8080",
        "2026-07-01T00:00:00Z",
        false,
    );
    let edge_which = add_fact(
        &store,
        ep,
        "Edge port is 9090, which was built by Forge",
        "2026-07-02T00:00:00Z",
        false,
    );
    assert_eq!(edge_which.supersedes_fact_id, None);
    let edge_report = store
        .consolidate(Some("semantic"), Some("active"), true)
        .unwrap();
    assert!(edge_report["supersessions_applied"].as_u64().unwrap() >= 1);
    assert_eq!(reload(&store, edge.id).status, "superseded");
    assert_eq!(reload(&store, edge_which.id).status, "active");

    // Comma-bounded "not Alpha" is a correction, not a whole-prefix negation veto.
    let alice = add_fact_explicit(
        &store,
        ep,
        "Alice works at Alpha",
        ("Alice", "location", "Alpha"),
        "2026-07-01T00:00:00Z",
        false,
    );
    let alice_not = add_fact_explicit(
        &store,
        ep,
        "Alice works at Beta, not Alpha",
        ("Alice", "location", "Beta"),
        "2026-07-02T00:00:00Z",
        true,
    );
    assert_eq!(alice_not.supersedes_fact_id, Some(alice.id));
    assert_eq!(reload(&store, alice.id).status, "superseded");
    assert_eq!(reload(&store, alice_not.id).status, "active");

    let role = add_fact(
        &store,
        ep,
        "Alice role is engineer",
        "2026-07-01T00:00:00Z",
        false,
    );
    let role_not = add_fact(
        &store,
        ep,
        "Alice role is captain, not engineer",
        "2026-07-03T00:00:00Z",
        true,
    );
    assert_eq!(role_not.supersedes_fact_id, Some(role.id));

    let jerusalem = add_fact(
        &store,
        ep,
        "398. Christianity was founded in the city of Jerusalem.",
        "2026-01-01T00:00:00Z",
        false,
    );
    let taipei = add_fact(
        &store,
        ep,
        "475. Christianity was founded in the city of Taipei.",
        "2026-02-01T00:00:00Z",
        false,
    );
    let philippe = add_fact(
        &store,
        ep,
        "49. Israel was founded by Philippe.",
        "2026-01-01T00:00:00Z",
        false,
    );
    let ada = add_fact(
        &store,
        ep,
        "50. Israel was founded by Ada.",
        "2026-02-01T00:00:00Z",
        false,
    );
    let relations = store
        .consolidate(Some("semantic"), Some("active"), true)
        .unwrap();
    assert!(relations["supersessions_applied"].as_u64().unwrap() >= 2);
    assert_eq!(reload(&store, jerusalem.id).status, "superseded");
    assert_eq!(reload(&store, taipei.id).status, "active");
    assert_eq!(reload(&store, philippe.id).status, "superseded");
    assert_eq!(reload(&store, ada.id).status, "active");
}

#[test]
fn banking_passive_pair_stays_independent_under_consolidate_and_sleep() {
    let dir = TempDir::new().unwrap();
    let store = store_at(&dir);
    let ep = episode(&store, "banking");
    let withdrawal = add_fact(
        &store,
        ep,
        "The wrong exchange rate was used for my cash withdrawal",
        "2026-06-01T00:00:00Z",
        true,
    );
    let purchase = add_fact(
        &store,
        ep,
        "The wrong exchange rate was used when I purchased an item.",
        "2026-06-02T00:00:00Z",
        true,
    );
    assert_eq!(purchase.supersedes_fact_id, None);
    assert_eq!(
        store
            .consolidate(Some("semantic"), Some("banking"), true)
            .unwrap()["supersessions_applied"],
        0
    );

    store
        .set_vector("fact", withdrawal.id, "opp07-embed", &[1.0, 0.01, 0.0])
        .unwrap();
    store
        .set_vector("fact", purchase.id, "opp07-embed", &[1.0, 0.02, 0.0])
        .unwrap();
    let cfg = Config {
        state_root: dir.path().to_path_buf(),
        vault_root: dir.path().join("vault"),
        ..Config::default()
    };
    let sleep = store
        .sleep_consolidate(&cfg, None, Some("semantic"), Some("banking"), true)
        .unwrap();
    assert_eq!(sleep["near_duplicates_superseded"], 0);
    assert_eq!(reload(&store, withdrawal.id).status, "active");
    assert_eq!(reload(&store, purchase.id).status, "active");
    assert_eq!(
        reload(&store, withdrawal.id).statement,
        "The wrong exchange rate was used for my cash withdrawal"
    );
    assert_eq!(
        reload(&store, purchase.id).statement,
        "The wrong exchange rate was used when I purchased an item."
    );
}

struct EmbedMock {
    endpoint: String,
    hits: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl EmbedMock {
    fn spawn() -> Self {
        Self::spawn_embedding(vec![1.0, 0.0])
    }

    fn spawn_embedding(vector: Vec<f32>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let hits_bg = hits.clone();
        let stop_bg = stop.clone();
        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        if let Some(count) = answer_embed(stream, &vector) {
                            hits_bg.fetch_add(count, Ordering::SeqCst);
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => thread::sleep(Duration::from_millis(5)),
                }
            }
        });
        Self {
            endpoint: format!("http://{addr}/v1/embeddings"),
            hits,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for EmbedMock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn answer_embed(stream: std::net::TcpStream, vector: &[f32]) -> Option<usize> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    if reader.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let mut len = 0usize;
    loop {
        line.clear();
        if reader.read_line(&mut line).ok()? == 0 {
            return None;
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((key, value)) = line.split_once(':')
            && key.eq_ignore_ascii_case("content-length")
        {
            len = value.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0; len];
    if len > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    let calls = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|v| v.get("input").and_then(Value::as_array).map(|a| a.len()))
        .unwrap_or(1);
    let payload = format!(
        "{{\"data\":[{{\"embedding\":{}}}]}}",
        serde_json::to_string(vector).ok()?
    );
    let header = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        payload.len()
    );
    let mut out = stream;
    out.write_all(header.as_bytes()).ok()?;
    out.write_all(payload.as_bytes()).ok()?;
    Some(calls)
}

fn wait_healthy(base: &str) {
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    for _ in 0..50 {
        if client.get(format!("{base}/health")).send().is_ok() {
            return;
        }
        thread::sleep(Duration::from_millis(20));
    }
    panic!("server did not become healthy at {base}");
}

#[test]
fn post_search_lexical_mode_skips_vectors_and_reports_keyword_only() {
    let mock = EmbedMock::spawn();
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    fs::write(
        vault.join("needle.md"),
        "# Needle\nopp07lexneedle is recorded in the handbook.\n",
    )
    .unwrap();
    fs::write(
        vault.join("other.md"),
        "# Other\nzzzzunrelated banana pudding sits on a shelf.\n",
    )
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let mut cfg = Config {
        vault_root: vault,
        state_root: state.clone(),
        model: "opp07-embed".into(),
        endpoints: vec![mock.endpoint.clone()],
        bind: addr,
        timeout_ms: 2_000,
        ..Config::default()
    };
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&state).unwrap();
    let ep = episode(&store, "lex");
    let other_ep = episode(&store, "otherlex");
    let needle = add_fact(
        &store,
        ep,
        "opp07lexneedle is the lexical marker.",
        "2026-07-01T00:00:00Z",
        false,
    );
    let unrelated = add_fact(
        &store,
        other_ep,
        "zzzzunrelated banana pudding sits alone.",
        "2026-07-01T00:00:00Z",
        false,
    );
    store
        .set_vector("fact", needle.id, "opp07-embed", &[1.0, 0.0])
        .unwrap();
    store
        .set_vector("fact", unrelated.id, "opp07-embed", &[1.0, 0.0])
        .unwrap();
    drop(store);
    let after_index = mock.hits.load(Ordering::SeqCst);
    assert!(after_index > 0, "index build must call the embedder");

    cfg.endpoints = vec![mock.endpoint.clone()];
    thread::spawn(move || {
        let _ = http::serve(cfg);
    });
    let base = format!("http://{addr}");
    wait_healthy(&base);
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();

    let lexical: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "opp07lexneedle",
            "mode": "lexical",
            "limit": 10
        }))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(
        mock.hits.load(Ordering::SeqCst),
        after_index,
        "lexical mode must not call the embedder"
    );
    assert_eq!(lexical["mode"], "keyword-only");
    assert!(!lexical["results"].as_array().unwrap().is_empty());
    let lexical_blob = serde_json::to_string(&lexical).unwrap();
    assert!(lexical_blob.contains("opp07lexneedle"));
    assert!(
        !lexical_blob.contains("zzzzunrelated"),
        "vector-only neighbor leaked into lexical mode: {lexical_blob}"
    );
    let mem = lexical["memory_records"].as_array().unwrap();
    assert!(!mem.is_empty());
    assert!(mem.iter().all(|hit| hit["retrieval_mode"] == "lexical"));

    let hybrid: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "opp07lexneedle",
            "mode": "hybrid",
            "limit": 10
        }))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert!(mock.hits.load(Ordering::SeqCst) > after_index);
    assert_eq!(hybrid["mode"], "hybrid");
    let hybrid_blob = serde_json::to_string(&hybrid).unwrap();
    assert!(hybrid_blob.contains("zzzzunrelated"));
    let hybrid_mem = hybrid["memory_records"].as_array().unwrap();
    assert!(
        hybrid_mem
            .iter()
            .all(|hit| hit["retrieval_mode"] == "hybrid")
    );
}

#[test]
fn n10_wal_checkpoint_busy_is_reported_and_clears_after_the_reader_drops() {
    let dir = TempDir::new().unwrap();
    let store = store_at(&dir);
    store
        .add_episode(&NewEpisode {
            layer: "agent_memory".into(),
            corpus: "wal".into(),
            title: "wal busy".into(),
            content: "x".repeat(4096),
            source: "opp07".into(),
        })
        .unwrap();
    let db = MemoryStore::db_path(dir.path());
    let reader = rusqlite::Connection::open(&db).unwrap();
    reader.execute_batch("BEGIN DEFERRED;").unwrap();
    let n: i64 = reader
        .query_row("SELECT COUNT(*) FROM episodes", [], |row| row.get(0))
        .unwrap();
    assert!(n >= 1);
    let (busy, log, checkpointed) = store.checkpoint_wal().unwrap();
    assert_eq!(
        busy, 1,
        "expected busy checkpoint, log={log} checkpointed={checkpointed}"
    );
    assert!(
        log > 0 && checkpointed <= log,
        "log={log} checkpointed={checkpointed}"
    );
    drop(store);
    let err = MemoryStore::close_and_checkpoint_pool(dir.path()).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("WAL checkpoint busy"),
        "missing busy report: {msg}"
    );
    assert!(msg.contains("frames"), "{msg}");
    assert!(msg.contains("checkpointed"), "{msg}");
    drop(reader);
    MemoryStore::close_and_checkpoint_pool(dir.path()).unwrap();
    let (busy_after, _, _) = MemoryStore::open(dir.path())
        .unwrap()
        .checkpoint_wal()
        .unwrap();
    assert_eq!(busy_after, 0);
}

#[test]
fn viewer_and_folio_csp_allows_inline_script_and_style_only() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let cfg = Config {
        vault_root: vault,
        state_root: state,
        endpoints: vec![],
        bind: addr,
        ..Config::default()
    };
    index::build(&cfg).unwrap();
    thread::spawn(move || {
        let _ = http::serve(cfg);
    });
    let base = format!("http://{addr}");
    wait_healthy(&base);
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    let expected = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none';";
    for path in ["/viewer", "/folio"] {
        let resp = client.get(format!("{base}{path}")).send().unwrap();
        assert_eq!(resp.status(), 200, "{path}");
        let csp = resp
            .headers()
            .get("content-security-policy")
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(csp, expected, "{path}");
        assert!(csp.starts_with("default-src 'self';"));
        assert!(!csp.contains("default-src 'self' 'unsafe-inline'"));
        let html = resp.text().unwrap();
        assert!(html.contains("<style>"), "{path} dropped inline style");
        assert!(html.contains("<script>"), "{path} dropped inline script");
        assert!(
            html.contains("function esc(s)"),
            "{path} dropped inline script body"
        );
        assert!(
            !html.contains("<script src="),
            "{path} gained an external script"
        );
    }
}

#[test]
fn opaque_id_wrapper_keeps_percent_and_currency_clauses() {
    let id = "a1b2c3d4e5f67890";
    let mut kept = vec![
        json!({
            "record_type": "episode",
            "id": 7,
            "score": 0.2,
            "excerpt": format!(
                "batch {id} 5%\nbatch {id} $5\nbatch {id} 1-3\nAtlas deploys on Warp host port 8080."
            )
        }),
        json!({
            "record_type": "fact",
            "id": 70,
            "episode_id": 7,
            "status": "active",
            "score": 0.9,
            "excerpt": "Atlas deploys on Warp host port 8080."
        }),
    ];
    prune_episode_stubs_with_facts(&mut kept, None);
    let episode = kept
        .iter()
        .find(|hit| hit["record_type"] == "episode")
        .expect("percent and currency lines must survive");
    assert_eq!(episode["exception_preserved"], true);
    let excerpt = episode["excerpt"].as_str().unwrap();
    assert!(excerpt.contains("5%"), "{excerpt}");
    assert!(excerpt.contains("$5"), "{excerpt}");
    assert!(
        !excerpt.contains("1-3"),
        "opaque range wrapper leaked: {excerpt}"
    );

    let mut wrapper_only = vec![
        json!({
            "record_type": "episode",
            "id": 8,
            "excerpt": format!("batch {id} 1-3\nAtlas deploys on Warp host port 8080.")
        }),
        json!({
            "record_type": "fact",
            "id": 80,
            "episode_id": 8,
            "status": "active",
            "excerpt": "Atlas deploys on Warp host port 8080."
        }),
    ];
    prune_episode_stubs_with_facts(&mut wrapper_only, None);
    assert!(
        wrapper_only
            .iter()
            .all(|hit| hit["record_type"] != "episode"),
        "bare opaque id wrapper must still be dropped"
    );
}

#[test]
fn scalar_participle_with_by_agent_is_passive_not_scalar_supersession() {
    let dir = TempDir::new().unwrap();
    let store = store_at(&dir);
    let ep = episode(&store, "tickets");

    let urgent = add_fact(
        &store,
        ep,
        "Ticket 42 is urgent",
        "2026-07-01T00:00:00Z",
        false,
    );
    let completed = add_fact(
        &store,
        ep,
        "Ticket 42 was completed by Alice",
        "2026-07-02T00:00:00Z",
        true,
    );
    assert_eq!(
        completed.supersedes_fact_id, None,
        "passive completion event must not supersede an unrelated active fact"
    );
    assert_still_active(&store, &urgent);

    let enabled = add_fact(
        &store,
        ep,
        "Server status is enabled",
        "2026-07-01T00:00:00Z",
        false,
    );
    let disabled = add_fact(
        &store,
        ep,
        "Server status is disabled",
        "2026-07-02T00:00:00Z",
        true,
    );
    assert_eq!(
        disabled.supersedes_fact_id,
        Some(enabled.id),
        "bare scalar state flip must still supersede"
    );
    assert_eq!(reload(&store, enabled.id).status, "superseded");
}

#[test]
fn active_primary_clause_and_scalar_state_still_supersede() {
    let dir = TempDir::new().unwrap();
    let store = store_at(&dir);
    let ep = episode(&store, "scalar");

    let alpha = add_fact_explicit(
        &store,
        ep,
        "Alice works at Alpha",
        ("Alice", "location", "Alpha"),
        "2026-07-01T00:00:00Z",
        false,
    );
    let beta = add_fact_explicit(
        &store,
        ep,
        "Alice works at Beta, which was built by Acme",
        ("Alice", "location", "Beta"),
        "2026-07-02T00:00:00Z",
        true,
    );
    assert_eq!(
        beta.supersedes_fact_id,
        Some(alpha.id),
        "relative passive clause vetoed an active works-at update"
    );
    assert_eq!(reload(&store, alpha.id).status, "superseded");
    assert_eq!(reload(&store, beta.id).status, "active");

    let enabled = add_fact(
        &store,
        ep,
        "Server status is enabled",
        "2026-07-01T00:00:00Z",
        false,
    );
    let disabled = add_fact(
        &store,
        ep,
        "Server status is disabled",
        "2026-07-02T00:00:00Z",
        true,
    );
    assert_eq!(
        disabled.supersedes_fact_id,
        Some(enabled.id),
        "scalar state adjective was treated as a passive verb"
    );
    assert_eq!(reload(&store, enabled.id).status, "superseded");
    assert_eq!(reload(&store, disabled.id).status, "active");

    for (before, after) in [
        ("Cache state is expired", "Cache state is current"),
        ("TLS mode is required", "TLS mode is optional"),
        ("Door status is locked", "Door status is unlocked"),
    ] {
        let old = add_fact(&store, ep, before, "2026-08-01T00:00:00Z", false);
        let new = add_fact(&store, ep, after, "2026-08-02T00:00:00Z", true);
        assert_eq!(
            new.supersedes_fact_id,
            Some(old.id),
            "scalar pair did not supersede: {before} -> {after}"
        );
    }
}

#[test]
fn explicit_lexical_mode_empty_is_not_embedding_offline() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    fs::write(vault.join("handbook.md"), "# Handbook\nports and relays.\n").unwrap();
    let index_cfg = Config {
        vault_root: vault,
        state_root: state.clone(),
        endpoints: vec![],
        ..Config::default()
    };
    let index = index::build(&index_cfg).unwrap();
    let search_cfg = Config {
        endpoints: vec!["http://127.0.0.1:9/v1/embeddings".into()],
        timeout_ms: 200,
        ..index_cfg
    };
    let embedder = thaladex_memory::embedding::Embedder::new(&search_cfg).unwrap();
    let lexical = thaladex_memory::search::search_with_config(
        &index,
        &search_cfg,
        &embedder,
        "zzznomatchtoken99",
        5,
        &thaladex_memory::search::SearchOptions {
            mode: thaladex_memory::search::SearchMode::Lexical,
            ..thaladex_memory::search::SearchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(lexical["mode"], "keyword-only");
    assert!(lexical["results"].as_array().unwrap().is_empty());
    assert_eq!(lexical["why_empty"], "lexical_only_no_match");
    assert_eq!(lexical["completeness"]["degraded"], false);
}

#[test]
fn mcp_keyword_only_stays_when_memory_vectors_are_incompatible() {
    let build_mock = EmbedMock::spawn_embedding(vec![1.0, 0.0, 0.0]);
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    fs::write(
        vault.join("needle.md"),
        "# Needle\nopp07fallbackneedle is in the vault page.\n",
    )
    .unwrap();
    let mut cfg = Config {
        vault_root: vault,
        state_root: state.clone(),
        model: "opp07-embed".into(),
        endpoints: vec![build_mock.endpoint.clone()],
        timeout_ms: 2_000,
        ..Config::default()
    };
    index::build(&cfg).unwrap();
    drop(build_mock);

    let search_mock = EmbedMock::spawn_embedding(vec![1.0, 0.0]);
    cfg.endpoints = vec![search_mock.endpoint.clone()];
    let store = MemoryStore::open(&state).unwrap();
    let ep = episode(&store, "fallback");
    let fact = add_fact(
        &store,
        ep,
        "opp07fallbackneedle is the lexical memory marker.",
        "2026-07-01T00:00:00Z",
        false,
    );
    store
        .set_vector("fact", fact.id, "opp07-embed", &[1.0, 0.0, 0.0])
        .unwrap();
    drop(store);

    let mismatched = thaladex_memory::mcp::call(
        &cfg,
        "search",
        &json!({"query": "opp07fallbackneedle", "limit": 5}),
    )
    .unwrap();
    assert_eq!(
        mismatched["mode"], "keyword-only",
        "incompatible memory vectors must not promote keyword-only to hybrid: {mismatched}"
    );
    let mem = mismatched["memory_records"].as_array().unwrap();
    assert!(!mem.is_empty());
    assert!(
        mem.iter().all(|hit| hit["retrieval_mode"] == "lexical"),
        "{mismatched}"
    );

    let store = MemoryStore::open(&state).unwrap();
    store
        .set_vector("fact", fact.id, "opp07-embed", &[1.0, 0.0])
        .unwrap();
    drop(store);
    let matched = thaladex_memory::mcp::call(
        &cfg,
        "search",
        &json!({"query": "opp07fallbackneedle", "limit": 5}),
    )
    .unwrap();
    assert_eq!(matched["mode"], "hybrid", "{matched}");
    let matched_mem = matched["memory_records"].as_array().unwrap();
    assert!(
        matched_mem
            .iter()
            .any(|hit| hit["retrieval_mode"] == "hybrid"),
        "{matched}"
    );
}
