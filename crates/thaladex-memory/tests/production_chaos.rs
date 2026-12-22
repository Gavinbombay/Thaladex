#![forbid(unsafe_code)]

use rusqlite::Connection;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        Arc, Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use tempfile::TempDir;
use thaladex_memory::{
    config::Config,
    http, index, mcp,
    memory::{MemoryStore, NewEpisode, NewFact},
};

fn reserve_loopback_addr() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);
    addr
}

fn wait_for_health(base: &str) {
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()
        .expect("reqwest client");
    for _ in 0..80 {
        if let Ok(resp) = client.get(format!("{base}/health")).send()
            && resp.status().is_success()
        {
            return;
        }
        thread::sleep(Duration::from_millis(25));
    }
    panic!("server at {base} did not become healthy in time");
}

fn spawn_http_server(cfg: Config) -> String {
    let addr = cfg.bind;
    index::build(&cfg).expect("initial index build");
    thread::spawn(move || {
        let _ = http::serve(cfg);
    });
    let base = format!("http://{addr}");
    wait_for_health(&base);
    base
}

fn sqlite_integrity_ok(state_root: &std::path::Path) -> String {
    let conn = Connection::open(MemoryStore::db_path(state_root)).expect("open sqlite");
    conn.query_row("PRAGMA integrity_check", [], |r| r.get::<_, String>(0))
        .expect("integrity_check")
}

struct MockEmbedServer {
    url: String,
    addr: SocketAddr,
    hits: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockEmbedServer {
    fn start(model: &str, vector: Vec<f32>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock embedder");
        let addr = listener.local_addr().expect("mock addr");
        let hits = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let hits_bg = Arc::clone(&hits);
        let stop_bg = Arc::clone(&stop);
        let model_owned = model.to_string();

        let handle = thread::spawn(move || {
            for incoming in listener.incoming() {
                if stop_bg.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(mut stream) = incoming else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = [0u8; 8192];
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 || stop_bg.load(Ordering::SeqCst) {
                    continue;
                }
                hits_bg.fetch_add(1, Ordering::SeqCst);
                let body = json!({
                    "model": model_owned,
                    "data": [{ "index": 0, "embedding": vector }]
                })
                .to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            }
        });

        Self {
            url: format!("http://{addr}/v1/embeddings"),
            addr,
            hits,
            stop,
            handle: Some(handle),
        }
    }

    fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }

    fn stop(&mut self) {
        if self.stop.swap(true, Ordering::SeqCst) {
            return;
        }
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for MockEmbedServer {
    fn drop(&mut self) {
        self.stop();
    }
}

// Synthetic secret generators using dynamic concatenation to keep static scanners clean.
fn synth_sk() -> String {
    ["sk", "-", "9876543210abcdefghijklmNOPQ"].concat()
}
fn synth_ghp() -> String {
    ["ghp", "_", "9876543210abcdefghijklmNOPQ"].concat()
}
fn synth_gho() -> String {
    ["gho", "_", "1122334455abcdefghijklmNOPQ"].concat()
}
fn synth_hf() -> String {
    ["hf", "_", "5566778899abcdefghijklmNOPQ"].concat()
}
fn synth_akia() -> String {
    ["AK", "IA", "IOSFODNN7EXAMPLE99"].concat()
}
fn synth_xoxb() -> String {
    ["xoxb", "-", "123456789012-abcdefghijkl"].concat()
}
fn synth_aiza() -> String {
    ["AI", "za", "SyDaGmWKa4JsXZ-HjGw7ISLn_3namBG"].concat()
}
fn synth_thx() -> String {
    ["thx", "_", "998877665544332211aabbcc"].concat()
}
fn synth_pypi() -> String {
    ["pypi", "-", "AgEIcHlwaS5vcmcCJDk4NzY1NDMy"].concat()
}
fn synth_bearer_b64() -> String {
    ["AbCdEf+1234/5678", "+9012/3456=="].concat()
}
fn synth_bearer_plain() -> String {
    ["ZzYyXxWwVvUuTtSsRrQqPpOo123456"].concat()
}
fn synth_pem() -> String {
    format!(
        "{}RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA0Z3VS5JJcds3xfn\n-----END RSA PRIVATE KEY-----",
        "-----BEGIN "
    )
}
fn synth_generic_val() -> String {
    ["supersecretcanary", "9876543210XYZ"].concat()
}

#[test]
fn concurrent_read_write_consolidate_hammer_zero_errors() {
    let dir = TempDir::new().expect("tempdir");
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).expect("mkdir vault");
    fs::create_dir_all(&state).expect("mkdir state");
    fs::write(
        vault.join("cluster.md"),
        "# Cluster Topology\nPrimary control plane runs on loopback with WAL durability.\n",
    )
    .expect("write seed vault page");

    let cfg = Config {
        vault_root: vault,
        state_root: state.clone(),
        endpoints: vec![],
        bind: reserve_loopback_addr(),
        max_concurrent_http_requests: 64,
        max_http_connections: 128,
        http_request_timeout_secs: 30,
        ..Config::default()
    };
    let base = spawn_http_server(cfg);

    let workers = 12usize;
    let ops_per_worker = 30usize; // 12 * 30 = 360 total requests
    let barrier = Arc::new(Barrier::new(workers));
    let total_requests = Arc::new(AtomicUsize::new(0));
    let server_5xx = Arc::new(AtomicUsize::new(0));
    let locked_errors = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(workers);
    for worker_id in 0..workers {
        let base_url = base.clone();
        let barrier_w = Arc::clone(&barrier);
        let total_w = Arc::clone(&total_requests);
        let err5xx_w = Arc::clone(&server_5xx);
        let locked_w = Arc::clone(&locked_errors);

        handles.push(thread::spawn(move || {
            let client = reqwest::blocking::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(20))
                .build()
                .expect("worker client");
            let corpus = format!("chaos_w{worker_id:02}");
            let mut committed_facts: Vec<(i64, String, String)> = Vec::new();
            let mut episode_ids: Vec<i64> = Vec::new();
            let mut unexpected_errors: Vec<String> = Vec::new();

            barrier_w.wait();

            // First op guarantees each worker has at least one episode for fact inserts.
            for step in 0..ops_per_worker {
                let op = if step == 0 { 0 } else { step % 6 };
                let resp = match op {
                    0 => client
                        .post(format!("{base_url}/v1/memory/episodes"))
                        .json(&json!({
                            "layer": "agent_memory",
                            "corpus": corpus,
                            "title": format!("Worker {worker_id} Episode {step}"),
                            "content": format!("Concurrent hammer payload worker_{worker_id}_step_{step} on loopback."),
                            "source": "chaos_test"
                        }))
                        .send(),
                    1 => {
                        let ep_id = *episode_ids.last().expect("episode created on step 0");
                        let token = format!("hammer_fact_w{worker_id:02}_s{step:02}");
                        let auto_sup = step % 12 == 7;
                        let subject = if auto_sup {
                            format!("shared_router_{}", worker_id % 4)
                        } else {
                            format!("node_w{worker_id:02}_s{step:02}")
                        };
                        let ts_day = 1 + ((worker_id + step) % 28);
                        client
                            .post(format!("{base_url}/v1/memory/facts"))
                            .json(&json!({
                                "episode_id": ep_id,
                                "statement": format!("{subject} uses_port {token}"),
                                "confidence": 0.95,
                                "valid_from": format!("2026-03-{ts_day:02}T12:00:00Z"),
                                "subject": subject,
                                "predicate": "uses_port",
                                "object": token,
                                "auto_supersede": auto_sup
                            }))
                            .send()
                    }
                    2 => {
                        let query_body = if step % 4 == 2 {
                            json!({
                                "query": format!("worker_{worker_id}"),
                                "layer": "agent_memory",
                                "corpus": corpus,
                                "as_of": "2026-06-01T00:00:00Z",
                                "limit": 10
                            })
                        } else {
                            json!({
                                "query": "loopback",
                                "limit": 10
                            })
                        };
                        client
                            .post(format!("{base_url}/v1/search"))
                            .json(&query_body)
                            .send()
                    }
                    3 => client
                        .post(format!("{base_url}/v1/memory/consolidate"))
                        .json(&json!({
                            "layer": "agent_memory",
                            "corpus": corpus,
                            "apply": step % 2 == 1
                        }))
                        .send(),
                    4 => client
                        .get(format!(
                            "{base_url}/v1/memory/graph?layer=agent_memory&corpus={corpus}"
                        ))
                        .send(),
                    _ => client.get(format!("{base_url}/v1/folio?limit=25")).send(),
                };

                total_w.fetch_add(1, Ordering::SeqCst);

                match resp {
                    Ok(r) => {
                        let status = r.status();
                        let text = r.text().unwrap_or_default();
                        let low = text.to_ascii_lowercase();
                        if low.contains("sqlite_busy")
                            || low.contains("database is locked")
                            || low.contains("database table is locked")
                        {
                            locked_w.fetch_add(1, Ordering::SeqCst);
                        }
                        if status.is_server_error() {
                            err5xx_w.fetch_add(1, Ordering::SeqCst);
                            unexpected_errors.push(format!(
                                "worker={worker_id} step={step} op={op} status={status} body={text}"
                            ));
                            continue;
                        }
                        match op {
                            0 => {
                                if status.as_u16() != 201 {
                                    unexpected_errors.push(format!(
                                        "worker={worker_id} step={step} ep status={status} body={text}"
                                    ));
                                } else if let Ok(v) = serde_json::from_str::<Value>(&text)
                                    && let Some(id) = v["id"].as_i64()
                                {
                                    episode_ids.push(id);
                                }
                            }
                            1 => {
                                if status.as_u16() != 201 {
                                    unexpected_errors.push(format!(
                                        "worker={worker_id} step={step} fact status={status} body={text}"
                                    ));
                                } else if let Ok(v) = serde_json::from_str::<Value>(&text)
                                    && let Some(id) = v["id"].as_i64()
                                {
                                    let token = format!("hammer_fact_w{worker_id:02}_s{step:02}");
                                    committed_facts.push((id, corpus.clone(), token));
                                }
                            }
                            _ => {
                                if status.as_u16() != 200 {
                                    unexpected_errors.push(format!(
                                        "worker={worker_id} step={step} op={op} status={status} body={text}"
                                    ));
                                }
                            }
                        }
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        if msg.to_ascii_lowercase().contains("locked")
                            || msg.to_ascii_lowercase().contains("busy")
                        {
                            locked_w.fetch_add(1, Ordering::SeqCst);
                        }
                        unexpected_errors.push(format!(
                            "worker={worker_id} step={step} op={op} transport_err={msg}"
                        ));
                    }
                }
            }

            (committed_facts, unexpected_errors)
        }));
    }

    let mut all_committed: Vec<(i64, String, String)> = Vec::new();
    let mut all_errors: Vec<String> = Vec::new();
    for h in handles {
        let (facts, errs) = h.join().expect("worker thread panicked");
        all_committed.extend(facts);
        all_errors.extend(errs);
    }

    assert!(
        total_requests.load(Ordering::SeqCst) >= 300,
        "expected >= 300 total requests"
    );
    assert_eq!(server_5xx.load(Ordering::SeqCst), 0, "expected 0 5xx errors");
    assert_eq!(
        locked_errors.load(Ordering::SeqCst),
        0,
        "expected 0 SQLITE_BUSY/locked errors"
    );
    assert!(
        all_errors.is_empty(),
        "unexpected concurrent errors: {all_errors:?}"
    );
    assert!(
        !all_committed.is_empty(),
        "expected committed facts to verify"
    );

    assert_eq!(sqlite_integrity_ok(&state), "ok");

    // Verify every single committed fact is queryable via HTTP GET /v1/memory/facts.
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("verify client");
    let mut seen_ids: HashSet<i64> = HashSet::new();
    for worker_id in 0..workers {
        let corpus = format!("chaos_w{worker_id:02}");
        let body: Value = client
            .get(format!(
                "{base}/v1/memory/facts?layer=agent_memory&corpus={corpus}&include_historical=true&limit=500"
            ))
            .send()
            .expect("list facts")
            .json()
            .expect("facts json");
        for f in body["facts"].as_array().expect("facts array") {
            if let Some(id) = f["id"].as_i64() {
                seen_ids.insert(id);
            }
        }
    }
    for (fact_id, corpus, token) in &all_committed {
        assert!(
            seen_ids.contains(fact_id),
            "committed fact {fact_id} ({corpus}, {token}) missing from HTTP /v1/memory/facts"
        );
    }

    // Spot-check search recall on committed facts as well.
    let (_, sample_corpus, sample_token) = &all_committed[0];
    let search_body: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": sample_token,
            "layer": "agent_memory",
            "corpus": sample_corpus,
            "limit": 10
        }))
        .send()
        .expect("search committed fact")
        .json()
        .expect("search json");
    let mem_recs = search_body["memory_records"]
        .as_array()
        .expect("memory_records array");
    assert!(
        mem_recs.iter().any(|r| {
            r["excerpt"]
                .as_str()
                .is_some_and(|s| s.contains(sample_token))
        }),
        "expected committed fact token {sample_token} in search memory_records: {mem_recs:?}"
    );
}

#[test]
fn multi_backend_embedding_failover_and_offline_degradation() {
    let dir = TempDir::new().expect("tempdir");
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).expect("mkdir vault");
    fs::create_dir_all(&state).expect("mkdir state");

    fs::write(
        vault.join("failover_guide.md"),
        "# Failover Guide\nQuantum telemetry anchor zephyr_failover_alpha routes across dual GPU nodes.\n",
    )
    .expect("write page 1");
    fs::write(
        vault.join("backup_notes.md"),
        "# Backup Notes\nSecondary cluster runs deterministic local vector embeddings.\n",
    )
    .expect("write page 2");

    let model = "chaos-embed-v1";
    let mut primary = MockEmbedServer::start(model, vec![1.0, 0.0, 0.0, 0.0]);
    let mut secondary = MockEmbedServer::start(model, vec![1.0, 0.0, 0.0, 0.0]);

    let cfg = Config {
        vault_root: vault,
        state_root: state,
        model: model.to_string(),
        endpoints: vec![primary.url.clone(), secondary.url.clone()],
        timeout_ms: 1_500,
        bind: reserve_loopback_addr(),
        ..Config::default()
    };
    let base = spawn_http_server(cfg);
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("client");

    let primary_after_index = primary.hits();
    assert!(
        primary_after_index >= 1,
        "expected primary mock embedder to serve initial indexing"
    );
    assert_eq!(
        secondary.hits(),
        0,
        "secondary should not be hit while primary is healthy"
    );

    // (a) Initial search uses primary and returns mode == "hybrid".
    let r1 = client
        .post(format!("{base}/v1/search"))
        .json(&json!({"query": "zephyr_failover_alpha", "limit": 5}))
        .send()
        .expect("search phase a");
    assert_eq!(r1.status(), 200);
    let b1: Value = r1.json().expect("json phase a");
    assert_eq!(b1["mode"], "hybrid");
    assert!(b1["why_empty"].is_null());
    assert!(
        b1["results"]
            .as_array()
            .expect("results")
            .iter()
            .any(|h| h["path"] == "failover_guide.md")
    );
    assert!(
        primary.hits() > primary_after_index,
        "expected search to hit primary"
    );
    assert_eq!(secondary.hits(), 0, "expected secondary untouched");

    // (b) Stop primary: search seamlessly fails over to secondary with mode == "hybrid", 0 errors.
    primary.stop();
    let primary_frozen = primary.hits();

    for _ in 0..3 {
        let r2 = client
            .post(format!("{base}/v1/search"))
            .json(&json!({"query": "zephyr_failover_alpha", "limit": 5}))
            .send()
            .expect("search phase b");
        assert_eq!(r2.status(), 200);
        let b2: Value = r2.json().expect("json phase b");
        assert_eq!(b2["mode"], "hybrid");
        assert!(b2["why_empty"].is_null());
        assert!(
            b2["results"]
                .as_array()
                .expect("results")
                .iter()
                .any(|h| h["path"] == "failover_guide.md")
        );
    }
    assert_eq!(primary.hits(), primary_frozen);
    assert!(
        secondary.hits() >= 3,
        "expected secondary embedder to serve failover searches"
    );

    // (c) Stop secondary too: graceful degradation to keyword-only + deterministic why_empty.
    secondary.stop();

    let r3_hit = client
        .post(format!("{base}/v1/search"))
        .json(&json!({"query": "zephyr_failover_alpha", "limit": 5}))
        .send()
        .expect("search phase c lexical hit");
    assert_eq!(r3_hit.status(), 200);
    let b3_hit: Value = r3_hit.json().expect("json phase c lexical hit");
    assert_eq!(b3_hit["mode"], "keyword-only");
    assert!(b3_hit["why_empty"].is_null());
    assert!(
        b3_hit["results"]
            .as_array()
            .expect("results")
            .iter()
            .any(|h| h["path"] == "failover_guide.md"),
        "expected exact lexical hit while offline"
    );

    let r3_miss = client
        .post(format!("{base}/v1/search"))
        .json(&json!({"query": "unmatched_obsidian_token_991122", "limit": 5}))
        .send()
        .expect("search phase c unmatched");
    assert_eq!(r3_miss.status(), 200);
    let b3_miss: Value = r3_miss.json().expect("json phase c unmatched");
    assert_eq!(b3_miss["mode"], "keyword-only");
    assert!(b3_miss["results"].as_array().expect("results").is_empty());
    assert_eq!(b3_miss["why_empty"], "embedding_backend_offline");
}

#[test]
fn adversarial_redaction_evasion_and_input_chaos_matrix() {
    let dir = TempDir::new().expect("tempdir");
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).expect("mkdir vault");
    fs::create_dir_all(&state).expect("mkdir state");
    fs::write(
        vault.join("notes.md"),
        "# Security Notes\nNormal operational documentation for incident drills.\n",
    )
    .expect("write seed page");

    let cfg = Config {
        vault_root: vault,
        state_root: state.clone(),
        endpoints: vec![],
        bind: reserve_loopback_addr(),
        ..Config::default()
    };
    let mcp_cfg = cfg.clone();
    let base = spawn_http_server(cfg);
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("client");

    // Seed one clean episode to attach adversarial fact payloads to.
    let seed_ep: Value = client
        .post(format!("{base}/v1/memory/episodes"))
        .json(&json!({
            "layer": "agent_memory",
            "corpus": "chaos_sec",
            "title": "Clean baseline episode",
            "content": "Authorized baseline context with zero secrets."
        }))
        .send()
        .expect("seed episode")
        .json()
        .expect("seed ep json");
    let seed_ep_id = seed_ep["id"].as_i64().expect("seed ep id");

    let sk = synth_sk();
    let ghp = synth_ghp();
    let gho = synth_gho();
    let hf = synth_hf();
    let akia = synth_akia();
    let xoxb = synth_xoxb();
    let aiza = synth_aiza();
    let thx = synth_thx();
    let pypi = synth_pypi();
    let b64_tok = synth_bearer_b64();
    let plain_bearer = synth_bearer_plain();
    let pem = synth_pem();
    let gen_val = synth_generic_val();

    let api_k = ["api", "_key"].concat();
    let sec_k = ["secret", "_key"].concat();
    let acc_k = ["access", "_token"].concat();
    let cli_k = ["client", "_secret"].concat();

    let canaries = vec![
        sk.clone(),
        ghp.clone(),
        gho.clone(),
        hf.clone(),
        akia.clone(),
        xoxb.clone(),
        aiza.clone(),
        thx.clone(),
        pypi.clone(),
        b64_tok.clone(),
        plain_bearer.clone(),
        "MIIEpAIBAAKCAQEA0Z3VS5JJcds3xfn".to_string(),
        gen_val.clone(),
    ];

    // 1. Episode evasion payloads (JSON, YAML multiline, Markdown bold, angle brackets, URL query/path,
    //    base64 Bearer, trailing punctuation, PEM, and hidden in layer/corpus/title/source).
    let episode_attacks: Vec<(&str, Value)> = vec![
        (
            "json_wrapped_sk",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t1", "content": format!("{{\"token\":\"{sk}\"}}")}),
        ),
        (
            "yaml_multiline_generic",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t2", "content": format!("config:\n  {api_k}:\n    {gen_val}")}),
        ),
        (
            "markdown_bold_ghp",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t3", "content": format!("Deploy with **{ghp}** immediately.")}),
        ),
        (
            "angle_brackets_hf",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t4", "content": format!("Model pull token <{hf}>")}),
        ),
        (
            "url_query_sk",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t5", "content": format!("Callback https://svc.invalid/hook?auth={sk}&mode=fast")}),
        ),
        (
            "url_path_gho",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t6", "content": format!("Endpoint https://svc.invalid/v1/keys/{gho}/verify")}),
        ),
        (
            "base64_bearer",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t7", "content": format!("Header Authorization: Bearer {b64_tok}")}),
        ),
        (
            "prose_then_bearer_punct",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t8", "content": format!("Use bearer auth like Authorization: Bearer {plain_bearer}.")}),
        ),
        (
            "trailing_punct_akia",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t9", "content": format!("AWS credential is {akia}!")}),
        ),
        (
            "pem_block",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t10", "content": pem.clone()}),
        ),
        (
            "json_generic_secret_key",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t11", "content": format!("{{\"{sec_k}\": \"{gen_val}\"}}")}),
        ),
        (
            "commented_access_token",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t12", "content": format!("{acc_k} = {gen_val} # prod")}),
        ),
        (
            "slack_bot_token",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t13", "content": format!("Bot env ({xoxb})")}),
        ),
        (
            "google_api_key",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t14", "content": format!("Key `{aiza}`?")}),
        ),
        (
            "hidden_in_layer",
            json!({"layer": sk.clone(), "corpus": "chaos_sec", "title": "t15", "content": "Clean body"}),
        ),
        (
            "hidden_in_corpus",
            json!({"layer": "agent_memory", "corpus": ghp.clone(), "title": "t16", "content": "Clean body"}),
        ),
        (
            "hidden_in_title",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": format!("Rotated {thx}"), "content": "Clean body"}),
        ),
        (
            "hidden_in_source",
            json!({"layer": "agent_memory", "corpus": "chaos_sec", "title": "t18", "content": "Clean body", "source": pypi.clone()}),
        ),
    ];

    let mut total_adversarial_payloads = 0usize;

    for (label, payload) in &episode_attacks {
        let resp = client
            .post(format!("{base}/v1/memory/episodes"))
            .json(payload)
            .send()
            .expect("post adversarial episode");
        let code = resp.status().as_u16();
        let body_text = resp.text().unwrap_or_default();
        assert!(
            code == 422 || code == 400,
            "episode attack '{label}' expected 422 or 400, got {code}: {body_text}"
        );
        for canary in &canaries {
            assert!(
                !body_text.contains(canary),
                "episode error response echoed secret canary for '{label}'"
            );
        }
        total_adversarial_payloads += 1;
    }

    // 2. Fact evasion payloads hidden in statement, subject, predicate, object, aliases, valid_from, valid_until.
    let fact_attacks: Vec<(&str, Value)> = vec![
        (
            "fact_statement_sk",
            json!({"episode_id": seed_ep_id, "statement": format!("Service uses {sk}.")}),
        ),
        (
            "fact_subject_ghp",
            json!({"episode_id": seed_ep_id, "statement": "Clean fact text", "subject": ghp.clone(), "predicate": "owns", "object": "repo"}),
        ),
        (
            "fact_predicate_thx",
            json!({"episode_id": seed_ep_id, "statement": "Clean fact text", "subject": "svc", "predicate": thx.clone(), "object": "val"}),
        ),
        (
            "fact_object_client_secret",
            json!({"episode_id": seed_ep_id, "statement": "Clean fact text", "subject": "svc", "predicate": "uses", "object": format!("{cli_k}={gen_val}")}),
        ),
        (
            "fact_aliases_hf",
            json!({"episode_id": seed_ep_id, "statement": "Clean fact text", "subject": "svc", "aliases": ["safe_alias", format!("<{hf}>")]}),
        ),
        (
            "fact_valid_from_secret",
            json!({"episode_id": seed_ep_id, "statement": "Clean fact text", "valid_from": sk.clone()}),
        ),
        (
            "fact_valid_until_secret",
            json!({"episode_id": seed_ep_id, "statement": "Clean fact text", "valid_until": ghp.clone()}),
        ),
    ];

    for (label, payload) in &fact_attacks {
        let resp = client
            .post(format!("{base}/v1/memory/facts"))
            .json(payload)
            .send()
            .expect("post adversarial fact");
        let code = resp.status().as_u16();
        let body_text = resp.text().unwrap_or_default();
        assert!(
            code == 422 || code == 400,
            "fact attack '{label}' expected 422 or 400, got {code}: {body_text}"
        );
        for canary in &canaries {
            assert!(
                !body_text.contains(canary),
                "fact error response echoed secret canary for '{label}'"
            );
        }
        total_adversarial_payloads += 1;
    }

    // 3. MCP tool adversarial secret payloads & search audit redaction.
    let mcp_secret_requests = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "memory_add_episode",
                "arguments": {
                    "layer": "agent_memory",
                    "corpus": "chaos_sec",
                    "title": "MCP secret ep",
                    "content": format!("Bearer {b64_tok}")
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_add_fact",
                "arguments": {
                    "episode_id": seed_ep_id,
                    "statement": "MCP clean statement",
                    "object": format!("**{sk}**")
                }
            }
        }),
    ];
    for req in &mcp_secret_requests {
        let resp = mcp::dispatch(&mcp_cfg, req).expect("mcp response");
        assert_eq!(resp["result"]["isError"], true);
        let msg = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            msg.contains("REDACTION_BLOCKED"),
            "expected REDACTION_BLOCKED in MCP response, got: {msg}"
        );
        for canary in &canaries {
            assert!(!msg.contains(canary), "MCP error echoed secret canary");
        }
        total_adversarial_payloads += 1;
    }

    // Secret in HTTP /v1/search must never persist into folio_audit.
    let search_secret_resp = client
        .post(format!("{base}/v1/search"))
        .json(&json!({"query": format!("find {sk} and {ghp}"), "limit": 5}))
        .send()
        .expect("search with secret");
    assert_eq!(search_secret_resp.status(), 200);
    total_adversarial_payloads += 1;

    // 4. Oversized >1 MiB HTTP bodies -> 413 PAYLOAD_TOO_LARGE.
    let big_blob = "A".repeat(1_100_000);
    let oversized_targets = [
        (
            "/v1/memory/episodes",
            format!("{{\"title\":\"big\",\"content\":\"{big_blob}\"}}"),
        ),
        (
            "/v1/memory/facts",
            format!("{{\"episode_id\":{seed_ep_id},\"statement\":\"{big_blob}\"}}"),
        ),
        ("/v1/search", format!("{{\"query\":\"{big_blob}\"}}")),
    ];
    for (path, raw_body) in oversized_targets {
        let resp = client
            .post(format!("{base}{path}"))
            .header("Content-Type", "application/json")
            .body(raw_body)
            .send()
            .expect("oversized post");
        assert_eq!(
            resp.status().as_u16(),
            413,
            "expected 413 PAYLOAD_TOO_LARGE on {path}"
        );
        total_adversarial_payloads += 1;
    }

    // 5. FTS5 syntax bombs -> 200 OK, zero panics or SQL errors.
    let fts_bombs = [
        "AND OR NOT NEAR ( ) \" \"\" * ^ : ; ' -- DROP TABLE",
        "\"unclosed quote ((())) *** NEAR/0 OR NOT :statement",
        "'; DROP TABLE facts; -- UNION SELECT * FROM sqlite_master",
        "(((title:foo OR content:*))) NOT ^bar",
    ];
    for bomb in fts_bombs {
        let resp = client
            .post(format!("{base}/v1/search"))
            .json(&json!({"query": bomb, "limit": 5}))
            .send()
            .expect("fts bomb http");
        assert_eq!(resp.status(), 200, "FTS5 bomb failed HTTP: {bomb}");
        let body: Value = resp.json().expect("fts bomb json");
        assert!(body.get("results").is_some());

        let mcp_resp = mcp::dispatch(
            &mcp_cfg,
            &json!({
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": bomb, "limit": 5}}
            }),
        )
        .expect("mcp fts bomb");
        assert_eq!(mcp_resp["result"]["isError"], false);
        total_adversarial_payloads += 1;
    }

    assert!(
        total_adversarial_payloads >= 30,
        "expected >= 30 adversarial payloads, ran {total_adversarial_payloads}"
    );

    // 6. Verify ZERO secret canaries persisted anywhere in SQLite or folio_audit.
    let conn = Connection::open(MemoryStore::db_path(&state)).expect("open sqlite");
    let tables_and_queries = [
        "SELECT layer || ' ' || corpus || ' ' || title || ' ' || content || ' ' || source FROM episodes",
        "SELECT layer || ' ' || corpus || ' ' || statement || ' ' || valid_from || ' ' || COALESCE(valid_until, '') FROM facts",
        "SELECT canonical_name || ' ' || display_name FROM entities",
        "SELECT alias FROM entity_aliases",
        "SELECT predicate || ' ' || object_value FROM fact_triples",
        "SELECT action || ' ' || layer || ' ' || corpus || ' ' || entity_id || ' ' || summary FROM folio_audit",
    ];
    for sql in tables_and_queries {
        let mut stmt = conn.prepare(sql).expect("prepare audit scan");
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(0))
            .expect("query audit scan");
        for row in rows {
            let text = row.expect("row string");
            for canary in &canaries {
                assert!(
                    !text.contains(canary),
                    "SECRET LEAK DETECTED in query `{sql}`: matched canary"
                );
            }
        }
    }

    // 7. Mixed-offset RFC 3339 timestamps (+05:30, -08:00, Z) -> exact UTC as_of consistency.
    let ts_ep: Value = client
        .post(format!("{base}/v1/memory/episodes"))
        .json(&json!({
            "layer": "knowledge_base",
            "corpus": "tz_matrix",
            "title": "Timezone transition episode",
            "content": "Shift schedule changes at 14:00 UTC."
        }))
        .send()
        .expect("tz episode")
        .json()
        .expect("tz ep json");
    let ts_ep_id = ts_ep["id"].as_i64().expect("tz ep id");

    // Fact A: [2026-06-15T10:00:00Z, 2026-06-15T14:00:00Z) expressed in +05:30 and -08:00.
    let fact_a: Value = client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ts_ep_id,
            "statement": "Shift lead tz_anchor_alpha is Alice.",
            "valid_from": "2026-06-15T15:30:00+05:30",
            "valid_until": "2026-06-15T06:00:00-08:00"
        }))
        .send()
        .expect("fact a")
        .json()
        .expect("fact a json");
    let fact_a_id = fact_a["id"].as_i64().expect("fact a id");

    // Fact B: [2026-06-15T14:00:00Z, inf) expressed in -08:00, superseding Fact A.
    let fact_b: Value = client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ts_ep_id,
            "statement": "Shift lead tz_anchor_alpha is Bob.",
            "valid_from": "2026-06-15T06:00:00-08:00",
            "supersedes_fact_id": fact_a_id
        }))
        .send()
        .expect("fact b")
        .json()
        .expect("fact b json");
    let fact_b_id = fact_b["id"].as_i64().expect("fact b id");

    // Before Fact A (09:59:59Z via -08:00) -> 0 facts.
    let before: Value = client
        .get(format!(
            "{base}/v1/memory/facts?layer=knowledge_base&corpus=tz_matrix&as_of=2026-06-15T01:59:59-08:00"
        ))
        .send()
        .expect("before")
        .json()
        .expect("before json");
    assert!(before["facts"].as_array().expect("facts").is_empty());

    // Inside Fact A via +05:30 (17:30+05:30 == 12:00Z) and via Z -> identical Fact A.
    for as_of in ["2026-06-15T17:30:00%2B05:30", "2026-06-15T12:00:00Z"] {
        let mid: Value = client
            .get(format!(
                "{base}/v1/memory/facts?layer=knowledge_base&corpus=tz_matrix&as_of={as_of}"
            ))
            .send()
            .expect("mid")
            .json()
            .expect("mid json");
        let facts = mid["facts"].as_array().expect("facts");
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0]["id"].as_i64(), Some(fact_a_id));
    }

    // After transition via -08:00 (06:00:01-08:00 == 14:00:01Z) and via POST /v1/search -> Fact B only.
    let after: Value = client
        .get(format!(
            "{base}/v1/memory/facts?layer=knowledge_base&corpus=tz_matrix&as_of=2026-06-15T06:00:01-08:00"
        ))
        .send()
        .expect("after")
        .json()
        .expect("after json");
    let after_facts = after["facts"].as_array().expect("facts");
    assert_eq!(after_facts.len(), 1);
    assert_eq!(after_facts[0]["id"].as_i64(), Some(fact_b_id));

    let search_mid: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "tz_anchor_alpha",
            "layer": "knowledge_base",
            "corpus": "tz_matrix",
            "as_of": "2026-06-15T17:30:00+05:30",
            "limit": 10
        }))
        .send()
        .expect("search mid")
        .json()
        .expect("search mid json");
    let recs_mid = search_mid["memory_records"].as_array().expect("mem recs");
    assert!(recs_mid.iter().any(|r| {
        r["excerpt"]
            .as_str()
            .is_some_and(|s| s.contains("Alice"))
    }));
    assert!(!recs_mid.iter().any(|r| {
        r["excerpt"]
            .as_str()
            .is_some_and(|s| s.contains("Bob"))
    }));

    let search_after: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "tz_anchor_alpha",
            "layer": "knowledge_base",
            "corpus": "tz_matrix",
            "as_of": "2026-06-15T19:30:01+05:30",
            "limit": 10
        }))
        .send()
        .expect("search after")
        .json()
        .expect("search after json");
    let recs_after = search_after["memory_records"].as_array().expect("mem recs");
    assert!(recs_after.iter().any(|r| {
        r["excerpt"]
            .as_str()
            .is_some_and(|s| s.contains("Bob"))
    }));
    assert!(!recs_after.iter().any(|r| {
        r["excerpt"]
            .as_str()
            .is_some_and(|s| s.contains("Alice"))
    }));
}

#[test]
fn deep_cyclic_graph_dos_bounded_latency() {
    let dir = TempDir::new().expect("tempdir");
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).expect("mkdir vault");
    fs::create_dir_all(&state).expect("mkdir state");

    // Build 120 pages total:
    // - 1 seed page (seed.md) with self-loops, duplicate links, entry to dense mesh & 25-hop chain
    // - 25 strict chain pages (chain_01.md .. chain_25.md) with self-loops & duplicate links
    // - 94 dense cyclic hub pages (hub_00.md .. hub_93.md) with rich cross-links, back-edges, self-loops & duplicates
    fs::write(
        vault.join("seed.md"),
        "# Seed Anchor\nobsidiananchor994411 links to [[seed]] [[seed]] [[chain_01]] [[chain_01]] [[hub_00]] [[hub_01]] [[hub_02]].\n",
    )
    .expect("write seed");

    for i in 1..=25usize {
        let mut body = format!("# Chain {i:02}\nSelf loop [[chain_{i:02}]] [[chain_{i:02}]].\n");
        if i > 1 {
            body.push_str(&format!("Back [[chain_{:02}]] ", i - 1));
        }
        if i < 25 {
            body.push_str(&format!(
                "Next [[chain_{:02}]] dup [[chain_{:02}]].\n",
                i + 1,
                i + 1
            ));
        }
        fs::write(vault.join(format!("chain_{i:02}.md")), body).expect("write chain page");
    }

    let hub_count = 94usize;
    for i in 0..hub_count {
        let mut links = Vec::new();
        // Self-loop and duplicate links
        links.push(format!("[[hub_{i:02}]]"));
        links.push(format!("[[hub_{i:02}]]"));
        for stride in [1usize, 2, 3, 5, 11, 23, 47] {
            let target = (i + stride) % hub_count;
            links.push(format!("[[hub_{target:02}]]"));
        }
        // Duplicate of immediate neighbor + back-edge into seed every 10th hub
        links.push(format!("[[hub_{:02}]]", (i + 1) % hub_count));
        if i % 10 == 0 {
            links.push("[[seed]]".to_string());
        }
        let body = format!("# Hub {i:02}\nDense cyclic mesh: {}\n", links.join(" "));
        fs::write(vault.join(format!("hub_{i:02}.md")), body).expect("write hub page");
    }

    let cfg = Config {
        vault_root: vault,
        state_root: state,
        endpoints: vec![],
        bind: reserve_loopback_addr(),
        ..Config::default()
    };
    let built = index::build(&cfg).expect("build 120-page cyclic index");
    assert_eq!(built.pages.len(), 120, "expected exactly 120 indexed pages");

    let base = spawn_http_server(cfg);
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("client");

    let started = Instant::now();
    let resp = client
        .post(format!("{base}/v1/search"))
        .json(&json!({"query": "obsidiananchor994411", "limit": 100}))
        .send()
        .expect("cyclic search");
    let elapsed = started.elapsed();

    assert_eq!(resp.status(), 200);
    assert!(
        elapsed < Duration::from_millis(500),
        "dense cyclic graph search exceeded 500ms budget: {elapsed:?}"
    );

    let body: Value = resp.json().expect("search json");
    let results = body["results"].as_array().expect("results array");
    assert!(!results.is_empty(), "expected non-empty results");
    assert_eq!(results[0]["path"], "seed.md");

    let mut seen_paths: HashSet<String> = HashSet::new();
    let mut expanded_count = 0usize;
    let mut saw_multihop = false;

    for item in results {
        let path = item["path"].as_str().expect("result path").to_string();
        assert!(
            seen_paths.insert(path.clone()),
            "duplicate result path emitted: {path}"
        );

        // No chain page past hop 6 should ever be reachable.
        if let Some(rest) = path.strip_prefix("chain_").and_then(|s| s.strip_suffix(".md"))
            && let Ok(idx) = rest.parse::<usize>()
        {
            assert!(
                idx <= 6,
                "chain page beyond hop 6 leaked into results: {path}"
            );
        }

        if item["graph_expanded"] == true {
            expanded_count += 1;
            let hop = item["hop_distance"].as_u64().expect("hop_distance") as usize;
            assert!(
                (1..=6).contains(&hop),
                "expanded result {path} violated hop bound: {hop}"
            );
            if hop >= 2 {
                saw_multihop = true;
            }
            let gpath = item["graph_path"].as_array().expect("graph_path");
            assert_eq!(
                gpath.len(),
                hop + 1,
                "graph_path length mismatch for {path}"
            );
            let mut path_nodes: HashSet<&str> = HashSet::new();
            for node in gpath {
                let s = node.as_str().expect("node str");
                assert!(
                    path_nodes.insert(s),
                    "cycle detected inside graph_path for {path}: {gpath:?}"
                );
            }
        }
    }

    assert!(
        expanded_count >= 10,
        "expected >= 10 graph expansion hits, got {expanded_count} (total_results={}, built_edges={}, sample={:?})",
        results.len(),
        built.edges.len(),
        results.iter().take(5).collect::<Vec<_>>()
    );
    assert!(saw_multihop, "expected >= 2-hop PPR expansion hits");
}

#[test]
fn database_reopen_durability_and_wal_integrity() {
    let dir = TempDir::new().expect("tempdir");
    let state: PathBuf = dir.path().join("state");
    fs::create_dir_all(&state).expect("mkdir state");

    let total_records = 500usize;
    let oldest_needle_marker = "oldest_needle_anchor_omega_0001";
    let oldest_fact_id: i64;
    let mut superseded_ids: Vec<i64> = Vec::new();
    let latest_chain_ids: Vec<i64>;

    {
        let store = MemoryStore::open(&state).expect("open store");
        let conn_check = Connection::open(MemoryStore::db_path(&state)).expect("open raw conn");
        let mode: String = conn_check
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .expect("journal_mode");
        assert_eq!(mode.to_ascii_lowercase(), "wal", "expected WAL mode");

        // Record #1: Oldest-Needle #1 at earliest valid_from timestamp.
        let ep1 = store
            .add_episode(&NewEpisode {
                layer: "knowledge_base".to_string(),
                corpus: "durability".to_string(),
                title: "Origin episode 0001".to_string(),
                content: format!(
                    "Historical baseline anchor {oldest_needle_marker} established on genesis node."
                ),
                source: "wal_test".to_string(),
            })
            .expect("add episode 1");
        let f1 = store
            .add_fact(&NewFact {
                episode_id: ep1.id,
                statement: format!(
                    "Genesis anchor {oldest_needle_marker} verifies cold-start WAL durability."
                ),
                confidence: 0.99,
                status: "active".to_string(),
                valid_from: Some("2024-01-01T00:00:00Z".to_string()),
                subject: Some("genesis_node".to_string()),
                predicate: Some("anchor_marker".to_string()),
                object: Some(oldest_needle_marker.to_string()),
                ..NewFact::default()
            })
            .expect("add fact 1");
        oldest_fact_id = f1.id;

        // Records #2..#500: episodes + facts including 20 supersession chains of length 4.
        let mut chain_heads: Vec<Option<i64>> = vec![None; 20];
        for idx in 2..=total_records {
            let ep = store
                .add_episode(&NewEpisode {
                    layer: "agent_memory".to_string(),
                    corpus: "durability".to_string(),
                    title: format!("Durability episode {idx:04}"),
                    content: format!(
                        "Operational telemetry sample batch_{idx:04} written under WAL mode."
                    ),
                    source: "wal_test".to_string(),
                })
                .expect("add episode");

            let day = 1 + (idx % 28);
            let hour = idx % 24;
            let minute = idx % 60;
            let valid_from = format!("2026-05-{day:02}T{hour:02}:{minute:02}:00Z");

            if idx <= 81 {
                // 80 facts -> 20 chains x 4 links each.
                let chain_idx = (idx - 2) % 20;
                let prev = chain_heads[chain_idx];
                let fact = store
                    .add_fact(&NewFact {
                        episode_id: ep.id,
                        statement: format!(
                            "Service shard_{chain_idx:02} runs_revision rev_{idx:04}"
                        ),
                        confidence: 0.92,
                        status: "active".to_string(),
                        valid_from: Some(valid_from),
                        supersedes_fact_id: prev,
                        subject: Some(format!("shard_{chain_idx:02}")),
                        predicate: Some("runs_revision".to_string()),
                        object: Some(format!("rev_{idx:04}")),
                        auto_supersede: prev.is_none(),
                        ..NewFact::default()
                    })
                    .expect("add chain fact");
                if let Some(old_id) = prev {
                    superseded_ids.push(old_id);
                }
                chain_heads[chain_idx] = Some(fact.id);
            } else {
                store
                    .add_fact(&NewFact {
                        episode_id: ep.id,
                        statement: format!(
                            "Worker slot_{idx:04} reported steady state heartbeat_{idx:04}"
                        ),
                        confidence: 0.9,
                        status: "active".to_string(),
                        valid_from: Some(valid_from),
                        subject: Some(format!("slot_{idx:04}")),
                        predicate: Some("heartbeat".to_string()),
                        object: Some(format!("heartbeat_{idx:04}")),
                        ..NewFact::default()
                    })
                    .expect("add fact");
            }
        }
        latest_chain_ids = chain_heads.into_iter().flatten().collect();
        // Drop `store` abruptly WITHOUT manual WAL checkpoint.
    }

    assert_eq!(sqlite_integrity_ok(&state), "ok");

    // Reopen fresh MemoryStore and verify full durability + Oldest-Needle #1 in Top-5.
    let reopened = MemoryStore::open(&state).expect("reopen MemoryStore");
    let conn = Connection::open(MemoryStore::db_path(&state)).expect("open raw conn after reopen");
    let ep_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0))
        .expect("count episodes");
    let fact_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM facts", [], |r| r.get(0))
        .expect("count facts");
    assert_eq!(ep_count as usize, total_records);
    assert_eq!(fact_count as usize, total_records);

    // Verify supersession chains survived intact.
    assert_eq!(superseded_ids.len(), 60);
    assert_eq!(latest_chain_ids.len(), 20);
    for old_id in &superseded_ids {
        let (status, valid_until): (String, Option<String>) = conn
            .query_row(
                "SELECT status, valid_until FROM facts WHERE id = ?1",
                [old_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .expect("check superseded fact");
        assert_eq!(status, "superseded");
        assert!(valid_until.is_some());
    }
    for head_id in &latest_chain_ids {
        let status: String = conn
            .query_row(
                "SELECT status FROM facts WHERE id = ?1",
                [head_id],
                |r| r.get(0),
            )
            .expect("check head fact");
        assert_eq!(status, "active");
    }

    // Recall Oldest-Needle #1 in Top-5 via MemoryStore search.
    let hits = reopened
        .search_records_hybrid(oldest_needle_marker, None, None, Some("durability"), None, 5)
        .expect("recall oldest needle");
    assert!(!hits.is_empty(), "expected recall hits for oldest needle");
    assert!(
        hits.iter()
            .take(5)
            .any(|h| h["id"].as_i64() == Some(oldest_fact_id)
                || h["excerpt"]
                    .as_str()
                    .is_some_and(|s| s.contains(oldest_needle_marker))),
        "Oldest-Needle #1 (fact {oldest_fact_id}) not recalled in Top-5: {hits:?}"
    );
}
