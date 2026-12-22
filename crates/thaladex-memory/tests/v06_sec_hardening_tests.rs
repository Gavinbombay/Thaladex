use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::Duration;
use tempfile::tempdir;
use thaladex_memory::{
    config::Config,
    embedding::Embedder,
    http,
    index,
    memory::{BatchEpisodeInput, BatchIngestRequest, MemoryStore, NewEpisode, NewFact},
    redaction,
};

fn test_config(root: &Path, endpoints: Vec<String>) -> Config {
    let vault = root.join("vault");
    let state = root.join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints,
        compile_cache_entries: Some(64),
        ..Default::default()
    }
}

#[test]
fn cand003_unkeyed_source_ref_withdrawal_blocks_resurrection_and_preserves_scope() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path(), Vec::new());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // 1. Scoped withdrawal with zero matching rows must NOT poison empty store.
    let noop = store
        .withdraw_source_scoped(
            Some("ghost-ref"),
            None,
            None,
            Some("cleanup"),
            Some("layer_a"),
            Some("corpus_a"),
        )
        .unwrap();
    assert_eq!(noop["tombstoned_events"].as_u64().unwrap(), 0);
    let ghost_allowed = store
        .ingest_batch(&BatchIngestRequest {
            episodes: vec![BatchEpisodeInput {
                layer: "layer_a".to_string(),
                corpus: "corpus_a".to_string(),
                title: "ghost-later".to_string(),
                content: "legitimate later write".to_string(),
                source: "ghost-ref".to_string(),
                source_ref: Some("ghost-ref".to_string()),
                ..Default::default()
            }],
            facts: Vec::new(),
        }, None, "")
        .unwrap();
    assert_eq!(ghost_allowed["episodes_created"].as_u64().unwrap(), 1);

    // 2. Insert unkeyed episode in (layer_a, corpus_a) and withdraw by source_ref.
    store
        .ingest_batch(&BatchIngestRequest {
            episodes: vec![BatchEpisodeInput {
                layer: "layer_a".to_string(),
                corpus: "corpus_a".to_string(),
                title: "unkeyed-ep".to_string(),
                content: "sensitive withdrawn unkeyed payload".to_string(),
                source: "doc-alpha".to_string(),
                source_ref: Some("doc-alpha".to_string()),
                ..Default::default()
            }],
            facts: Vec::new(),
        }, None, "")
        .unwrap();
    let wd = store
        .withdraw_source_scoped(
            Some("doc-alpha"),
            None,
            None,
            Some("user request"),
            Some("layer_a"),
            Some("corpus_a"),
        )
        .unwrap();
    assert_eq!(wd["withdrawn_episodes"].as_array().unwrap().len(), 1);
    assert!(wd["tombstoned_events"].as_u64().unwrap() >= 1);

    // 3. Re-ingest via ingest_batch in same scope must fail.
    let err_batch = store
        .ingest_batch(&BatchIngestRequest {
            episodes: vec![BatchEpisodeInput {
                layer: "layer_a".to_string(),
                corpus: "corpus_a".to_string(),
                title: "unkeyed-ep-retry".to_string(),
                content: "attempted resurrection".to_string(),
                source: "doc-alpha".to_string(),
                source_ref: Some("doc-alpha".to_string()),
                ..Default::default()
            }],
            facts: Vec::new(),
        }, None, "")
        .unwrap_err();
    assert!(
        err_batch.to_string().contains("source_ref_tombstoned"),
        "unexpected error: {err_batch}"
    );

    // 4. Re-ingest via legacy add_episode in same scope must fail.
    let err_ep = store
        .add_episode(&NewEpisode {
            layer: "layer_a".to_string(),
            corpus: "corpus_a".to_string(),
            title: "legacy-retry".to_string(),
            content: "attempted resurrection via add_episode".to_string(),
            source: "doc-alpha".to_string(),
        })
        .unwrap_err();
    assert!(
        err_ep.to_string().contains("source_ref_tombstoned"),
        "unexpected error: {err_ep}"
    );

    // 5. Same source_ref in a DIFFERENT corpus remains allowed.
    let other_corpus = store
        .add_episode(&NewEpisode {
            layer: "layer_a".to_string(),
            corpus: "corpus_b".to_string(),
            title: "other-corpus".to_string(),
            content: "allowed in different corpus".to_string(),
            source: "doc-alpha".to_string(),
        })
        .unwrap();
    assert!(other_corpus.id > 0);

    // 6. Unrelated source_ref in the SAME scope remains allowed.
    let unrelated = store
        .add_episode(&NewEpisode {
            layer: "layer_a".to_string(),
            corpus: "corpus_a".to_string(),
            title: "unrelated-ep".to_string(),
            content: "allowed unrelated write".to_string(),
            source: "doc-beta".to_string(),
        })
        .unwrap();
    assert!(unrelated.id > 0);

    // 7. Unscoped withdrawal blocks across ALL layers/corpora.
    store
        .withdraw_source_scoped(Some("doc-global"), None, None, Some("global"), None, None)
        .unwrap();
    let err_global = store
        .add_episode(&NewEpisode {
            layer: "layer_z".to_string(),
            corpus: "corpus_z".to_string(),
            title: "global-retry".to_string(),
            content: "blocked globally".to_string(),
            source: "doc-global".to_string(),
        })
        .unwrap_err();
    assert!(err_global.to_string().contains("source_ref_tombstoned"));

    // 8. HTTP layer maps source_ref_tombstoned to 409 Conflict on both single and batch routes.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let mut http_cfg = cfg.clone();
    http_cfg.bind = addr;
    thread::spawn(move || {
        let _ = http::serve(http_cfg);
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
    let r_single = client
        .post(format!("{base}/v1/memory/episodes"))
        .json(&json!({
            "layer": "layer_a",
            "corpus": "corpus_a",
            "title": "http-single",
            "content": "resurrect",
            "source": "doc-alpha"
        }))
        .send()
        .unwrap();
    assert_eq!(r_single.status().as_u16(), 409);
    let j_single: Value = r_single.json().unwrap();
    assert_eq!(j_single["code"], "SOURCE_REF_TOMBSTONED");

    let r_batch = client
        .post(format!("{base}/v1/memory/ingest/batch"))
        .json(&json!({
            "episodes": [{
                "layer": "layer_a",
                "corpus": "corpus_a",
                "title": "http-batch",
                "content": "resurrect",
                "source": "doc-alpha",
                "source_ref": "doc-alpha"
            }]
        }))
        .send()
        .unwrap();
    assert_eq!(r_batch.status().as_u16(), 409);
    let j_batch: Value = r_batch.json().unwrap();
    assert_eq!(j_batch["code"], "SOURCE_REF_TOMBSTONED");
}

#[test]
fn cand009_redaction_blocks_stripe_and_password_keys_and_allows_thread_token() {
    let stripe_live = format!("{}{}", "sk_live_", "1234567890abcdefghij");
    assert_eq!(
        redaction::check_secrets(&stripe_live).unwrap_err().rule,
        "stripe_live_key"
    );
    let stripe_rk = format!("{}{}", "rk_live_", "1234567890abcdefghij");
    assert_eq!(
        redaction::check_secrets(&stripe_rk).unwrap_err().rule,
        "stripe_restricted_key"
    );
    let stripe_test = format!("{}{}", "sk_test_", "1234567890abcdefghij");
    assert_eq!(
        redaction::check_secrets(&stripe_test).unwrap_err().rule,
        "stripe_test_key"
    );
    let stripe_rtest = format!("{}{}", "rk_test_", "1234567890abcdefghij");
    assert_eq!(
        redaction::check_secrets(&stripe_rtest).unwrap_err().rule,
        "stripe_restricted_test_key"
    );

    let fake_val = "SuperLongSecretValue12345";
    for key in [
        "password",
        "db_password",
        "passwd",
        "api_secret",
        "auth_token",
        "refresh_token",
        "bearer_token",
        "aws_secret_access_key",
        "signing_secret",
        "webhook_secret",
    ] {
        let sample = format!("{key} = \"{fake_val}\"");
        assert_eq!(
            redaction::check_secrets(&sample).unwrap_err().rule,
            "generic_secret_assignment",
            "expected block for {key}"
        );
    }

    // Must allow CL-Bench 402b799b Thread-Token identifier.
    assert!(redaction::check_secrets("Thread-Token: thread::O_tTCo7rcuGClwnFpJe-kVA::").is_ok());
    // Must allow ordinary prose.
    assert!(redaction::check_secrets("Remember to rotate password weekly.").is_ok());
}

#[test]
fn cand010_embed_missing_skips_retracted_and_withdrawn_records() {
    let seen_inputs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();

    let seen_srv = Arc::clone(&seen_inputs);
    let stop_srv = Arc::clone(&stop);
    let handle = thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = vec![0u8; 65536];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let body = req.split("\r\n\r\n").nth(1).unwrap_or("{}");
                    let j: Value = serde_json::from_str(body).unwrap_or(json!({}));
                    let mut data = Vec::new();
                    if let Some(arr) = j["input"].as_array() {
                        let mut guard = seen_srv.lock().unwrap();
                        for (i, item) in arr.iter().enumerate() {
                            guard.push(item.as_str().unwrap_or("").to_string());
                            data.push(json!({"index": i, "embedding": [0.1, 0.2, 0.3, 0.4]}));
                        }
                    } else if let Some(s) = j["input"].as_str() {
                        seen_srv.lock().unwrap().push(s.to_string());
                        data.push(json!({"index": 0, "embedding": [0.1, 0.2, 0.3, 0.4]}));
                    }
                    let resp_body = json!({"data": data}).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path(), vec![format!("http://{addr}/v1/embeddings")]);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ep_active = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".to_string(),
            corpus: "default".to_string(),
            title: "active-ep".to_string(),
            content: "ACTIVE_EMBED_OK".to_string(),
            source: "src-active".to_string(),
        })
        .unwrap();
    let _fact_active = store
        .add_fact(&NewFact {
            episode_id: ep_active.id,
            statement: "ACTIVE_FACT_EMBED_OK".to_string(),
            ..Default::default()
        })
        .unwrap();
    let fact_retracted = store
        .add_fact(&NewFact {
            episode_id: ep_active.id,
            statement: "RETRACTED_FACT_MUST_NOT_EGRESS".to_string(),
            ..Default::default()
        })
        .unwrap();
    // Mark fact_retracted directly as retracted to simulate retraction state without withdrawing ep_active.
    {
        let conn = rusqlite::Connection::open(cfg.state_root.join("memory_layers.sqlite")).unwrap();
        conn.execute(
            "UPDATE facts SET status = 'retracted' WHERE id = ?1",
            rusqlite::params![fact_retracted.id],
        )
        .unwrap();
    }

    let ep_wd = store
        .add_episode(&NewEpisode {
            layer: "agent_memory".to_string(),
            corpus: "default".to_string(),
            title: "wd-ep".to_string(),
            content: "WITHDRAWN_EP_MUST_NOT_EGRESS".to_string(),
            source: "src-wd".to_string(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_wd.id,
            statement: "WITHDRAWN_FACT_MUST_NOT_EGRESS".to_string(),
            ..Default::default()
        })
        .unwrap();
    store
        .withdraw_source_scoped(Some("src-wd"), None, None, Some("withdraw"), None, None)
        .unwrap();

    let embedder = Embedder::new(&cfg).unwrap();
    let embedded = store.embed_missing(&embedder, "test-embed").unwrap();
    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();

    assert_eq!(embedded, 2, "only active episode and active fact should be embedded");
    let joined = seen_inputs.lock().unwrap().join("\n---\n");
    assert!(joined.contains("ACTIVE_EMBED_OK"));
    assert!(joined.contains("ACTIVE_FACT_EMBED_OK"));
    assert!(!joined.contains("RETRACTED_FACT_MUST_NOT_EGRESS"));
    assert!(!joined.contains("WITHDRAWN_EP_MUST_NOT_EGRESS"));
    assert!(!joined.contains("WITHDRAWN_FACT_MUST_NOT_EGRESS"));
}
