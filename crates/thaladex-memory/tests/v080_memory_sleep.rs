#![forbid(unsafe_code)]

use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use thaladex_memory::{
    config::Config,
    http, mcp,
    memory::{
        BatchEpisodeInput, BatchFactInput, BatchIngestRequest, MaintenancePassRequest, MemoryStore,
        NewEpisode, NewFact,
    },
};

fn fixture() -> (TempDir, Config, MemoryStore) {
    let dir = tempdir().unwrap();
    let cfg = Config {
        vault_root: dir.path().join("vault"),
        state_root: dir.path().join("state"),
        endpoints: Vec::new(),
        llm_endpoint: None,
        compile_cache_entries: Some(0),
        ..Default::default()
    };
    std::fs::create_dir_all(&cfg.vault_root).unwrap();
    std::fs::create_dir_all(&cfg.state_root).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    (dir, cfg, store)
}

fn add_episode(store: &MemoryStore, corpus: &str, title: &str) -> i64 {
    store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: corpus.into(),
            title: title.into(),
            content: format!("{title} content"),
            source: "test".into(),
        })
        .unwrap()
        .id
}

fn add_plain_fact(store: &MemoryStore, episode_id: i64, statement: &str) -> i64 {
    store
        .add_fact(&NewFact {
            episode_id,
            statement: statement.into(),
            ..Default::default()
        })
        .unwrap()
        .id
}

fn add_triple_fact(
    store: &MemoryStore,
    episode_id: i64,
    statement: &str,
    subject: &str,
    predicate: &str,
    object: &str,
    valid_from: &str,
) -> i64 {
    store
        .add_fact(&NewFact {
            episode_id,
            statement: statement.into(),
            subject: Some(subject.into()),
            predicate: Some(predicate.into()),
            object: Some(object.into()),
            valid_from: Some(valid_from.into()),
            auto_supersede: false,
            ..Default::default()
        })
        .unwrap()
        .id
}

fn pass(
    store: &MemoryStore,
    req: MaintenancePassRequest,
) -> thaladex_memory::memory::MaintenancePassReceipt {
    store.run_maintenance_pass(&req).unwrap()
}

fn fact_snapshot(store: &MemoryStore, corpus: &str) -> Vec<(i64, String, String, Option<String>)> {
    store
        .list_facts_with_options(Some("semantic"), Some(corpus), None, None, true, 100)
        .unwrap()
        .into_iter()
        .map(|f| (f.id, f.status, f.statement, f.valid_until))
        .collect()
}

#[test]
fn resumable_pagination_walks_all_facts_and_terminates() {
    let (_dir, _cfg, store) = fixture();
    let ep = add_episode(&store, "pages", "Paged notes");
    let mut ids = Vec::new();
    for i in 0..5 {
        ids.push(add_plain_fact(
            &store,
            ep,
            &format!("Paged maintenance fact number {i}."),
        ));
    }

    let mut cursor = 0i64;
    let mut seen = 0usize;
    let mut pages = 0usize;
    loop {
        let receipt = pass(
            &store,
            MaintenancePassRequest {
                layer: Some("semantic".into()),
                corpus: Some("pages".into()),
                cursor_fact_id: Some(cursor),
                max_items: Some(2),
                dry_run: Some(true),
                run_wal_optimize: Some(false),
            },
        );
        pages += 1;
        seen += receipt.scanned_facts;
        assert!(receipt.scanned_facts <= 2);
        assert!(receipt.next_cursor_fact_id >= cursor);
        if !receipt.has_more {
            assert!(!receipt.has_more);
            break;
        }
        assert!(receipt.next_cursor_fact_id > cursor);
        cursor = receipt.next_cursor_fact_id;
        assert!(pages < 10, "pagination failed to terminate");
    }
    assert_eq!(seen, 5);
    assert_eq!(pages, 3);
    assert_eq!(ids.len(), 5);

    let done = pass(
        &store,
        MaintenancePassRequest {
            layer: Some("semantic".into()),
            corpus: Some("pages".into()),
            cursor_fact_id: Some(ids[4]),
            max_items: Some(2),
            dry_run: Some(true),
            ..Default::default()
        },
    );
    assert_eq!(done.scanned_facts, 0);
    assert!(!done.has_more);
}

#[test]
fn contradiction_flagging_preserves_both_original_active_facts() {
    let (_dir, _cfg, store) = fixture();
    let ep = add_episode(&store, "conflict", "Conflicting notes");
    let a = add_triple_fact(
        &store,
        ep,
        "Beacon port is 5900.",
        "beacon",
        "port",
        "5900",
        "2026-01-01T00:00:00Z",
    );
    let b = add_triple_fact(
        &store,
        ep,
        "Beacon port is 5901.",
        "beacon",
        "port",
        "5901",
        "2026-02-01T00:00:00Z",
    );
    let before = fact_snapshot(&store, "conflict");
    let receipt = pass(
        &store,
        MaintenancePassRequest {
            layer: Some("semantic".into()),
            corpus: Some("conflict".into()),
            dry_run: Some(false),
            run_wal_optimize: Some(false),
            ..Default::default()
        },
    );
    assert_eq!(receipt.contradictions_found, 1);
    assert_eq!(receipt.contradiction_pairs.len(), 1);
    let pair = &receipt.contradiction_pairs[0];
    assert_eq!(pair.fact_id_a, a.min(b));
    assert_eq!(pair.fact_id_b, a.max(b));
    assert_eq!(pair.subject, "beacon");
    assert_eq!(pair.predicate, "port");
    assert!(!pair.valid_from_a.is_empty());
    assert!(!pair.ingested_at_a.is_empty());
    let after = fact_snapshot(&store, "conflict");
    assert_eq!(before, after);
    let facts = store
        .list_facts_with_options(Some("semantic"), Some("conflict"), None, None, true, 10)
        .unwrap();
    assert_eq!(facts.iter().find(|f| f.id == a).unwrap().status, "active");
    assert_eq!(facts.iter().find(|f| f.id == b).unwrap().status, "active");
}

#[test]
fn dry_run_makes_zero_mutations() {
    let (_dir, _cfg, store) = fixture();
    let ep = add_episode(&store, "dry", "Dry notes");
    let f1 = add_plain_fact(&store, ep, "Beacon listens on loopback port 5900.");
    let f2 = add_plain_fact(&store, ep, "Beacon admin API binds to 127.0.0.1:5900.");
    store
        .set_vector("fact", f1, "test", &[1.0, 0.01, 0.0])
        .unwrap();
    store
        .set_vector("fact", f2, "test", &[1.0, 0.02, 0.0])
        .unwrap();
    add_triple_fact(
        &store,
        ep,
        "Beacon host is alpha.",
        "beacon",
        "host",
        "alpha",
        "2026-01-01T00:00:00Z",
    );
    add_triple_fact(
        &store,
        ep,
        "Beacon host is beta.",
        "beacon",
        "host",
        "beta",
        "2026-02-01T00:00:00Z",
    );

    let gen_before = store.store_gen().unwrap();
    let before = fact_snapshot(&store, "dry");
    let receipt = pass(
        &store,
        MaintenancePassRequest {
            layer: Some("semantic".into()),
            corpus: Some("dry".into()),
            dry_run: Some(true),
            run_wal_optimize: Some(true),
            ..Default::default()
        },
    );
    assert!(receipt.dry_run);
    assert!(!receipt.wal_optimized);
    assert_eq!(receipt.consolidated_count, 0);
    assert_eq!(store.store_gen().unwrap(), gen_before);
    assert_eq!(receipt.store_gen, gen_before);
    assert_eq!(fact_snapshot(&store, "dry"), before);
}

#[test]
fn withdrawn_and_retracted_records_are_excluded() {
    let (_dir, cfg, store) = fixture();
    store
        .ingest_batch(
            &BatchIngestRequest {
                episodes: vec![
                    BatchEpisodeInput {
                        layer: "semantic".into(),
                        corpus: "withdrawn".into(),
                        title: "Live source".into(),
                        content: "Live episode".into(),
                        source: "test".into(),
                        producer_id: Some("prod".into()),
                        event_id: Some("live-1".into()),
                        facts: vec![BatchFactInput {
                            statement: "Live beacon port is 5900.".into(),
                            confidence: 0.9,
                            status: "active".into(),
                            valid_from: None,
                            valid_until: None,
                            supersedes_fact_id: None,
                            subject: Some("beacon".into()),
                            predicate: Some("port".into()),
                            object: Some("5900".into()),
                            aliases: Vec::new(),
                            auto_supersede: false,
                        }],
                        ..Default::default()
                    },
                    BatchEpisodeInput {
                        layer: "semantic".into(),
                        corpus: "withdrawn".into(),
                        title: "Withdrawn source".into(),
                        content: "Withdrawn episode".into(),
                        source: "test".into(),
                        producer_id: Some("prod".into()),
                        event_id: Some("gone-1".into()),
                        facts: vec![BatchFactInput {
                            statement: "Withdrawn beacon port is 5901.".into(),
                            confidence: 0.9,
                            status: "active".into(),
                            valid_from: None,
                            valid_until: None,
                            supersedes_fact_id: None,
                            subject: Some("beacon".into()),
                            predicate: Some("port".into()),
                            object: Some("5901".into()),
                            aliases: Vec::new(),
                            auto_supersede: false,
                        }],
                        ..Default::default()
                    },
                ],
                facts: vec![],
            },
            None,
            &cfg.model,
        )
        .unwrap();

    let live_ep = add_episode(&store, "withdrawn", "Retracted host");
    store
        .add_fact(&NewFact {
            episode_id: live_ep,
            statement: "Retracted beacon host is gamma.".into(),
            status: "retracted".into(),
            subject: Some("beacon".into()),
            predicate: Some("host".into()),
            object: Some("gamma".into()),
            ..Default::default()
        })
        .unwrap();
    add_triple_fact(
        &store,
        live_ep,
        "Live beacon host is delta.",
        "beacon",
        "host",
        "delta",
        "2026-03-01T00:00:00Z",
    );

    store
        .withdraw_source(None, Some("prod"), Some("gone-1"), Some("test withdraw"))
        .unwrap();

    let receipt = pass(
        &store,
        MaintenancePassRequest {
            layer: Some("semantic".into()),
            corpus: Some("withdrawn".into()),
            dry_run: Some(true),
            ..Default::default()
        },
    );
    assert_eq!(receipt.scanned_facts, 2);
    assert_eq!(receipt.missing_embeddings, 2);
    assert_eq!(receipt.contradictions_found, 0);
    assert!(receipt.contradiction_pairs.is_empty());
}

#[test]
fn second_pass_is_idempotent_with_zero_duplicate_work() {
    let (_dir, _cfg, store) = fixture();
    let ep = add_episode(&store, "idem", "Idempotent notes");
    let f1 = add_plain_fact(&store, ep, "Beacon listens on loopback port 5900.");
    let f2 = add_plain_fact(&store, ep, "Beacon admin API binds to 127.0.0.1:5900.");
    store
        .set_vector("fact", f1, "test", &[1.0, 0.01, 0.0])
        .unwrap();
    store
        .set_vector("fact", f2, "test", &[1.0, 0.02, 0.0])
        .unwrap();
    add_triple_fact(
        &store,
        ep,
        "Beacon owner is ops.",
        "beacon",
        "owner",
        "ops",
        "2026-01-01T00:00:00Z",
    );
    add_triple_fact(
        &store,
        ep,
        "Beacon owner is sre.",
        "beacon",
        "owner",
        "sre",
        "2026-02-01T00:00:00Z",
    );

    let req = MaintenancePassRequest {
        layer: Some("semantic".into()),
        corpus: Some("idem".into()),
        dry_run: Some(false),
        run_wal_optimize: Some(true),
        ..Default::default()
    };
    let first = pass(&store, req.clone());
    assert!(first.consolidated_count >= 1);
    assert_eq!(first.contradictions_found, 1);
    let second = pass(&store, req);
    assert_eq!(
        second.scanned_facts,
        first.scanned_facts - first.consolidated_count
    );
    assert_eq!(second.consolidated_count, 0);
    assert_eq!(second.contradictions_found, first.contradictions_found);
    assert_eq!(second.contradiction_pairs, first.contradiction_pairs);
    assert_eq!(second.missing_embeddings, first.missing_embeddings);
    assert!(!second.has_more);
}

#[tokio::test]
async fn http_and_mcp_round_trip() {
    let (_dir, cfg, store) = fixture();
    let ep = add_episode(&store, "round", "Round trip notes");
    add_plain_fact(&store, ep, "Round trip fact one.");
    add_plain_fact(&store, ep, "Round trip fact two.");
    add_plain_fact(&store, ep, "Round trip fact three.");

    let app = http::router(cfg.clone()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "http://{}/v1/memory/maintenance",
        listener.local_addr().unwrap()
    );
    let sleep_url = format!("http://{}/v1/memory/sleep", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let args = json!({
        "layer": "semantic",
        "corpus": "round",
        "max_items": 2,
        "dry_run": true
    });
    let response = client.post(&url).json(&args).send().await.unwrap();
    assert_eq!(response.status(), 200);
    let value: Value = response.json().await.unwrap();
    assert_eq!(value["scanned_facts"], 2);
    assert_eq!(value["has_more"], true);
    assert_eq!(value["dry_run"], true);
    assert_eq!(value["consolidated_count"], 0);
    assert!(value["next_cursor_fact_id"].as_i64().unwrap() > 0);

    let sleep_response = client
        .post(&sleep_url)
        .json(&json!({
            "layer": "semantic",
            "corpus": "round",
            "cursor_fact_id": value["next_cursor_fact_id"],
            "max_items": 2,
            "dry_run": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sleep_response.status(), 200);
    let sleep_value: Value = sleep_response.json().await.unwrap();
    assert_eq!(sleep_value["scanned_facts"], 1);
    assert_eq!(sleep_value["has_more"], false);

    assert_eq!(
        client
            .post(&url)
            .json(&json!({"unknown_field": true}))
            .send()
            .await
            .unwrap()
            .status(),
        400
    );
    server.abort();

    let list = mcp::dispatch(&cfg, &json!({"id":1,"method":"tools/list"})).unwrap();
    let tool = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "memory_sleep")
        .unwrap();
    assert!(tool["inputSchema"]["properties"]["dry_run"].is_object());
    let call = mcp::dispatch(
        &cfg,
        &json!({
            "id":2, "jsonrpc":"2.0", "method":"tools/call",
            "params":{"name":"memory_sleep","arguments":{
                "layer":"semantic",
                "corpus":"round",
                "maintenance": true,
                "dry_run": true,
                "max_items": 2
            }}
        }),
    )
    .unwrap();
    let text = call["result"]["content"][0]["text"].as_str().unwrap();
    let mcp_value: Value = serde_json::from_str(text).unwrap();
    assert_eq!(mcp_value["scanned_facts"], 2);
    assert_eq!(mcp_value["dry_run"], true);
    assert_eq!(mcp_value["has_more"], true);
}
