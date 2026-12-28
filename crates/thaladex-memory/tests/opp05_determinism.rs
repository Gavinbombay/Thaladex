use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};
use tempfile::tempdir;
use thaladex_memory::{
    config::Config,
    embedding::Embedder,
    memory::{BatchIngestRequest, MemoryStore},
    ppr::personalized_pagerank,
};

fn deterministic_vec_for_text(text: &str) -> [f32; 4] {
    let mut h: u32 = 2_166_136_261;
    for b in text.bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(16_777_619);
    }
    let a = ((h & 0xff) as f32 + 1.0) / 256.0;
    let b = (((h >> 8) & 0xff) as f32 + 1.0) / 256.0;
    let c = (((h >> 16) & 0xff) as f32 + 1.0) / 256.0;
    let d = (((h >> 24) & 0xff) as f32 + 1.0) / 256.0;
    [a, b, c, d]
}

#[test]
fn ppr_seed_sum_and_graph_accumulation_have_zero_ulp_drift_across_runs_and_permutations() {
    let mut base_edges: Vec<(String, String)> = Vec::new();
    for i in 0..80 {
        base_edges.push((format!("node_{i:03}.md"), format!("node_{:03}.md", (i + 1) % 80)));
        if i % 3 == 0 {
            base_edges.push((format!("node_{i:03}.md"), format!("node_{:03}.md", (i + 7) % 80)));
        }
        if i % 5 == 0 {
            base_edges.push((format!("hub_{}.md", i % 4), format!("node_{i:03}.md")));
        }
    }
    let mut seed_pairs: Vec<(String, f64)> = (0..24)
        .map(|r| {
            let key = if r % 6 == 0 {
                format!("dangling_seed_{r:02}.md")
            } else {
                format!("node_{:03}.md", r * 3)
            };
            let weight = 1.0 / (60.0 + r as f64) + 0.000_137 * ((r * 7 + 3) % 11) as f64;
            (key, weight)
        })
        .collect();

    let baseline_map: HashMap<String, f64> = seed_pairs.iter().cloned().collect();
    let baseline_scores = personalized_pagerank(&base_edges, &baseline_map, 0.85, 20);
    assert!(baseline_scores.len() >= 80);

    let mut lcg = 0x0610_0005_DEAD_BEEF_u64;
    for trial in 0..64 {
        for idx in (1..seed_pairs.len()).rev() {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = (lcg >> 33) as usize % (idx + 1);
            seed_pairs.swap(idx, j);
        }
        let mut edges_perm = base_edges.clone();
        for idx in (1..edges_perm.len()).rev() {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = (lcg >> 33) as usize % (idx + 1);
            edges_perm.swap(idx, j);
            if (lcg & 1) == 1 {
                let (u, v) = edges_perm[idx].clone();
                edges_perm[idx] = (v, u);
            }
        }

        let mut trial_seeds = HashMap::with_capacity(32 + (trial % 7) * 19);
        for (k, v) in &seed_pairs {
            trial_seeds.insert(k.clone(), *v);
        }

        let scores = personalized_pagerank(&edges_perm, &trial_seeds, 0.85, 20);
        assert_eq!(scores.len(), baseline_scores.len(), "node count mismatch on trial {trial}");
        for (node, &base_val) in &baseline_scores {
            let got_val = *scores
                .get(node)
                .unwrap_or_else(|| panic!("missing node {node} on trial {trial}"));
            assert_eq!(
                base_val.to_bits(),
                got_val.to_bits(),
                "ULP drift detected on trial {trial} for {node}: base={base_val:.17e} ({:#x}) vs got={got_val:.17e} ({:#x})",
                base_val.to_bits(),
                got_val.to_bits()
            );
        }
    }
}

#[test]
fn batch_ingest_recovers_transient_none_embeddings_and_tracks_persistent_failures_until_backfill() {
    let dir = tempdir().unwrap();
    let state_root = dir.path().join("state");
    let vault_root = dir.path().join("vault");
    std::fs::create_dir_all(&state_root).unwrap();
    std::fs::create_dir_all(&vault_root).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let reject_poison = Arc::new(AtomicBool::new(true));
    let request_counter = Arc::new(AtomicUsize::new(0));
    let stop_server = Arc::new(AtomicBool::new(false));

    let reject_poison_srv = Arc::clone(&reject_poison);
    let req_cnt_srv = Arc::clone(&request_counter);
    let stop_srv = Arc::clone(&stop_server);

    let server_handle = std::thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if stop_srv.load(Ordering::Relaxed) {
                break;
            }
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut content_len = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_len = rest.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0u8; content_len];
            if content_len > 0 && reader.read_exact(&mut body).is_err() {
                continue;
            }
            let Ok(req_json) = serde_json::from_slice::<Value>(&body) else {
                continue;
            };
            let inputs: Vec<String> = match req_json.get("input") {
                Some(Value::String(s)) => vec![s.clone()],
                Some(Value::Array(arr)) => arr
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect(),
                _ => Vec::new(),
            };

            let call_no = req_cnt_srv.fetch_add(1, Ordering::SeqCst);
            let has_poison = reject_poison_srv.load(Ordering::Relaxed)
                && inputs.iter().any(|s| s.contains("TRANSIENT_POISON_MARKER"));
            // Call 0 (initial array batch) and Call 2 (second single-item fallback) return 503,
            // producing a genuine partial `None` vector from `embed_batch` that `embed_batch_with_retry` recovers!
            let inject_transient = !has_poison && (call_no == 0 || call_no == 2);

            if has_poison || inject_transient {
                let err_body = r#"{"error":"transient sidecar overload"}"#;
                let resp = format!(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    err_body.len(),
                    err_body
                );
                let _ = stream.write_all(resp.as_bytes());
                continue;
            }

            let data: Vec<Value> = inputs
                .iter()
                .enumerate()
                .map(|(idx, text)| {
                    json!({
                        "index": idx,
                        "embedding": deterministic_vec_for_text(text)
                    })
                })
                .collect();
            let payload = json!({
                "model": "test-embed-v1",
                "data": data
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let cfg = Config {
        vault_root,
        state_root: state_root.clone(),
        model: "test-embed-v1".to_string(),
        endpoints: vec![format!("http://{addr}/v1/embeddings")],
        timeout_ms: 2_000,
        ..Default::default()
    };
    let embedder = Embedder::new(&cfg).unwrap();
    let store = MemoryStore::open(&state_root).unwrap();

    // Part A: Transient 503 drops during online batch ingest are recovered automatically via bounded retry!
    let req_a: BatchIngestRequest = serde_json::from_value(json!({
        "episodes": [
            {
                "layer": "project",
                "corpus": "opp05",
                "title": "Session Alpha",
                "content": "Caroline moved from Sweden in 2019.",
                "source": "unit-test",
                "source_ref": "src-alpha",
                "facts": [
                    {"statement": "Caroline moved to Seattle from Sweden."}
                ]
            },
            {
                "layer": "project",
                "corpus": "opp05",
                "title": "Session Beta",
                "content": "Melanie hiked Pine Ridge Trail.",
                "source": "unit-test",
                "source_ref": "src-beta",
                "facts": [
                    {"statement": "Melanie hiked Pine Ridge Trail in October."}
                ]
            }
        ]
    }))
    .unwrap();

    let res_a = store
        .ingest_batch(&req_a, Some(&embedder), "test-embed-v1")
        .unwrap();

    assert_eq!(res_a["vectors_pending"].as_u64(), Some(0));
    assert!(
        res_a["vectors_retried"].as_u64().unwrap_or(0) >= 1,
        "expected bounded retry to recover transient 503 drop: {res_a}"
    );
    assert!(
        res_a["vectors_embedded"].as_u64().unwrap_or(0) >= 4,
        "all 2 episodes + 2 facts (+ entities) must be embedded without silent drops: {res_a}"
    );
    assert_eq!(store.pending_embeddings_count(Some("test-embed-v1")).unwrap(), 0);

    // Part B: Persistent per-item failure is tracked explicitly in pending_embeddings without dropping healthy siblings,
    //         and backfills cleanly once the sidecar recovers (while withdrawn episodes are pruned and never leaked).
    let req_b: BatchIngestRequest = serde_json::from_value(json!({
        "episodes": [
            {
                "layer": "project",
                "corpus": "opp05",
                "title": "Session Gamma",
                "content": "Healthy episode body.",
                "source": "unit-test",
                "source_ref": "src-gamma",
                "facts": [
                    {"statement": "Fact with TRANSIENT_POISON_MARKER awaiting backfill."}
                ]
            },
            {
                "layer": "project",
                "corpus": "opp05",
                "title": "Session Withdrawn",
                "content": "TRANSIENT_POISON_MARKER_TO_WITHDRAW",
                "source": "unit-test",
                "source_ref": "src-withdraw"
            }
        ]
    }))
    .unwrap();

    let res_b = store
        .ingest_batch(&req_b, Some(&embedder), "test-embed-v1")
        .unwrap();

    assert_eq!(
        res_b["vectors_pending"].as_u64(),
        Some(2),
        "expected 1 poison episode + 1 poison fact tracked in pending_embeddings: {res_b}"
    );
    assert_eq!(store.pending_embeddings_count(Some("test-embed-v1")).unwrap(), 2);

    // Withdraw src-withdraw: pending_embeddings must prune the withdrawn episode so it is never sent on backfill!
    store
        .withdraw_source_scoped(
            Some("src-withdraw"),
            None,
            None,
            Some("test withdrawal"),
            Some("project"),
            Some("opp05"),
        )
        .unwrap();
    assert_eq!(
        store.pending_embeddings_count(Some("test-embed-v1")).unwrap(),
        1,
        "withdrawn record must be pruned from pending_embeddings"
    );
    let pending_rows = store.list_pending_embeddings(Some("test-embed-v1"), 10).unwrap();
    assert_eq!(pending_rows.len(), 1);
    assert_eq!(pending_rows[0].0, "fact");

    // Clear the sidecar fault and run embed_missing backfill -> recovers the tracked fact and empties pending_embeddings.
    reject_poison.store(false, Ordering::Relaxed);
    let backfilled = store.embed_missing(&embedder, "test-embed-v1").unwrap();
    assert!(backfilled >= 1, "expected backfill to embed tracked pending fact");
    assert_eq!(store.pending_embeddings_count(Some("test-embed-v1")).unwrap(), 0);

    stop_server.store(true, Ordering::Relaxed);
    let _ = std::net::TcpStream::connect(addr);
    let _ = server_handle.join();
}

#[test]
fn intentional_offline_lexical_degradation_remains_clean_and_fast() {
    let dir = tempdir().unwrap();
    let state_root = dir.path().join("state");
    let vault_root = dir.path().join("vault");
    std::fs::create_dir_all(&state_root).unwrap();
    std::fs::create_dir_all(&vault_root).unwrap();

    // 1. Pure-lexical offline configuration (endpoints = [])
    let pure_lexical_cfg = Config {
        vault_root: vault_root.clone(),
        state_root: state_root.clone(),
        endpoints: Vec::new(),
        ..Default::default()
    };
    let offline_embedder = Embedder::new(&pure_lexical_cfg).unwrap();
    let store = MemoryStore::open(&state_root).unwrap();
    let req_lex: BatchIngestRequest = serde_json::from_value(json!({
        "episodes": [
            {
                "layer": "notes",
                "corpus": "offline",
                "title": "Lexical Note",
                "content": "Offline FTS5 keyword indexing remains operational.",
                "source": "unit-test",
                "facts": [
                    {"statement": "Quartz scheduler maintenance window starts at 02:00 UTC."}
                ]
            }
        ]
    }))
    .unwrap();

    let res_lex = store
        .ingest_batch(&req_lex, Some(&offline_embedder), "bge-small-en-v1.5")
        .unwrap();
    assert_eq!(res_lex["vectors_embedded"].as_u64(), Some(0));
    assert_eq!(res_lex["vectors_pending"].as_u64(), Some(0));
    assert_eq!(store.pending_embeddings_count(None).unwrap(), 0);

    // 2. Configured endpoint temporarily unreachable: fast fail-closed lexical fallback + explicit pending tracking.
    let closed_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let closed_addr = closed_listener.local_addr().unwrap();
    drop(closed_listener);

    let unreachable_cfg = Config {
        vault_root,
        state_root: state_root.clone(),
        model: "bge-small-en-v1.5".to_string(),
        endpoints: vec![format!("http://{closed_addr}/v1/embeddings")],
        timeout_ms: 250,
        ..Default::default()
    };
    let unreachable_embedder = Embedder::new(&unreachable_cfg).unwrap();
    let eps: Vec<Value> = (0..6)
        .map(|i| {
            json!({
                "layer": "notes",
                "corpus": "offline",
                "title": format!("Unreachable Batch {i}"),
                "content": format!("Lexical fallback item {i} for sapphire_beacon_marker."),
                "source": "unit-test"
            })
        })
        .collect();
    let req_unreach: BatchIngestRequest =
        serde_json::from_value(json!({ "episodes": eps })).unwrap();

    let t0 = std::time::Instant::now();
    let res_unreach = store
        .ingest_batch(&req_unreach, Some(&unreachable_embedder), "bge-small-en-v1.5")
        .unwrap();
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_secs_f64() < 3.0,
        "offline endpoint fallback must not spin retrying every item: {elapsed:?}"
    );
    assert_eq!(res_unreach["vectors_embedded"].as_u64(), Some(0));
    assert_eq!(res_unreach["vectors_pending"].as_u64(), Some(6));
    assert_eq!(store.pending_embeddings_count(Some("bge-small-en-v1.5")).unwrap(), 6);

    // Verify lexical search still retrieves both batches cleanly when vector is None.
    let hits = store
        .search_records("Quartz scheduler sapphire_beacon_marker", Some("notes"), Some("offline"), None, 10)
        .unwrap();
    assert!(
        hits.len() >= 2,
        "lexical FTS5 search must continue working when embedder is offline: {hits:?}"
    );
}
