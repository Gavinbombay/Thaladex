//! Regression tests for Thaladex v0.5 A0 / V05-S01 subtractive engineering and core bug fixes.

use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};
use tempfile::TempDir;
use thaladex_memory::{
    compiler::{self, CompileRequest},
    config::Config,
    index, mcp,
    memory::{MemoryStore, NewEpisode, NewFact},
};

fn spawn_counting_reranker(
    expected_requests: usize,
    scorer: fn(usize, &str) -> f64,
) -> (String, Arc<Mutex<Vec<Value>>>, Arc<AtomicUsize>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let count = Arc::new(AtomicUsize::new(0));
    let cap_bg = Arc::clone(&captured);
    let cnt_bg = Arc::clone(&count);

    let handle = thread::spawn(move || {
        for _ in 0..expected_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut content_len = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0
                    || line == "\r\n"
                    || line == "\n"
                {
                    break;
                }
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
            let mut body_bytes = vec![0u8; content_len];
            reader.read_exact(&mut body_bytes).unwrap();
            let req_json: Value = serde_json::from_slice(&body_bytes).unwrap();
            cnt_bg.fetch_add(1, Ordering::SeqCst);
            cap_bg.lock().unwrap().push(req_json.clone());

            let docs = req_json["documents"].as_array().cloned().unwrap_or_default();
            let top_n = req_json["top_n"]
                .as_u64()
                .map(|v| v as usize)
                .unwrap_or(docs.len());
            let mut scored: Vec<(usize, f64)> = docs
                .iter()
                .enumerate()
                .map(|(i, d)| (i, scorer(i, d.as_str().unwrap_or(""))))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            scored.truncate(top_n);

            let results: Vec<Value> = scored
                .into_iter()
                .map(|(index, relevance_score)| {
                    json!({"index": index, "relevance_score": relevance_score})
                })
                .collect();
            let payload = json!({"results": results}).to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            stream.write_all(resp.as_bytes()).unwrap();
        }
    });

    (format!("http://{addr}/v1/rerank"), captured, count, handle)
}

#[test]
fn a01_negative_vault_rerank_logits_preserve_positive_blended_scores_and_order() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    fs::write(
        vault.join("a_low.md"),
        "---\nsalience: 4.0\n---\n# Alpha\nneglogit_probe alpha background note",
    )
    .unwrap();
    fs::write(
        vault.join("b_mid.md"),
        "---\nsalience: 2.0\n---\n# Beta\nneglogit_probe beta secondary note",
    )
    .unwrap();
    fs::write(
        vault.join("c_winner.md"),
        "---\nsalience: 0.5\n---\n# Gamma\nneglogit_probe GOLD_TARGET exact answer",
    )
    .unwrap();

    // All cross-encoder logits are strictly negative (typical BGE/Cadence raw logits).
    let (rerank_ep, _cap, _cnt, handle) = spawn_counting_reranker(1, |_i, doc| {
        if doc.contains("GOLD_TARGET") {
            -1.2
        } else if doc.contains("secondary") {
            -3.1
        } else {
            -5.8
        }
    });

    let cfg = Config {
        vault_root: vault,
        state_root: state,
        rerank_endpoint: Some(rerank_ep),
        rerank_model: Some("cadence-test".into()),
        ..Config::default()
    };
    index::build(&cfg).unwrap();

    let req = CompileRequest {
        query: "neglogit_probe".into(),
        token_budget: 2048,
        include_core_blocks: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        include_vault: true,
        ..CompileRequest::default()
    };
    let compiled = compiler::compile_context(&cfg, &req).unwrap();
    handle.join().unwrap();

    assert!(
        compiled.selected.len() >= 2,
        "expected vault candidates selected, got {}",
        compiled.selected.len()
    );
    let top = &compiled.selected[0];
    assert!(
        top.text.contains("GOLD_TARGET"),
        "winner with least-negative logit should rank #1, got: {}",
        top.text
    );
    assert!(
        top.score > 0.9,
        "negative vault logits must normalize cleanly to positive scores, got {}",
        top.score
    );
}

#[test]
fn a01_rerank_candidates_clamped_uniformly_and_empty_vault_short_circuits() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    let store = MemoryStore::open(&state).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "cap_test".into(),
            title: "Shared wrapper cap_token".into(),
            content: "Wrapper content cap_token.".into(),
            source: "test".into(),
        })
        .unwrap();
    for i in 0..5 {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!("Fact {i} mentions cap_token with distinct detail_{i}."),
                confidence: 0.9,
                ..Default::default()
            })
            .unwrap();
    }
    drop(store);

    // Expect exactly 2 HTTP rerank calls total across 1 compile_context + 1 mcp search:
    // empty vault MUST NOT trigger a second rerank HTTP call.
    let (rerank_ep, captured, count, handle) = spawn_counting_reranker(2, |i, _doc| {
        0.9 - (i as f64) * 0.1
    });

    let cfg = Config {
        vault_root: vault.clone(),
        state_root: state.clone(),
        rerank_endpoint: Some(rerank_ep),
        rerank_model: Some("cadence-test".into()),
        rerank_candidates: Some(2),
        ..Config::default()
    };
    index::build(&cfg).unwrap();

    // 1. compile_context with include_vault=true on empty vault -> 1 rerank call, <= 2 docs
    let req = CompileRequest {
        query: "cap_token".into(),
        corpus: Some("cap_test".into()),
        include_vault: true,
        include_core_blocks: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        ..CompileRequest::default()
    };
    let _compiled = compiler::compile_context(&cfg, &req).unwrap();

    // 2. mcp search on same empty vault + memory corpus -> 1 rerank call, <= 2 docs, no episode stub
    let search_resp = mcp::call(
        &cfg,
        "search",
        &json!({"query": "cap_token", "corpus": "cap_test", "limit": 5}),
    )
    .unwrap();
    handle.join().unwrap();

    assert_eq!(count.load(Ordering::SeqCst), 2);
    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    for (idx, r) in reqs.iter().enumerate() {
        let docs = r["documents"].as_array().unwrap();
        assert!(
            docs.len() <= 2,
            "request {idx} exceeded rerank_candidates=2: got {}",
            docs.len()
        );
        assert!(
            docs.iter()
                .all(|d| !d.as_str().unwrap_or("").contains("Shared wrapper")),
            "episode stub must be pruned when child facts exist"
        );
    }
    let mem_recs = search_resp["memory_records"].as_array().unwrap();
    assert!(
        mem_recs
            .iter()
            .all(|h| h["record_type"].as_str() != Some("episode")),
        "mcp search must prune episode stubs when child facts are present"
    );

    // 3. Vault search also honors config.rerank_candidates=2 when > 2 vault chunks match.
    for i in 0..4 {
        fs::write(
            vault.join(format!("v{i}.md")),
            format!("# V{i}\nvault_cap_term page_{i} body"),
        )
        .unwrap();
    }
    let (v_ep, v_cap, _v_cnt, v_handle) =
        spawn_counting_reranker(1, |i, _doc| 1.0 - (i as f64) * 0.1);
    let v_cfg = Config {
        vault_root: vault,
        state_root: state,
        rerank_endpoint: Some(v_ep),
        rerank_candidates: Some(2),
        ..Config::default()
    };
    let idx = index::build(&v_cfg).unwrap();
    let embedder = thaladex_memory::embedding::Embedder::new(&v_cfg).unwrap();
    let _res = thaladex_memory::search::search_with_config(
        &idx,
        &v_cfg,
        &embedder,
        "vault_cap_term",
        4,
        &thaladex_memory::search::SearchOptions::default(),
    )
    .unwrap();
    v_handle.join().unwrap();

    let v_reqs = v_cap.lock().unwrap();
    assert_eq!(v_reqs.len(), 1);
    assert_eq!(v_reqs[0]["documents"].as_array().unwrap().len(), 2);
}
