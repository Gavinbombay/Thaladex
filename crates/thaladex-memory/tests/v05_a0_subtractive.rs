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

type CountingReranker = (
    String,
    Arc<Mutex<Vec<Value>>>,
    Arc<AtomicUsize>,
    thread::JoinHandle<()>,
);

fn spawn_counting_reranker(
    expected_requests: usize,
    scorer: fn(usize, &str) -> f64,
) -> CountingReranker {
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

fn spawn_counting_embed_server(
    max_requests: usize,
    vec_out: Vec<f32>,
) -> (String, Arc<AtomicUsize>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let cnt_bg = Arc::clone(&count);

    let handle = thread::spawn(move || {
        for _ in 0..max_requests {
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
            let model = req_json["model"]
                .as_str()
                .unwrap_or("test-embed")
                .to_string();
            let payload = json!({
                "model": model,
                "data": [{"index": 0, "embedding": vec_out}]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            stream.write_all(resp.as_bytes()).unwrap();
        }
    });

    (format!("http://{addr}/v1/embeddings"), count, handle)
}

#[test]
fn a02_disk_ann_filtered_query_recalls_beyond_ten_hits() {
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state");
    fs::create_dir_all(&state).unwrap();
    let store = MemoryStore::open(&state).unwrap();

    // Create > 2048 noise facts closer to qvec than 8 of the 20 target facts so
    // disk_top_k (capped at 2048) contains ~12 target hits. Previously
    // `matched_filtered >= capped_limit.min(10)` accepted 12 hits and missed the remaining 8.
    let ep_noise = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "noise_big".into(),
            title: "Noise".into(),
            content: "Background".into(),
            source: "test".into(),
        })
        .unwrap();
    let ep_target = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "target_small".into(),
            title: "Target".into(),
            content: "Target corpus".into(),
            source: "test".into(),
        })
        .unwrap();

    let qvec = vec![1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut vec_batch: Vec<(String, i64, Vec<f32>)> = Vec::new();

    for i in 0..2100 {
        let f = store
            .add_fact(&NewFact {
                episode_id: ep_noise.id,
                statement: format!("noise item {i}"),
                confidence: 0.9,
                ..Default::default()
            })
            .unwrap();
        // High cosine similarity (~0.995) to qvec
        let v = vec![0.995_f32, 0.05 + (i as f32) * 1e-5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        vec_batch.push(("fact".into(), f.id, v));
    }

    let mut target_ids = Vec::new();
    for i in 0..20 {
        let f = store
            .add_fact(&NewFact {
                episode_id: ep_target.id,
                statement: format!("target record {i}"),
                confidence: 0.9,
                ..Default::default()
            })
            .unwrap();
        target_ids.push(f.id);
        // First 12 target facts are slightly higher than noise; last 8 are lower than noise
        // so disk_top_k=2048 includes only the first 12 target facts.
        let v = if i < 12 {
            vec![0.999_f32, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        } else {
            vec![0.50_f32, 0.866, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        };
        vec_batch.push(("fact".into(), f.id, v));
    }

    let refs: Vec<(&str, i64, &str, &[f32])> = vec_batch
        .iter()
        .map(|(t, id, v)| (t.as_str(), *id, "test-embed", v.as_slice()))
        .collect();
    store.set_vectors_batch(&refs).unwrap();

    let report = store.compact_disk_ann("test-embed").unwrap();
    assert_eq!(report.vectors_compacted, 2120);

    // Pure vector search (no lexical tokens) with corpus="target_small" and limit=20
    let hits = store
        .search_records_hybrid("", Some(&qvec), None, Some("target_small"), None, 20)
        .unwrap();
    assert_eq!(
        hits.len(),
        20,
        "filtered DiskANN must recall all 20 matching target facts when limit=20, got {}",
        hits.len()
    );
}

#[test]
fn a02_embed_query_reuses_cached_vector_and_compile_embeds_once() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    fs::write(vault.join("doc.md"), "# Doc\nalpha semantic vault content").unwrap();

    let store = MemoryStore::open(&state).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "emb_test".into(),
            title: "Ep".into(),
            content: "Alpha memory".into(),
            source: "test".into(),
        })
        .unwrap();
    let fact = store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Alpha semantic fact content.".into(),
            confidence: 0.9,
            ..Default::default()
        })
        .unwrap();
    store
        .set_vector("episode", ep.id, "test-embed", &[0.5, 0.5, 0.5, 0.5])
        .unwrap();
    store
        .set_vector("fact", fact.id, "test-embed", &[0.5, 0.5, 0.5, 0.5])
        .unwrap();
    drop(store);

    // Expect: 1 embed during index::build (1 vault chunk) + 1 embed during compile_context
    // (reused across memory AND vault search) + 1 embed for direct Embedder unit check.
    let (emb_ep, count, handle) = spawn_counting_embed_server(4, vec![0.5, 0.5, 0.5, 0.5]);
    let cfg = Config {
        vault_root: vault,
        state_root: state,
        model: "test-embed".into(),
        endpoints: vec![emb_ep],
        ..Config::default()
    };
    index::build(&cfg).unwrap();
    let after_build = count.load(Ordering::SeqCst);
    assert!(after_build >= 1);

    // compile_context with include_vault=true must issue ONLY 1 /v1/embeddings call.
    let req = CompileRequest {
        query: "alpha semantic".into(),
        corpus: Some("emb_test".into()),
        include_vault: true,
        include_core_blocks: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        ..CompileRequest::default()
    };
    let _compiled = compiler::compile_context(&cfg, &req).unwrap();
    assert_eq!(
        count.load(Ordering::SeqCst),
        after_build + 1,
        "compile_context with include_vault=true must not double-embed the same query"
    );

    // Direct Embedder::embed_query repeated call with matching dimension must hit cache.
    let emb = thaladex_memory::embedding::Embedder::new(&cfg).unwrap();
    let v1 = emb.embed_query("repeat query", None).unwrap().unwrap();
    let v2 = emb
        .embed_query("repeat query", Some(v1.len()))
        .unwrap()
        .unwrap();
    assert_eq!(v1, v2);
    assert_eq!(count.load(Ordering::SeqCst), after_build + 2);
    handle.join().unwrap();
}

#[test]
fn a02_touch_facts_batches_updates_cleanly() {
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state");
    fs::create_dir_all(&state).unwrap();
    let store = MemoryStore::open(&state).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "semantic".into(),
            corpus: "touch_test".into(),
            title: "Ep".into(),
            content: "Body".into(),
            source: "test".into(),
        })
        .unwrap();
    let mut ids = Vec::new();
    for i in 0..15 {
        let f = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!("Fact {i}"),
                confidence: 0.9,
                ..Default::default()
            })
            .unwrap();
        ids.push(f.id);
    }

    store.touch_facts(&[]).unwrap();
    store.touch_facts(&ids[..12]).unwrap();

    let facts = store
        .list_facts(Some("semantic"), Some("touch_test"), None, None, 50)
        .unwrap();
    for f in facts {
        if ids[..12].contains(&f.id) {
            assert_eq!(f.access_count, 1, "fact {} should have access_count=1", f.id);
        } else {
            assert_eq!(f.access_count, 0, "fact {} should remain untouched", f.id);
        }
    }
}

#[test]
fn a02_index_load_shared_caches_invalidates_on_rebuild_and_skips_empty_vault() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();

    let cfg = Config {
        vault_root: vault.clone(),
        state_root: state.clone(),
        ..Config::default()
    };

    // Empty vault without index.sqlite3 should skip creating index.sqlite3 on compile_context.
    assert!(index::vault_is_empty_without_index(&cfg));
    let req = CompileRequest {
        query: "anything".into(),
        include_vault: true,
        include_core_blocks: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        ..CompileRequest::default()
    };
    let _ = compiler::compile_context(&cfg, &req).unwrap();
    assert!(
        !state.join("index.sqlite3").exists(),
        "empty vault without index should not create index.sqlite3 during compile_context"
    );

    // Populate vault, build index, verify Arc<Index> cache hit and rebuild invalidation.
    fs::write(vault.join("one.md"), "# One\nfirst page").unwrap();
    assert!(!index::vault_is_empty_without_index(&cfg));
    index::build(&cfg).unwrap();

    let a = index::load_shared(&cfg).unwrap();
    let b = index::load_shared(&cfg).unwrap();
    assert!(
        Arc::ptr_eq(&a, &b),
        "repeated load_shared on unchanged index.sqlite3 must return cached Arc<Index>"
    );

    fs::write(vault.join("two.md"), "# Two\nsecond page").unwrap();
    index::build(&cfg).unwrap();
    let c = index::load_shared(&cfg).unwrap();
    assert!(
        !Arc::ptr_eq(&b, &c),
        "rebuilt index.sqlite3 must invalidate Arc<Index> cache deterministically"
    );
    assert_eq!(c.pages.len(), 2);
}

#[test]
fn a04_zero_dep_frontmatter_handles_block_lists_quotes_comments_and_invalid_yaml() {
    // Block lists, comments, quoted strings, numeric salience/priority
    let doc = "\
---
status: active # inline comment
priority: 2.5
salience: 1.75
supersedes:
  - old_a.md
  - 'old_b.md'
superseded_by: [\"new_a.md\", new_b.md]
conflicts_with:
  - conflict_one
tags: [\"rust, core\", memory]
updated: \"2026-12-11T00:00:00Z\"
---
Body line here.
";
    let (meta, skip) = thaladex_memory::chunk::frontmatter(doc).unwrap();
    assert_eq!(skip, 13);
    assert_eq!(meta.status.as_deref(), Some("active"));
    assert_eq!(meta.priority, Some(json!(2.5)));
    assert_eq!(meta.salience, Some(1.75));
    assert_eq!(
        thaladex_memory::chunk::targets(&meta.supersedes),
        vec!["old_a.md", "old_b.md"]
    );
    assert_eq!(
        thaladex_memory::chunk::targets(&meta.superseded_by),
        vec!["new_a.md", "new_b.md"]
    );
    assert_eq!(
        thaladex_memory::chunk::targets(&meta.conflicts_with),
        vec!["conflict_one"]
    );
    assert_eq!(
        thaladex_memory::chunk::targets(&meta.tags),
        vec!["rust, core", "memory"]
    );
    assert_eq!(meta.updated.as_deref(), Some("2026-12-11T00:00:00Z"));

    // Invalid YAML inputs fall back cleanly to Frontmatter::default()
    for bad in [
        "---\ndescription: project: planning\n---\nbody",
        "---\npriority: [\n---\nbody",
        "---\nsalience: not_a_number\n---\nbody",
        "---\nstatus: 'unterminated\n---\nbody",
    ] {
        let (fallback, skip_lines) = thaladex_memory::chunk::frontmatter(bad).unwrap();
        assert_eq!(skip_lines, 3);
        assert!(fallback.status.is_none());
        assert!(fallback.salience.is_none());
        assert!(fallback.priority.is_none());
    }
}

#[test]
fn a04_incremental_mmr_matches_expected_selection_with_pinned_and_duplicates() {
    use thaladex_memory::compiler::{CandidateItem, PackFormat, PackOptions};

    let cands = vec![
        CandidateItem {
            id: "block:core:1".into(),
            kind: "core_block".into(),
            citation: "block:core:1@v1".into(),
            text: "Pinned core policy alpha beta gamma delta".into(),
            raw_score: 1.0,
            source_group: "core_block",
            pinned: true,
            superseded: false,
        },
        // Near-duplicate of pinned core block -> must be pruned as redundant via seeded max_sim
        CandidateItem {
            id: "fact:dup_pinned".into(),
            kind: "fact".into(),
            citation: "episode:1#fact:1".into(),
            text: "Pinned core policy alpha beta gamma delta".into(),
            raw_score: 1.0,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:best".into(),
            kind: "fact".into(),
            citation: "episode:2#fact:2".into(),
            text: "Distinct architecture detail about cadence reranker buckets".into(),
            raw_score: 0.95,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        // Near-duplicate of fact:best -> must be pruned after fact:best is picked
        CandidateItem {
            id: "fact:dup_best".into(),
            kind: "fact".into(),
            citation: "episode:2#fact:3".into(),
            text: "Distinct architecture detail about cadence reranker buckets!".into(),
            raw_score: 0.90,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:second".into(),
            kind: "fact".into(),
            citation: "episode:3#fact:4".into(),
            text: "SQLite WAL checkpoint stability and disk segment compaction".into(),
            raw_score: 0.80,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
    ];

    let resp = compiler::compile_candidates_with_options(
        "cadence reranker sqlite",
        cands,
        512,
        0.72,
        PackFormat::Compact,
        &PackOptions::default(),
    );
    let selected_ids: Vec<&str> = resp.selected.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(selected_ids, vec!["block:core:1", "fact:best", "fact:second"]);
    assert!(
        resp.dropped
            .iter()
            .any(|d| d.id == "fact:dup_pinned" && d.why_dropped == "redundant")
    );
    assert!(
        resp.dropped
            .iter()
            .any(|d| d.id == "fact:dup_best" && d.why_dropped == "redundant")
    );
}

#[test]
fn a04_vault_fts5_aligns_with_long_query_stopword_gate_and_identifiers() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    fs::write(
        vault.join("release.md"),
        "# Release\nTarget identifier llama-echo-3060 and rare_needle_v05 are deployed.",
    )
    .unwrap();

    let cfg = Config {
        vault_root: vault,
        state_root: state,
        ..Config::default()
    };
    let idx = index::build(&cfg).unwrap();

    // Long query (>32 unique terms) front-loaded with >64 stop words followed by the rare target token:
    // aligned sanitize_fts5_query filters stop words so the rare tail token still matches!
    let long_query = "the and for with that this from have were what when where which who why will \
                      would could should about into over after before under between through during \
                      above below against further then once here there some such only same than too \
                      very just can did does had has been being are was is it its he she they them \
                      their we our you your me my us his her one more out up rare_needle_v05";
    let hits = thaladex_memory::store::lexical(&idx, long_query).unwrap();
    assert!(
        !hits.is_empty(),
        "aligned vault FTS5 must match tail content token on long stopword-heavy query"
    );
}
