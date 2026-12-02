//! v0.3.3 retrieval quality and token efficiency tests:
//! 1) Stopword-filtered FTS5 + RRF_K = 25 + redundant episode stub skipping.
//! 2) Sigmoid-calibrated rerank blend + relative relevance floor (`min_score_ratio`, `min_items`).
//! 3) Smooth multiplicative episode decay (`0.88^count`) + gentle length penalty.

use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use tempfile::TempDir;
use thaladex_memory::{
    compiler::{
        CandidateItem, CompileRequest, DEFAULT_EPISODE_DECAY, 
          PackFormat, PackOptions, 
          compile_candidates_with_options,
        compile_context,
    },
    config::Config,
    mcp,
    memory::{MemoryStore, NewEpisode, NewFact},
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

fn word(n: usize) -> String {
    let mut x = n + 17_576;
    let mut out = String::new();
    for _ in 0..5 {
        out.push((b'a' + (x % 26) as u8) as char);
        x /= 26;
    }
    out
}

fn unique_words(seed: usize, count: usize) -> String {
    (0..count)
        .map(|k| word(seed * 37 + k))
        .collect::<Vec<_>>()
        .join(" ")
}

fn candidate(id: &str, seed: usize, word_count: usize, raw_score: f64) -> CandidateItem {
    CandidateItem {
        id: id.into(),
        kind: "fact".into(),
        citation: id.into(),
        text: unique_words(seed, word_count),
        raw_score,
        source_group: "memory",
        pinned: false,
        superseded: false,
    }
}

fn spawn_recording_reranker(
    max_requests: usize,
) -> (String, Arc<Mutex<Vec<Value>>>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap = Arc::clone(&captured);
    let handle = thread::spawn(move || {
        for _ in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let body: Value = loop {
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break json!({});
                }
                raw.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&raw);
                if let Some(pos) = text.find("\r\n\r\n") {
                    let hdr = &text[..pos];
                    let len = hdr
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    let rest = &text[pos + 4..];
                    if rest.len() >= len {
                        break serde_json::from_str(&rest[..len]).unwrap_or(json!({}));
                    }
                }
            };
            let docs = body["documents"].as_array().cloned().unwrap_or_default();
            let results: Vec<Value> = docs
                .iter()
                .enumerate()
                .map(|(idx, d)| {
                    let t = d.as_str().unwrap_or("");
                    let score = if t.contains("GOLD_PREF") {
                        -0.25
                    } else {
                        -6.50
                    };
                    json!({"index": idx, "relevance_score": score})
                })
                .collect();
            cap.lock().unwrap().push(body);
            let resp_body = json!({ "results": results }).to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    (format!("http://{addr}/v1/rerank"), captured, handle)
}

#[test]
fn episode_stubs_are_skipped_when_child_facts_exist_and_kept_when_standalone() {
    let dir = TempDir::new().unwrap();
    let mut cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Episode 1 has a matching metadata stub AND an active child fact.
    let ep_with_fact = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "stubs".into(),
            title: "Session zephyr_alpha".into(),
            content: "Session zephyr_alpha recorded metadata wrapper stub.".into(),
            source: "test".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep_with_fact.id,
            statement: "GOLD_PREF user likes zephyr_alpha espresso roast every morning.".into(),
            ..Default::default()
        })
        .unwrap();

    // Episode 2 is a standalone episode with NO child facts.
    let ep_standalone = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "stubs".into(),
            title: "Standalone zephyr_alpha".into(),
            content: "Standalone zephyr_alpha note without child facts.".into(),
            source: "test".into(),
        })
        .unwrap();
    drop(store);

    let (ep_url, captured, handle) = spawn_recording_reranker(1);
    cfg.rerank_endpoint = Some(ep_url);
    cfg.timeout_ms = 5_000;
    cfg.validate().unwrap();

    let resp = compile_context(
        &cfg,
        &CompileRequest {
            query: "What did I mention about zephyr_alpha?".into(),
            corpus: Some("stubs".into()),
            include_core_blocks: false,
            include_vault: false,
            include_foresight: false,
            include_scenes: false,
            include_trajectories: false,
            expand_neighbors: false,
            pack_format: PackFormat::Compact,
            min_score_ratio: Some(0.0),
            ..CompileRequest::default()
        },
    )
    .unwrap();
    handle.join().unwrap();

    let stub_id = format!("episode:{}", ep_with_fact.id);
    let standalone_id = format!("episode:{}", ep_standalone.id);

    assert!(
        resp.selected.iter().all(|s| s.id != stub_id),
        "redundant episode stub must not be selected when child fact exists"
    );
    assert!(
        resp.selected.iter().any(|s| s.kind == "fact" && s.text.contains("GOLD_PREF")),
        "child fact must be selected"
    );
    assert!(
        resp.selected.iter().any(|s| s.id == standalone_id),
        "standalone episode without child facts must still be kept"
    );

    // Episode stub was also filtered before Stage-2 reranking.
    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    let sent_docs: Vec<&str> = reqs[0]["documents"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        sent_docs.iter().all(|d| !d.contains("metadata wrapper stub")),
        "redundant episode stub must not consume rerank slots: {sent_docs:?}"
    );
}

#[test]
fn relevance_floor_drops_low_score_tail_while_honoring_min_items() {
    // 3 strong candidates (1.0, 0.80, 0.60) and 7 low-relevance candidates (0.10..0.22).
    let mut cands = vec![
        candidate("fact:hi0", 10, 12, 1.00),
        candidate("fact:hi1", 11, 12, 0.80),
        candidate("fact:hi2", 12, 12, 0.60),
    ];
    for i in 0..7 {
        cands.push(candidate(
            &format!("fact:lo{i}"),
            20 + i,
            12,
            0.22 - 0.015 * i as f64,
        ));
    }

    // With min_score_ratio = 0.28 and min_items = 5, exactly 5 items are kept
    // (3 above floor + 2 safety items), and the other 5 are dropped as below_relevance_floor.
    let floored = compile_candidates_with_options(
        "relevance test",
        cands.clone(),
        4096,
        0.88,
        PackFormat::Compact,
        &PackOptions {
            min_score_ratio: Some(0.28),
            min_items: Some(5),
            ..PackOptions::default()
        },
    );
    assert_eq!(floored.selected.len(), 5);
    let floor_drops: Vec<&str> = floored
        .dropped
        .iter()
        .filter(|d| d.why_dropped == "below_relevance_floor")
        .map(|d| d.id.as_str())
        .collect();
    assert_eq!(floor_drops.len(), 5);

    // When 7 items clear the floor, all 7 are kept and only the tail below 0.28 is pruned.
    let mut cands_many_hi = Vec::new();
    for i in 0..7 {
        cands_many_hi.push(candidate(
            &format!("fact:strong{i}"),
            40 + i,
            12,
            1.0 - 0.08 * i as f64,
        ));
    }
    for i in 0..4 {
        cands_many_hi.push(candidate(
            &format!("fact:junk{i}"),
            60 + i,
            12,
            0.20 - 0.02 * i as f64,
        ));
    }
    let trimmed = compile_candidates_with_options(
        "relevance test",
        cands_many_hi,
        4096,
        0.88,
        PackFormat::Compact,
        &PackOptions {
            min_score_ratio: Some(0.28),
            min_items: Some(5),
            ..PackOptions::default()
        },
    );
    assert_eq!(trimmed.selected.len(), 7);
    assert!(trimmed.selected.iter().all(|s| s.id.starts_with("fact:strong")));
    assert_eq!(
        trimmed
            .dropped
            .iter()
            .filter(|d| d.why_dropped == "below_relevance_floor")
            .count(),
        4
    );

    // Setting min_score_ratio = 0.0 disables the floor cleanly.
    let disabled = compile_candidates_with_options(
        "relevance test",
        cands,
        4096,
        0.88,
        PackFormat::Compact,
        &PackOptions {
            min_score_ratio: Some(0.0),
            min_items: Some(5),
            ..PackOptions::default()
        },
    );
    assert_eq!(disabled.selected.len(), 10);
}

#[test]
fn smooth_episode_decay_preserves_single_session_and_spreads_multi_session() {
    // Case A: Single-session preference (4 strong chunks in ep1 vs weak other-session distractors).
    let mut cands_single = Vec::new();
    let mut keys_single = HashMap::new();
    for (i, score) in [1.00, 0.94, 0.88, 0.82].into_iter().enumerate() {
        let id = format!("fact:ep1_{i}");
        cands_single.push(candidate(&id, 100 + i, 14, score));
        keys_single.insert(id, "episode:1".to_string());
    }
    for i in 0..4 {
        let id = format!("fact:noise_{i}");
        cands_single.push(candidate(&id, 200 + i, 14, 0.25));
        keys_single.insert(id, format!("episode:{}", 10 + i));
    }
    let single_resp = compile_candidates_with_options(
        "single session preference",
        cands_single,
        4096,
        0.88,
        PackFormat::Compact,
        &PackOptions {
            episode_decay: Some(DEFAULT_EPISODE_DECAY),
            episode_keys: keys_single,
            ..PackOptions::default()
        },
    );
    let top4: Vec<&str> = single_resp
        .selected
        .iter()
        .take(4)
        .map(|s| s.id.as_str())
        .collect();
    assert!(
        top4.iter().all(|id| id.starts_with("fact:ep1_")),
        "smooth 0.88^count decay must keep all 4 coherent single-session chunks ahead of weak distractors: {top4:?}"
    );

    // Case B: Multi-session / temporal (epA has 1.00 and 0.92; epB has 0.86).
    // After picking epA #1, epA #2 decays to 0.92 * 0.88 = 0.8096 < 0.86, so epB takes slot #2.
    let cands_multi = vec![
        candidate("fact:a0", 300, 14, 1.00),
        candidate("fact:a1", 301, 14, 0.92),
        candidate("fact:b0", 302, 14, 0.86),
    ];
    let mut keys_multi = HashMap::new();
    keys_multi.insert("fact:a0".into(), "episode:A".into());
    keys_multi.insert("fact:a1".into(), "episode:A".into());
    keys_multi.insert("fact:b0".into(), "episode:B".into());

    let multi_resp = compile_candidates_with_options(
        "temporal two events",
        cands_multi,
        4096,
        0.88,
        PackFormat::Compact,
        &PackOptions {
            episode_decay: Some(DEFAULT_EPISODE_DECAY),
            episode_keys: keys_multi,
            ..PackOptions::default()
        },
    );
    let order: Vec<&str> = multi_resp.selected.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(order, vec!["fact:a0", "fact:b0", "fact:a1"]);
}

#[test]
fn gentle_length_penalty_prevents_short_fluff_from_inverting_long_gold_chunk() {
    // 25-word (~38-token) short distractor vs 220-word (~300-token) gold chunk.
    // Under old sqrt(1 + tokens/64), 0.72 / 1.26 = 0.571 beat 0.95 / 2.38 = 0.399.
    // Under v0.3.3 (1 + tokens/256)^0.25, the 300-token gold chunk wins cleanly.
    let short_fluff = candidate("fact:short_fluff", 500, 25, 0.72);
    let long_gold = candidate("fact:long_gold", 600, 220, 0.95);
    let resp = compile_candidates_with_options(
        "long gold preference",
        vec![short_fluff, long_gold],
        4096,
        0.88,
        PackFormat::Compact,
        &PackOptions::default(),
    );
    assert_eq!(resp.selected[0].id, "fact:long_gold");
}


fn spawn_tiered_profile_reranker(max_requests: usize) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        for _ in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let body: Value = loop {
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break json!({});
                }
                raw.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&raw);
                if let Some(pos) = text.find("\r\n\r\n") {
                    let hdr = &text[..pos];
                    let len = hdr
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    let rest = &text[pos + 4..];
                    if rest.len() >= len {
                        break serde_json::from_str(&rest[..len]).unwrap_or(json!({}));
                    }
                }
            };
            let docs = body["documents"].as_array().cloned().unwrap_or_default();
            let results: Vec<Value> = docs
                .iter()
                .enumerate()
                .map(|(idx, d)| {
                    let t = d.as_str().unwrap_or("");
                    let score = if t.contains("TIER_TOP") {
                        1.0
                    } else if t.contains("TIER_MID") {
                        0.34
                    } else {
                        0.10
                    };
                    json!({"index": idx, "relevance_score": score})
                })
                .collect();
            let resp_body = json!({ "results": results }).to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    (format!("http://{addr}/v1/rerank"), handle)
}

#[test]
fn reader_profiles_and_overrides_drive_compile_and_mcp_end_to_end() {
    let dir = TempDir::new().unwrap();
    let mut cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "profiles".into(),
            title: "Reader profile calibration".into(),
            content: "Session wrapper".into(),
            source: "test".into(),
        })
        .unwrap();

    for i in 0..5 {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!("calibron TIER_TOP_{i} {}", unique_words(700 + i, 8)),
                ..Default::default()
            })
            .unwrap();
    }
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: format!("calibron TIER_MID_0 {}", unique_words(750, 8)),
            ..Default::default()
        })
        .unwrap();
    for i in 0..3 {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!("calibron TIER_LOW_{i} {}", unique_words(800 + i, 8)),
                ..Default::default()
            })
            .unwrap();
    }
    drop(store);

    // 9 compile requests will hit the tiered mock reranker below.
    let (rerank_url, handle) = spawn_tiered_profile_reranker(9);
    cfg.rerank_endpoint = Some(rerank_url);
    cfg.rerank_candidates = Some(20);
    cfg.rerank_blend_weight = Some(1.0);
    cfg.timeout_ms = 5_000;
    cfg.validate().unwrap();

    let base_req = |profile: Option<&str>, model: Option<&str>| CompileRequest {
        query: "calibron".into(),
        token_budget: 4096,
        corpus: Some("profiles".into()),
        include_core_blocks: false,
        include_vault: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        expand_neighbors: false,
        reader_profile: profile.map(str::to_string),
        reader_model: model.map(str::to_string),
        ..CompileRequest::default()
    };

    // 1. Default omitted profile == "standard": no floor pruning, keeps all 9 facts, Compact.
    let def_resp = compile_context(&cfg, &base_req(None, None)).unwrap();
    assert_eq!(def_resp.pack_format, PackFormat::Compact);
    assert_eq!(def_resp.selected.len(), 9);
    assert_eq!(
        def_resp
            .dropped
            .iter()
            .filter(|d| d.why_dropped == "below_relevance_floor")
            .count(),
        0
    );

    // 2. Explicit "standard": keeps all 9 facts.
    let std_resp = compile_context(&cfg, &base_req(Some("standard"), None)).unwrap();
    assert_eq!(std_resp.pack_format, PackFormat::Compact);
    assert_eq!(std_resp.selected.len(), 9);

    // 3. Explicit "thinking" (min_score_ratio = 0.28): drops TIER_MID (0.34) + 3 TIER_LOW.
    let think_resp = compile_context(&cfg, &base_req(Some("thinking"), None)).unwrap();
    assert_eq!(think_resp.pack_format, PackFormat::Compact);
    assert_eq!(think_resp.selected.len(), 5);
    assert!(think_resp.selected.iter().all(|s| s.text.contains("TIER_TOP")));
    assert_eq!(
        think_resp
            .dropped
            .iter()
            .filter(|d| d.why_dropped == "below_relevance_floor")
            .count(),
        4
    );

    // 4. Explicit "small" (min_score_ratio = 0.25): keeps 5 TIER_TOP + TIER_MID (0.34 >= 0.25), drops 3 TIER_LOW.
    let small_resp = compile_context(&cfg, &base_req(Some("small"), None)).unwrap();
    assert_eq!(small_resp.pack_format, PackFormat::Compact);
    assert_eq!(small_resp.selected.len(), 6);
    assert!(small_resp.selected.iter().any(|s| s.text.contains("TIER_MID")));
    assert_eq!(
        small_resp
            .dropped
            .iter()
            .filter(|d| d.why_dropped == "below_relevance_floor")
            .count(),
        3
    );

    // 5. "auto" with Thinking model -> matches "thinking" (5 selected).
    let auto_think = compile_context(
        &cfg,
        &base_req(Some("auto"), Some("Qwen3-30B-A3B-Thinking-2507")),
    )
    .unwrap();
    assert_eq!(auto_think.selected.len(), 5);

    // 6. "auto" with 7B model -> matches "small" (6 selected).
    let auto_small =
        compile_context(&cfg, &base_req(Some("auto"), Some("Qwen2.5-7B-Instruct"))).unwrap();
    assert_eq!(auto_small.selected.len(), 6);

    // 7. "auto" with 30B-A3B Instruct -> matches "standard" (9 selected, A3B not misread as 3b).
    let auto_std = compile_context(
        &cfg,
        &base_req(Some("auto"), Some("Qwen3-30B-A3B-Instruct-2507")),
    )
    .unwrap();
    assert_eq!(auto_std.selected.len(), 9);

    // 8. Explicit overrides beat "thinking" profile defaults.
    let mut override_req = base_req(Some("thinking"), None);
    override_req.min_score_ratio = Some(0.0);
    override_req.episode_decay = Some(1.0);
    override_req.pack_format = PackFormat::Markdown;
    let override_resp = compile_context(&cfg, &override_req).unwrap();
    assert_eq!(override_resp.pack_format, PackFormat::Markdown);
    assert!(override_resp.compiled_text.starts_with("# Compiled Context"));
    assert_eq!(override_resp.selected.len(), 9);

    // 9. MCP memory_compile_context honors reader_profile + explicit overrides.
    let mcp_ok = mcp::dispatch(
        &cfg,
        &json!({
            "jsonrpc": "2.0",
            "id": 91,
            "method": "tools/call",
            "params": {
                "name": "memory_compile_context",
                "arguments": {
                    "query": "calibron",
                    "corpus": "profiles",
                    "token_budget": 4096,
                    "include_core_blocks": false,
                    "include_vault": false,
                    "include_foresight": false,
                    "include_scenes": false,
                    "include_trajectories": false,
                    "expand_neighbors": false,
                    "reader_profile": "standard",
                    "min_score_ratio": 0.28,
                    "pack_format": "json"
                }
            }
        }),
    )
    .unwrap();
    assert_eq!(mcp_ok["result"]["isError"], json!(false), "mcp: {mcp_ok}");
    let mcp_body: Value =
        serde_json::from_str(mcp_ok["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(mcp_body["pack_format"], json!("json"));
    assert_eq!(mcp_body["selected"].as_array().unwrap().len(), 5);

    handle.join().unwrap();

    // 10. Invalid reader_profile fails fast on both library and MCP paths.
    let invalid_lib = compile_context(&cfg, &base_req(Some("ultra"), None));
    assert!(invalid_lib.is_err());

    let mcp_bad = mcp::dispatch(
        &cfg,
        &json!({
            "jsonrpc": "2.0",
            "id": 92,
            "method": "tools/call",
            "params": {
                "name": "memory_compile_context",
                "arguments": {
                    "query": "calibron",
                    "reader_profile": "ultra"
                }
            }
        }),
    )
    .unwrap();
    assert_eq!(mcp_bad["result"]["isError"], json!(true));
}
