//! v0.3.2 retrieval and packing upgrades: RRF + rerank score blending in
//! `/v1/context/compile`, compact pack format, selective top-4 neighbor expansion,
//! and the soft per-episode cap.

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
        self, CandidateItem, CompileRequest, MAX_NEIGHBOR_EXPANSIONS, PackFormat, PackOptions,
        compile_candidates_with_options, compile_context, estimate_tokens,
    },
    config::Config,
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

/// Deterministic 5-letter pseudo-word, unique per `n`, never a real query term.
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
        .map(|k| word(seed * 31 + k))
        .collect::<Vec<_>>()
        .join(" ")
}

fn memory_only(query: &str, corpus: &str) -> CompileRequest {
    CompileRequest {
        query: query.into(),
        corpus: Some(corpus.into()),
        include_core_blocks: false,
        include_vault: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        ..CompileRequest::default()
    }
}

/// Seeds `sessions` episodes of three turns each: an unrelated lead-in, a Quasar
/// keyword turn (the only query match), and an unrelated follow-up.
fn seed_dialogue(store: &MemoryStore, corpus: &str, sessions: usize) {
    for i in 0..sessions {
        let ep = store
            .add_episode(&NewEpisode {
                layer: "episodic".into(),
                corpus: corpus.into(),
                title: format!("Session {}", word(9_000 + i)),
                content: unique_words(5_000 + i, 4),
                source: "test".into(),
            })
            .unwrap();
        for (turn, text) in [
            format!("Lead {}", unique_words(1_000 + i, 5)),
            format!("Quasar keyword {}", unique_words(2_000 + i, 5)),
            format!("Follow {}", unique_words(3_000 + i, 5)),
        ]
        .into_iter()
        .enumerate()
        {
            store
                .add_fact(&NewFact {
                    episode_id: ep.id,
                    statement: text,
                    valid_from: Some(format!("2026-05-{:02}T10:0{turn}:00Z", i + 1)),
                    ..Default::default()
                })
                .unwrap();
        }
    }
}

#[test]
fn compact_pack_format_parses_and_is_leaner_than_markdown() {
    let req: CompileRequest = serde_json::from_value(json!({
        "query": "Quasar keyword",
        "pack_format": "compact",
        "max_per_episode": 2,
        "expand_neighbors": false
    }))
    .unwrap();
    assert_eq!(req.pack_format, PackFormat::Compact);
    assert_eq!(req.max_per_episode, Some(2));
    assert!(!req.expand_neighbors);
    assert_eq!(CompileRequest::default().max_per_episode, None);
    assert_eq!(
        serde_json::to_value(PackFormat::Compact).unwrap(),
        json!("compact")
    );

    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    seed_dialogue(&store, "compact", 6);
    drop(store);

    let base = CompileRequest {
        token_budget: 4096,
        expand_neighbors: false,
        ..memory_only("Quasar keyword", "compact")
    };
    let md = compile_context(
        &cfg,
        &CompileRequest {
            pack_format: PackFormat::Markdown,
            ..base.clone()
        },
    )
    .unwrap();
    let compact = compile_context(
        &cfg,
        &CompileRequest {
            pack_format: PackFormat::Compact,
            ..base
        },
    )
    .unwrap();
    assert!(!compact.selected.is_empty());
    assert_eq!(compact.pack_format, PackFormat::Compact);
    let md_ids: Vec<&str> = md.selected.iter().map(|s| s.id.as_str()).collect();
    let compact_ids: Vec<&str> = compact.selected.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(md_ids, compact_ids, "pack format must not change selection");
    assert_eq!(md.tokens_used, compact.tokens_used);

    assert!(compact.compiled_text.starts_with("[1] "));
    assert!(!compact.compiled_text.contains("# Compiled Context"));
    assert!(!compact.compiled_text.contains("## ["));
    for (i, item) in compact.selected.iter().enumerate() {
        assert!(
            compact
                .compiled_text
                .contains(&format!("[{}] {}", i + 1, item.text.trim()))
        );
        assert!(!compact.compiled_text.contains(&format!("({})", item.kind)));
    }
    let md_len = estimate_tokens(&md.compiled_text);
    let compact_len = estimate_tokens(&compact.compiled_text);
    assert!(
        compact_len + 4 * compact.selected.len() <= md_len,
        "compact framing should save several tokens per item ({compact_len} vs {md_len})"
    );

    // Empty compact packs stay well-formed.
    let empty = compiler::compile_candidates("nothing", Vec::new(), 256, 0.72, PackFormat::Compact);
    assert_eq!(empty.compiled_text, "(empty)\n");
}

#[test]
fn neighbor_expansion_is_capped_to_top_four_highest_scoring_hits() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    seed_dialogue(&store, "nbr", 10);
    drop(store);

    // max_candidates = 10 keeps the low-scoring graph-expanded sibling turns out of
    // the hit list so they can only enter the pack through neighbor expansion.
    let base = CompileRequest {
        token_budget: 8192,
        pack_format: PackFormat::Compact,
        max_candidates: 10,
        ..memory_only("Quasar keyword", "nbr")
    };
    let expanded = compile_context(
        &cfg,
        &CompileRequest {
            expand_neighbors: true,
            ..base.clone()
        },
    )
    .unwrap();
    let plain = compile_context(
        &cfg,
        &CompileRequest {
            expand_neighbors: false,
            ..base
        },
    )
    .unwrap();

    let quasar_facts = |resp: &compiler::CompileResponse| -> usize {
        resp.selected
            .iter()
            .filter(|s| s.kind == "fact" && s.text.contains("Quasar keyword"))
            .count()
    };
    assert_eq!(quasar_facts(&plain), 10, "all 10 matched turns selected");
    assert_eq!(quasar_facts(&expanded), 10);
    assert!(
        plain.selected.iter().all(|s| !s.text.contains('\n')),
        "no expansion when expand_neighbors is false"
    );

    let expanded_items: Vec<&compiler::SelectedItem> = expanded
        .selected
        .iter()
        .filter(|s| s.kind == "fact" && s.text.contains('\n'))
        .collect();
    assert_eq!(MAX_NEIGHBOR_EXPANSIONS, 4);
    assert_eq!(
        expanded_items.len(),
        MAX_NEIGHBOR_EXPANSIONS,
        "exactly the top-4 hits are expanded"
    );
    for item in &expanded_items {
        let lines: Vec<&str> = item.text.lines().collect();
        assert_eq!(lines.len(), 3, "lead-in, hit, follow-up: {:?}", item.text);
        assert!(lines[0].starts_with("Lead "));
        assert!(lines[1].starts_with("Quasar keyword "));
        assert!(lines[2].starts_with("Follow "));
    }

    // The expanded hits are the highest-scoring matched turns.
    let min_expanded = expanded_items
        .iter()
        .map(|s| s.score)
        .fold(f64::INFINITY, f64::min);
    let max_unexpanded = expanded
        .selected
        .iter()
        .filter(|s| s.kind == "fact" && s.text.contains("Quasar keyword") && !s.text.contains('\n'))
        .map(|s| s.score)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        min_expanded >= max_unexpanded,
        "expanded {min_expanded} must outrank unexpanded {max_unexpanded}"
    );

    // Expansion stays bounded: at most 2 extra turns per expanded hit.
    let extra_lines: usize = expanded_items.iter().map(|s| s.text.lines().count() - 1).sum();
    assert!(extra_lines <= 2 * MAX_NEIGHBOR_EXPANSIONS);
}

fn fixed_width_candidate(id: &str, seed: usize, raw_score: f64) -> CandidateItem {
    // 12 unique 5-letter words: identical token estimates, zero lexical overlap.
    CandidateItem {
        id: id.into(),
        kind: "fact".into(),
        citation: id.into(),
        text: unique_words(seed, 12),
        raw_score,
        source_group: "memory",
        pinned: false,
        superseded: false,
    }
}

#[test]
fn max_per_episode_soft_cap_lets_a_second_session_in_without_dropping_budget() {
    let mut candidates = Vec::new();
    let mut episode_keys = HashMap::new();
    for i in 0..5 {
        let id = format!("fact:a{i}");
        candidates.push(fixed_width_candidate(&id, 100 + i, 1.0 - 0.02 * i as f64));
        episode_keys.insert(id, "episode:1".to_string());
    }
    for i in 0..2 {
        let id = format!("fact:b{i}");
        candidates.push(fixed_width_candidate(&id, 200 + i, 0.5 - 0.02 * i as f64));
        episode_keys.insert(id, "episode:2".to_string());
    }
    // An unkeyed candidate is never capped.
    candidates.push(fixed_width_candidate("vault:x", 300, 0.10));

    let per_item = estimate_tokens(&candidates[0].text);
    assert!(candidates.iter().all(|c| estimate_tokens(&c.text) == per_item));
    let budget = per_item * 4 + per_item / 2;

    let pick = |cap: Option<usize>, budget: usize| -> Vec<String> {
        compile_candidates_with_options(
            "session recall",
            candidates.clone(),
            budget,
            0.72,
            PackFormat::Compact,
            &PackOptions {
                max_per_episode: cap,
                episode_keys: episode_keys.clone(),
                episode_decay: Some(1.0),
                ..PackOptions::default()
            },
        )
        .selected
        .into_iter()
        .map(|s| s.id)
        .collect()
    };

    // Without a cap, session A crowds out session B entirely.
    let uncapped = pick(None, budget);
    assert_eq!(uncapped.len(), 4);
    assert!(uncapped.iter().all(|id| id.starts_with("fact:a")));
    assert_eq!(pick(Some(0), budget), uncapped, "0 disables the cap");

    // With max_per_episode = 2, both sessions get represented.
    let capped = pick(Some(2), budget);
    assert_eq!(capped.len(), 4);
    assert_eq!(capped.iter().filter(|id| id.starts_with("fact:a")).count(), 2);
    assert_eq!(capped.iter().filter(|id| id.starts_with("fact:b")).count(), 2);
    assert!(capped.contains(&"fact:a0".to_string()));
    assert!(capped.contains(&"fact:a1".to_string()));

    // Soft: with room to spare, deferred over-cap items are still packed.
    let roomy = pick(Some(2), per_item * 20);
    assert_eq!(roomy.len(), candidates.len());
    // Under-cap items (both sessions plus the unkeyed one) precede deferred ones.
    let first_five: Vec<&String> = roomy.iter().take(5).collect();
    assert_eq!(first_five.iter().filter(|id| id.starts_with("fact:a")).count(), 2);
    assert!(first_five.iter().any(|id| *id == "vault:x"));

    // Default compile_candidates keeps the previous uncapped behavior.
    let legacy: Vec<String> =
        compiler::compile_candidates("session recall", candidates.clone(), budget, 0.72, PackFormat::Compact)
            .selected
            .into_iter()
            .map(|s| s.id)
            .collect();
    assert_eq!(legacy, uncapped);
}

#[test]
fn compile_context_max_per_episode_spreads_selection_across_sessions() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let mut episode_ids = Vec::new();
    for (s, n_matches) in [(0usize, 5usize), (1, 2)] {
        let ep = store
            .add_episode(&NewEpisode {
                layer: "episodic".into(),
                corpus: "cap".into(),
                title: format!("Session {}", word(7_000 + s)),
                content: unique_words(7_100 + s, 4),
                source: "test".into(),
            })
            .unwrap();
        episode_ids.push(ep.id);
        for k in 0..n_matches {
            // Session 0 turns repeat the query terms for a stronger lexical match.
            let lead = if s == 0 {
                "Nebula voyage Nebula voyage"
            } else {
                "Nebula voyage"
            };
            store
                .add_fact(&NewFact {
                    episode_id: ep.id,
                    statement: format!("{lead} {}", unique_words(8_000 + s * 100 + k, 6)),
                    ..Default::default()
                })
                .unwrap();
        }
    }
    drop(store);

    let base = CompileRequest {
        token_budget: 8192,
        expand_neighbors: false,
        pack_format: PackFormat::Compact,
        ..memory_only("Nebula voyage", "cap")
    };
    let roomy = compile_context(&cfg, &base).unwrap();
    let roomy_facts: Vec<&compiler::SelectedItem> =
        roomy.selected.iter().filter(|s| s.kind == "fact").collect();
    assert_eq!(roomy_facts.len(), 7);
    let per_item = roomy_facts.iter().map(|s| s.tokens).max().unwrap();
    let budget = per_item * 4 + per_item / 2;

    let session_of = |text: &str| -> usize {
        if text.starts_with("Nebula voyage Nebula voyage") { 0 } else { 1 }
    };
    let tight = |cap: Option<usize>| -> Vec<usize> {
        compile_context(
            &cfg,
            &CompileRequest {
                token_budget: budget,
                max_per_episode: cap,
                episode_decay: Some(1.0),
                ..base.clone()
            },
        )
        .unwrap()
        .selected
        .iter()
        .filter(|s| s.kind == "fact")
        .map(|s| session_of(&s.text))
        .collect()
    };

    let uncapped = tight(None);
    assert!(
        uncapped.iter().filter(|s| **s == 0).count() >= 3,
        "without a cap the long session dominates: {uncapped:?}"
    );
    let capped = tight(Some(2));
    assert!(capped.iter().filter(|s| **s == 0).count() <= 2, "{capped:?}");
    assert!(capped.iter().filter(|s| **s == 1).count() >= 2, "{capped:?}");
}

/// Loopback mock `/v1/rerank` that scores every document, strongly preferring
/// documents containing `winner` and marginally preferring `nudge` over the rest.
fn spawn_mock_reranker(
    winner: &'static str,
    nudge: &'static str,
    requests: usize,
) -> (String, Arc<Mutex<Vec<Value>>>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let captured = Arc::new(Mutex::new(Vec::new()));
    let cap = captured.clone();
    let handle = thread::spawn(move || {
        for _ in 0..requests {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut buf = Vec::new();
            let mut chunk = [0u8; 8192];
            let body: Value = loop {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break json!({});
                }
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf).to_string();
                if let Some((head, rest)) = text.split_once("\r\n\r\n") {
                    let len = head
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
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
                    let score = if t.contains(winner) {
                        8.0
                    } else if t.contains(nudge) {
                        -1.0
                    } else {
                        -1.2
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
fn compile_blends_rrf_with_rerank_and_honors_rerank_candidates() {
    let dir = TempDir::new().unwrap();
    let mut cfg = test_config(&dir);
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "blend".into(),
            title: format!("Session {}", word(4_242)),
            content: unique_words(4_300, 4),
            source: "test".into(),
        })
        .unwrap();
    for k in 0..8 {
        let marker = match k {
            0 => " TARGETWIN",
            1 => " NUDGEMARK",
            _ => "",
        };
        // Stage-1 lexical order: k2..k4 (3 reps), then the marked k0/k1 (2 reps),
        // then k5..k7 (1 rep), so both marked turns sit inside the rerank window.
        let reps = match k {
            0 | 1 => 2,
            2..=4 => 3,
            _ => 1,
        };
        let lead = vec!["Orbit relay"; reps].join(" ");
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!("{lead}{marker} {}", unique_words(4_400 + k, 6)),
                ..Default::default()
            })
            .unwrap();
    }
    drop(store);

    let (ep_url, captured, handle) = spawn_mock_reranker("TARGETWIN", "NUDGEMARK", 1);
    cfg.rerank_endpoint = Some(ep_url);
    cfg.rerank_candidates = Some(6);
    cfg.timeout_ms = 5_000;
    cfg.validate().unwrap();

    let resp = compile_context(
        &cfg,
        &CompileRequest {
            token_budget: 8192,
            expand_neighbors: false,
            pack_format: PackFormat::Compact,
            ..memory_only("Orbit relay", "blend")
        },
    )
    .unwrap();
    handle.join().unwrap();

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    let n_docs = reqs[0]["documents"].as_array().unwrap().len();
    assert!(n_docs <= 6, "rerank_candidates caps reranked docs: {n_docs}");
    assert_eq!(reqs[0]["top_n"].as_u64().unwrap() as usize, n_docs, "every candidate is scored");

    let facts: Vec<&compiler::SelectedItem> =
        resp.selected.iter().filter(|s| s.kind == "fact").collect();
    assert!(!facts.is_empty());
    // Decisive cross-encoder win is promoted to the top...
    assert!(facts[0].text.contains("TARGETWIN"), "{:?}", facts[0].text);
    assert!((facts[0].score - 1.0).abs() < 1e-9);
    // ...while every selected score stays a normalized blend in [0, 1].
    assert!(resp.selected.iter().all(|s| (0.0..=1.0).contains(&s.score)));
    // A marginal rerank nudge does not overwrite stronger Stage-1 evidence.
    let nudge_pos = facts.iter().position(|s| s.text.contains("NUDGEMARK"));
    if let Some(pos) = nudge_pos {
        assert!(pos > 1, "marginal rerank nudge must not jump to rank 2 (pos {pos})");
    }
}
