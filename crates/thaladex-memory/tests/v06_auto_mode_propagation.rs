//! Part 1: Resolved reader execution state, thinking propagation, and compile cache separation tests.

use hyper::server::conn::http1;
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use tempfile::TempDir;
use thaladex_memory::compiler::{
    CompileRequest, DEFAULT_MIN_SCORE_RATIO, PackFormat, ReaderProfile, SMALL_MIN_SCORE_RATIO,
    THINKING_MIN_SCORE_RATIO, clear_compile_cache, compile_context, resolve_reader_profile,
};
use thaladex_memory::config::Config;
use thaladex_memory::http;
use thaladex_memory::memory::{MemoryStore, NewEpisode, NewFact};
use thaladex_memory::reader_state::{
    EffectiveThinking, alias_implies_thinking, resolve_reader_state,
};

fn make_config(tmp: &TempDir, rerank_url: Option<String>, cache_entries: usize) -> Config {
    let vault = tmp.path().join("vault");
    let state = tmp.path().join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    let cfg_path = tmp.path().join("config.toml");
    let rerank_block = if let Some(url) = rerank_url {
        format!(
            "rerank_endpoint = \"{url}\"\nrerank_model = \"mock-part1\"\nrerank_mode = \"external\"\nrerank_blend_weight = 1.0\n"
        )
    } else {
        "rerank_mode = \"off\"\n".to_string()
    };
    std::fs::write(
        &cfg_path,
        format!(
            r#"vault_root = "{vault}"
state_root = "{state}"
model = "bge-small-en-v1.5"
endpoints = []
bind = "127.0.0.1:0"
timeout_ms = 2000
hourly_seconds = 3600
max_chunk_tokens = 200
chunk_overlap_tokens = 20
compile_cache_entries = {cache_entries}
{rerank_block}"#,
            vault = vault.display(),
            state = state.display(),
        ),
    )
    .unwrap();
    Config::load(&cfg_path).unwrap()
}

fn alpha_word(n: usize) -> String {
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
        .map(|i| alpha_word(seed * 37 + i))
        .collect::<Vec<_>>()
        .join(" ")
}

fn seed_tiered_corpus(cfg: &Config, corpus: &str) {
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: corpus.into(),
            title: "Part 1 calibration".into(),
            content: "Calibration wrapper".into(),
            source: "test".into(),
        })
        .unwrap();
    for i in 0..5 {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!("v06matrix TOP_FACT_{i} {}", unique_words(100 + i, 8)),
                ..Default::default()
            })
            .unwrap();
    }
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: format!("v06matrix MID_FACT_0 {}", unique_words(200, 8)),
            ..Default::default()
        })
        .unwrap();
    for i in 0..3 {
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: format!("v06matrix LOW_FACT_{i} {}", unique_words(300 + i, 8)),
                ..Default::default()
            })
            .unwrap();
    }
}

fn spawn_tiered_reranker() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_bg = Arc::clone(&calls);

    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let body_json: Value = loop {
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
            calls_bg.fetch_add(1, Ordering::SeqCst);
            let docs = body_json["documents"].as_array().cloned().unwrap_or_default();
            let mut results = Vec::new();
            for (idx, doc) in docs.iter().enumerate() {
                let text = doc.as_str().unwrap_or("");
                let score = if text.contains("TOP_FACT") {
                    1.0
                } else if text.contains("MID_FACT") {
                    0.20
                } else {
                    0.10
                };
                results.push(json!({"index": idx, "relevance_score": score}));
            }
            let body = json!({"results": results}).to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    (format!("http://{addr}/v1/rerank"), calls)
}

#[test]
fn invariant_1_2_3_negation_guard_unknown_distinct_from_off_and_explicit_overrides() {
    // Negation guard: negated forms must NEVER match thinking heuristic
    for negated in [
        "non-thinking",
        "non_thinking",
        "nothink",
        "no-think",
        "instruct-no-think",
        "Qwen3-30B-Instruct-No-Think",
        "rethink-instruct",
    ] {
        assert!(!alias_implies_thinking(negated), "false positive on {negated}");
        let p = resolve_reader_profile(Some("auto"), Some(negated)).unwrap();
        assert_eq!(p.profile, ReaderProfile::Standard, "expected Standard for {negated}");
    }

    // Positive forms still match
    for pos in [
        "qwen3-thinking-30b",
        "qwen3-thinking-8b",
        "Qwen3-30B-A3B-Thinking-2507",
        "Qwen/QwQ-32B",
        "DeepSeek-R1",
        "o1-mini",
        "o3-mini",
    ] {
        assert!(alias_implies_thinking(pos), "expected thinking cue on {pos}");
    }

    // Think-named aliases with explicit thinking=off skip thinking classification
    let s30 = resolve_reader_state(
        Some("auto"),
        Some("qwen3-thinking-30b"),
        Some(EffectiveThinking::Off),
        None,
        None,
        None,
        Some(1024),
        8192,
        256,
        true,
    )
    .unwrap();
    assert_eq!(s30.effective_thinking, EffectiveThinking::Off);
    assert_eq!(s30.resolved_profile, ReaderProfile::Standard);
    assert_eq!(s30.min_score_ratio, DEFAULT_MIN_SCORE_RATIO);

    let s8 = resolve_reader_state(
        Some("auto"),
        Some("qwen3-thinking-8b"),
        Some(EffectiveThinking::Off),
        None,
        None,
        None,
        Some(1024),
        8192,
        256,
        true,
    )
    .unwrap();
    assert_eq!(s8.effective_thinking, EffectiveThinking::Off);
    assert_eq!(s8.resolved_profile, ReaderProfile::Small);
    assert_eq!(s8.min_score_ratio, SMALL_MIN_SCORE_RATIO);

    // Explicit thinking=on wins over misleading "non-thinking" alias
    let non_t_on = resolve_reader_state(
        Some("auto"),
        Some("non-thinking"),
        Some(EffectiveThinking::On),
        None,
        None,
        None,
        None,
        8192,
        0,
        true,
    )
    .unwrap();
    assert_eq!(non_t_on.effective_thinking, EffectiveThinking::On);
    assert_eq!(non_t_on.resolved_profile, ReaderProfile::Thinking);
    assert_eq!(non_t_on.min_score_ratio, THINKING_MIN_SCORE_RATIO);

    // Neutral or "non-thinking" with unspecified thinking => Unknown (never coerced to Off)
    for neutral in ["qwen3-30b-instruct", "non-thinking", ""] {
        let st = resolve_reader_state(
            Some("auto"),
            Some(neutral),
            None,
            None,
            None,
            None,
            None,
            8192,
            0,
            true,
        )
        .unwrap();
        assert_eq!(st.effective_thinking, EffectiveThinking::Unknown, "for {neutral}");
        assert_ne!(st.effective_thinking, EffectiveThinking::Off);
        assert_eq!(st.resolved_profile, ReaderProfile::Standard);
    }

    // Explicit min_score_ratio=0.0 preserved under auto + thinking=on
    let floor_zero = resolve_reader_state(
        Some("auto"),
        Some("qwen3-30b-instruct"),
        Some(EffectiveThinking::On),
        Some(0.0),
        None,
        None,
        None,
        8192,
        0,
        true,
    )
    .unwrap();
    assert_eq!(floor_zero.resolved_profile, ReaderProfile::Thinking);
    assert_eq!(floor_zero.min_score_ratio, 0.0);
    assert_eq!(floor_zero.explicit_overrides.min_score_ratio, Some(0.0));

    // Single reservation budget math
    let budgeted = resolve_reader_state(
        Some("auto"),
        Some("qwen3-30b-instruct"),
        Some(EffectiveThinking::On),
        None,
        None,
        Some(PackFormat::Compact),
        Some(2048),
        8192,
        500,
        true,
    )
    .unwrap();
    assert_eq!(budgeted.total_generation_allowance, 2048);
    assert_eq!(budgeted.available_memory_budget, 8192 - 2048 - 500);
    assert!(!budgeted.is_impossible_fit(64));
}

#[test]
fn invariant_6_cache_key_separation_and_resolved_policy_without_cache() {
    clear_compile_cache();
    let tmp = TempDir::new().unwrap();
    let (rerank_url, rerank_calls) = spawn_tiered_reranker();
    // Test with compile_cache_entries = 0 first: cache_key_sha256 MUST still be emitted!
    let cfg_nocache = make_config(&tmp, Some(rerank_url.clone()), 0);
    seed_tiered_corpus(&cfg_nocache, "p1nocache");

    let req_on = CompileRequest {
        query: "v06matrix".into(),
        token_budget: 2048,
        corpus: Some("p1nocache".into()),
        include_core_blocks: false,
        include_vault: false,
        include_foresight: false,
        include_scenes: false,
        include_trajectories: false,
        expand_neighbors: false,
        reader_profile: Some("auto".into()),
        reader_model: Some("qwen3-30b-instruct".into()),
        thinking: Some(EffectiveThinking::On),
        ..CompileRequest::default()
    };
    let mut req_off = req_on.clone();
    req_off.thinking = Some(EffectiveThinking::Off);
    let mut req_unk = req_on.clone();
    req_unk.thinking = None;

    let r_on = compile_context(&cfg_nocache, &req_on).unwrap();
    let r_off = compile_context(&cfg_nocache, &req_off).unwrap();
    let r_unk = compile_context(&cfg_nocache, &req_unk).unwrap();

    assert_eq!(r_on.resolved_policy["effective_thinking"], json!("on"));
    assert_eq!(r_on.resolved_policy["profile"], json!("thinking"));
    assert_eq!(r_on.resolved_policy["final_model_alias"], json!("qwen3-30b-instruct"));
    assert_eq!(r_on.selected.len(), 5);

    assert_eq!(r_off.resolved_policy["effective_thinking"], json!("off"));
    assert_eq!(r_off.resolved_policy["profile"], json!("standard"));
    assert_eq!(r_off.selected.len(), 9);

    assert_eq!(r_unk.resolved_policy["effective_thinking"], json!("unknown"));
    assert_eq!(r_unk.resolved_policy["profile"], json!("standard"));
    assert_eq!(r_unk.selected.len(), 9);

    let keys: HashSet<String> = [
        r_on.resolved_policy["cache_key_sha256"].as_str().unwrap().to_string(),
        r_off.resolved_policy["cache_key_sha256"].as_str().unwrap().to_string(),
        r_unk.resolved_policy["cache_key_sha256"].as_str().unwrap().to_string(),
    ]
    .into_iter()
    .collect();
    assert_eq!(keys.len(), 3, "expected 3 distinct cache keys for on/off/unknown");

    // Explicit min_score_ratio=0.0 under auto+thinking=on preserves all 9 items and differs in cache key
    let mut req_on_floor0 = req_on.clone();
    req_on_floor0.min_score_ratio = Some(0.0);
    let r_on_floor0 = compile_context(&cfg_nocache, &req_on_floor0).unwrap();
    assert_eq!(r_on_floor0.selected.len(), 9);
    assert_eq!(r_on_floor0.resolved_policy["min_score_ratio"], json!(0.0));
    assert_eq!(
        r_on_floor0.resolved_policy["explicit_overrides"]["min_score_ratio"],
        json!(0.0)
    );
    assert_ne!(
        r_on_floor0.resolved_policy["cache_key_sha256"],
        r_on.resolved_policy["cache_key_sha256"]
    );

    // Now test with compile_cache_entries = 16: zero cross-hit contamination!
    clear_compile_cache();
    let tmp_cache = TempDir::new().unwrap();
    let cfg_cache = make_config(&tmp_cache, Some(rerank_url), 16);
    seed_tiered_corpus(&cfg_cache, "p1cache");
    let before = rerank_calls.load(Ordering::SeqCst);

    let mut c_on = req_on.clone();
    c_on.corpus = Some("p1cache".into());
    let mut c_off = req_off.clone();
    c_off.corpus = Some("p1cache".into());
    let mut c_unk = req_unk.clone();
    c_unk.corpus = Some("p1cache".into());
    let mut c_on_floor0 = req_on_floor0.clone();
    c_on_floor0.corpus = Some("p1cache".into());

    let h_on_1 = compile_context(&cfg_cache, &c_on).unwrap();
    let h_off_1 = compile_context(&cfg_cache, &c_off).unwrap();
    let h_unk_1 = compile_context(&cfg_cache, &c_unk).unwrap();
    let h_on_f0_1 = compile_context(&cfg_cache, &c_on_floor0).unwrap();

    assert!(!h_on_1.cache_hit);
    assert!(!h_off_1.cache_hit);
    assert!(!h_unk_1.cache_hit);
    assert!(!h_on_f0_1.cache_hit);
    assert_eq!(rerank_calls.load(Ordering::SeqCst) - before, 4);

    // Second round hits its own entry only
    let h_on_2 = compile_context(&cfg_cache, &c_on).unwrap();
    let h_off_2 = compile_context(&cfg_cache, &c_off).unwrap();
    let h_unk_2 = compile_context(&cfg_cache, &c_unk).unwrap();
    let h_on_f0_2 = compile_context(&cfg_cache, &c_on_floor0).unwrap();

    assert!(h_on_2.cache_hit);
    assert!(h_off_2.cache_hit);
    assert!(h_unk_2.cache_hit);
    assert!(h_on_f0_2.cache_hit);
    assert_eq!(h_on_2.selected.len(), 5);
    assert_eq!(h_off_2.selected.len(), 9);
    assert_eq!(h_unk_2.selected.len(), 9);
    assert_eq!(h_on_f0_2.selected.len(), 9);
    assert_eq!(h_off_2.resolved_policy["effective_thinking"], json!("off"));
    assert_eq!(h_unk_2.resolved_policy["effective_thinking"], json!("unknown"));
    assert_eq!(rerank_calls.load(Ordering::SeqCst) - before, 4);
}

#[tokio::test]
async fn http_compile_validates_thinking_enum_and_propagates_resolved_policy() {
    let tmp = TempDir::new().unwrap();
    let cfg = make_config(&tmp, None, 0);
    seed_tiered_corpus(&cfg, "http_p1");
    let app = http::router(cfg).unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let svc = TowerToHyperService::new(app.clone());
            tokio::spawn(async move {
                let _ = http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });

    let client = reqwest::Client::new();
    let url = format!("http://{addr}/v1/context/compile");

    // Invalid thinking value -> HTTP 400
    for bad_thinking in [json!("maybe"), json!(true), json!(123)] {
        let resp = client
            .post(&url)
            .json(&json!({
                "query": "v06matrix",
                "corpus": "http_p1",
                "thinking": bad_thinking
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::BAD_REQUEST);
    }

    // Valid thinking="off" with qwen3-thinking-30b + reader_profile="auto" -> standard (0.0)
    let resp_ok = client
        .post(&url)
        .json(&json!({
            "query": "v06matrix",
            "corpus": "http_p1",
            "include_core_blocks": false,
            "include_vault": false,
            "include_foresight": false,
            "include_scenes": false,
            "include_trajectories": false,
            "expand_neighbors": false,
            "reader_profile": "auto",
            "reader_model": "qwen3-thinking-30b",
            "thinking": "off"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_ok.status(), reqwest::StatusCode::OK);
    let body: Value = resp_ok.json().await.unwrap();
    assert_eq!(body["resolved_policy"]["effective_thinking"], json!("off"));
    assert_eq!(body["resolved_policy"]["profile"], json!("standard"));
    assert_eq!(body["resolved_policy"]["min_score_ratio"], json!(0.0));
    assert_eq!(body["resolved_policy"]["final_model_alias"], json!("qwen3-thinking-30b"));
    assert!(body["resolved_policy"]["cache_key_sha256"].as_str().unwrap().len() == 64);

    // Omitted thinking with neutral model -> unknown
    let resp_unk = client
        .post(&url)
        .json(&json!({
            "query": "v06matrix",
            "corpus": "http_p1",
            "include_core_blocks": false,
            "include_vault": false,
            "include_foresight": false,
            "include_scenes": false,
            "include_trajectories": false,
            "expand_neighbors": false,
            "reader_profile": "auto",
            "reader_model": "non-thinking"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_unk.status(), reqwest::StatusCode::OK);
    let body_unk: Value = resp_unk.json().await.unwrap();
    assert_eq!(body_unk["resolved_policy"]["effective_thinking"], json!("unknown"));
    assert_eq!(body_unk["resolved_policy"]["profile"], json!("standard"));

    srv.abort();
}
