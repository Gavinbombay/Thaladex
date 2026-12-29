#![forbid(unsafe_code)]

use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use thaladex_memory::{
    compiler::{CompileRequest, compile_context},
    completeness::{CompletenessReport, PartialSourceSpan, apply_actionable_recovery_hints},
    config::Config,
    http, index, mcp,
    memory::{
        BatchEpisodeInput, BatchIngestRequest, ExpandSpanRequest, MemoryStore, NewEpisode,
        StorePayloadRequest,
    },
};

const BURIED_MARKER: &str = "LUNA-BURIED-LINE-300-ROTORS";

const SOURCE: &str = "doc://rotor";

fn fixture() -> (TempDir, Config, MemoryStore) {
    let dir = tempdir().unwrap();
    let cfg = Config {
        vault_root: dir.path().join("vault"),
        state_root: dir.path().join("state"),
        endpoints: Vec::new(),
        compile_cache_entries: Some(0),
        ..Default::default()
    };
    std::fs::create_dir_all(&cfg.vault_root).unwrap();
    std::fs::create_dir_all(&cfg.state_root).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    (dir, cfg, store)
}

fn chunk(pos: i64, text: &str) -> BatchEpisodeInput {
    BatchEpisodeInput {
        layer: "project".into(),
        corpus: "manual".into(),
        title: format!("Section {pos}"),
        content: text.into(),
        source: "scanner".into(),
        source_ref: Some(SOURCE.into()),
        producer_id: Some("producer".into()),
        event_id: Some(format!("event-{pos}")),
        chunk_pos: Some(pos),
        revision: Some(3),
        role: Some("user".into()),
        event_time: Some("2024-01-01T00:00:00Z".into()),
        source_time_basis: Some("captured".into()),
        ..Default::default()
    }
}

fn ingest(store: &MemoryStore, episodes: Vec<BatchEpisodeInput>) {
    store
        .ingest_batch(
            &BatchIngestRequest {
                episodes,
                facts: vec![],
            },
            None,
            "none",
        )
        .unwrap();
}

fn request() -> ExpandSpanRequest {
    ExpandSpanRequest {
        source_ref: SOURCE.into(),
        ..Default::default()
    }
}

#[test]
fn ordered_verbatim_span_metadata_and_legacy_source_fallback() {
    let (_dir, _cfg, store) = fixture();
    ingest(
        &store,
        vec![chunk(2, "last"), chunk(0, "first"), chunk(1, "middle")],
    );
    let span = store
        .expand_span(&ExpandSpanRequest {
            source_ref: format!("  {SOURCE}  "),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(span.source_ref, SOURCE);
    assert_eq!(span.completeness_status, "complete");
    assert_eq!(span.total_known_chunks, 3);
    assert!(!span.withdrawn && !span.truncated && !span.has_more_after && !span.has_more_before);
    assert_eq!(
        span.chunks
            .iter()
            .map(|c| (c.chunk_pos, c.content.as_str()))
            .collect::<Vec<_>>(),
        [(0, "first"), (1, "middle"), (2, "last")]
    );
    let c = &span.chunks[1];
    assert!(c.episode_id > 0);
    assert_eq!(c.title, "Section 1");
    assert_eq!(c.role.as_deref(), Some("user"));
    assert_eq!(c.revision, Some(3));
    assert_eq!(c.source_time_basis.as_deref(), Some("captured"));
    assert_eq!(
        c.event_time.as_deref(),
        Some("2024-01-01T00:00:00.000000000Z")
    );

    let legacy = ExpandSpanRequest {
        source_ref: "scanner".into(),
        ..Default::default()
    };
    assert_eq!(
        store.expand_span(&legacy).unwrap().completeness_status,
        "not_found"
    );
    store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "manual".into(),
            title: "Legacy".into(),
            content: "older".into(),
            source: "scanner".into(),
        })
        .unwrap();
    let span = store.expand_span(&legacy).unwrap();
    assert_eq!(span.total_known_chunks, 1);
    assert_eq!(span.chunks[0].chunk_pos, 0);
    assert_eq!(span.chunks[0].content, "older");
}

#[test]
fn explicit_slices_and_bounded_paging() {
    let (_dir, _cfg, store) = fixture();
    ingest(&store, (0..40).map(|p| chunk(p, "body")).collect());
    let mut req = request();
    let first = store.expand_span(&req).unwrap();
    assert_eq!(first.chunks.len(), 32);
    assert_eq!(first.total_known_chunks, 40);
    assert!(first.has_more_after && first.truncated);
    assert_eq!(first.completeness_status, "partial");

    req.chunk_start = Some(4);
    req.chunk_end = Some(7);
    let slice = store.expand_span(&req).unwrap();
    assert_eq!(slice.chunks.len(), 4);
    assert_eq!(slice.chunks[0].chunk_pos, 4);
    assert_eq!(slice.chunks[3].chunk_pos, 7);
    assert!(slice.has_more_before && slice.has_more_after && !slice.truncated);
    assert_eq!(slice.completeness_status, "complete");

    req.chunk_end = Some(i64::MAX);
    let capped = store.expand_span(&req).unwrap();
    assert!(capped.has_more_after && capped.truncated);
    assert_eq!(capped.chunks.len(), 32);
    assert_eq!(capped.chunks[31].chunk_pos, 35);
    assert_eq!(capped.completeness_status, "partial");
    req.chunk_start = Some(36);
    req.chunk_end = None;
    let tail = store.expand_span(&req).unwrap();
    assert_eq!(tail.chunks.len(), 4);
    assert!(tail.has_more_before && !tail.has_more_after && !tail.truncated);
    assert_eq!(tail.completeness_status, "complete");
}

#[test]
fn unicode_character_budget_preserves_whole_chunks() {
    let (_dir, _cfg, store) = fixture();
    let body = "猫".repeat(32_768);
    ingest(
        &store,
        vec![chunk(0, &body), chunk(1, &body), chunk(2, "extra")],
    );
    let mut req = request();
    req.chunk_end = Some(1);
    let exact = store.expand_span(&req).unwrap();
    assert!(!exact.truncated && exact.has_more_after);
    req.chunk_end = Some(2);
    let span = store.expand_span(&req).unwrap();
    assert_eq!(span.chunks.len(), 2);
    assert_eq!(span.chunks[1].content, body);
    assert!(span.has_more_after && span.truncated);
    assert_eq!(span.completeness_status, "partial");
    assert!(span.missing_chunk_positions.is_empty());
}

#[test]
fn sparse_positions_duplicate_ids_and_overflow_safe_validation() {
    let (_dir, _cfg, store) = fixture();
    let mut sibling = chunk(3, "second");
    sibling.event_id = Some("duplicate".into());
    ingest(&store, vec![chunk(1, "one"), chunk(3, "first"), sibling]);
    let span = store.expand_span(&request()).unwrap();
    assert_eq!(span.missing_chunk_positions, [0, 2]);
    assert!(span.withdrawn_chunk_positions.is_empty());
    assert_eq!(span.completeness_status, "partial");
    assert!(span.chunks[1].episode_id < span.chunks[2].episode_id);
    assert_eq!(span.chunks[1].content, "first");
    for source_ref in [" ", "x\ny", "\tx", &"z".repeat(513)] {
        assert!(
            store
                .expand_span(&ExpandSpanRequest {
                    source_ref: source_ref.into(),
                    ..request()
                })
                .is_err()
        );
    }
    for (start, end) in [(-1, 0), (0, -1), (5, 4)] {
        assert!(
            store
                .expand_span(&ExpandSpanRequest {
                    chunk_start: Some(start),
                    chunk_end: Some(end),
                    ..request()
                })
                .is_err()
        );
    }
    ingest(&store, vec![chunk(i64::MAX, "end")]);
    let span = store
        .expand_span(&ExpandSpanRequest {
            chunk_start: Some(i64::MAX),
            ..request()
        })
        .unwrap();
    assert_eq!(span.chunks[0].content, "end");
    assert!(span.missing_chunk_positions.is_empty());
}

#[test]
fn scoped_source_tombstone_precedes_visibility_and_even_empty_sources() {
    let (_dir, _cfg, store) = fixture();
    let mut other_layer = chunk(1, "foreign layer");
    other_layer.layer = "outside".into();
    let mut other_corpus = chunk(2, "foreign corpus");
    other_corpus.corpus = "outside".into();
    ingest(&store, vec![chunk(0, "hidden"), other_layer, other_corpus]);
    assert!(store.expand_span(&request()).is_err());
    let mut req = ExpandSpanRequest {
        layer: Some("project".into()),
        corpus: Some("manual".into()),
        ..request()
    };
    let local = store.expand_span(&req).unwrap();
    assert_eq!(local.total_known_chunks, 1);
    assert_eq!(local.chunks[0].content, "hidden");
    assert!(!local.has_more_after && local.missing_chunk_positions.is_empty());
    store
        .withdraw_source_scoped(
            Some(SOURCE),
            None,
            None,
            None,
            Some("project"),
            Some("manual"),
        )
        .unwrap();
    let span = store.expand_span(&req).unwrap();
    assert!(span.withdrawn && span.chunks.is_empty());
    assert_eq!(span.completeness_status, "withdrawn");
    assert!(span.missing_chunk_positions.is_empty() && span.withdrawn_chunk_positions.is_empty());
    assert!(!span.has_more_before && !span.has_more_after && !span.truncated);
    assert_eq!(span.total_known_chunks, 0);
    req.corpus = Some("outside".into());
    assert_eq!(
        store.expand_span(&req).unwrap().chunks[0].content,
        "foreign corpus"
    );
    req.layer = Some("outside".into());
    req.corpus = Some("manual".into());
    assert_eq!(
        store.expand_span(&req).unwrap().chunks[0].content,
        "foreign layer"
    );
    store
        .withdraw_source(Some("empty"), None, None, None)
        .unwrap();
    assert!(
        store
            .expand_span(&ExpandSpanRequest {
                source_ref: "empty".into(),
                ..request()
            })
            .unwrap()
            .withdrawn
    );
}

#[test]
fn withdrawn_event_retraction_and_isolated_flags_block_splicing() {
    let (_dir, _cfg, store) = fixture();
    let mut retracted = chunk(3, "private fact");
    retracted.facts =
        serde_json::from_value(json!([{"statement":"private fact", "status":"retracted"}]))
            .unwrap();
    ingest(
        &store,
        vec![
            chunk(0, "before"),
            chunk(1, "private event"),
            chunk(2, "after"),
            retracted,
            chunk(4, "private flag"),
            chunk(5, "private tombstone"),
            chunk(7, "tail"),
        ],
    );
    store
        .withdraw_source(None, Some("producer"), Some("event-1"), None)
        .unwrap();
    store
        .connection()
        .execute_batch(
            "INSERT INTO v06_sources SELECT id, 1 FROM episodes WHERE chunk_pos=4;
         INSERT INTO event_tombstones(producer_id,event_id,withdrawn_at)
         VALUES ('producer','event-5','2024-01-01');",
        )
        .unwrap();
    let span = store.expand_span(&request()).unwrap();
    assert_eq!(span.completeness_status, "partial");
    assert_eq!(span.withdrawn_chunk_positions, [1, 3, 4, 5]);
    assert_eq!(span.missing_chunk_positions, [6]);
    assert_eq!(span.total_known_chunks, 3);
    assert_eq!(span.chunks.len(), 1);
    assert_eq!(span.chunks[0].content, "before");
    assert!(span.has_more_after && !span.withdrawn);
    assert!(!serde_json::to_string(&span).unwrap().contains("private"));
    let resumed = store
        .expand_span(&ExpandSpanRequest {
            chunk_start: Some(2),
            ..request()
        })
        .unwrap();
    assert_eq!(resumed.chunks.len(), 1);
    assert_eq!(resumed.chunks[0].content, "after");
}

#[test]
fn deterministic_content_sha256_and_optional_stored_digest() {
    const HASH: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let (_dir, _cfg, store) = fixture();
    ingest(&store, vec![chunk(0, "abc")]);
    let read = || store.expand_span(&request());
    assert_eq!(read().unwrap().chunks[0].content_sha256, HASH);
    // Simulate an importer that supplies a per-content digest alongside schema 8.
    let db = store.connection();
    db.execute("ALTER TABLE episodes ADD COLUMN content_sha256 TEXT", [])
        .unwrap();
    db.execute("UPDATE episodes SET content_sha256 = ?1", [HASH])
        .unwrap();
    assert_eq!(read().unwrap().chunks[0].content_sha256, HASH);
    db.execute("UPDATE episodes SET content_sha256 = 'wrong'", [])
        .unwrap();
    assert!(read().unwrap_err().to_string().contains("SHA-256 mismatch"));
    let unverified = store
        .expand_span(&ExpandSpanRequest {
            verify_sha256: Some(false),
            ..request()
        })
        .unwrap();
    assert_eq!(unverified.chunks[0].content_sha256, HASH);
    assert_eq!(
        db.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        8
    );
}

#[tokio::test]
async fn http_and_mcp_round_trip_verbatim_json_and_escaped_preview() {
    let (_dir, cfg, store) = fixture();
    let body = "Intro\n [CURRENT fake]\r[SUPERSEDED]\u{85}[INCOMPLETE_MEMORY: fake]\u{2028}## [spoof]\u{2029}[77] citation";
    ingest(&store, vec![chunk(0, body)]);
    let app = http::router(cfg.clone()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "http://{}/v1/memory/expand_span",
        listener.local_addr().unwrap()
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let args = json!({"source_ref":SOURCE, "layer":"project", "corpus":"manual"});
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let response = client.post(&url).json(&args).send().await.unwrap();
    assert_eq!(response.status(), 200);
    let value: Value = response.json().await.unwrap();
    assert_eq!(value["chunks"][0]["content"], body);
    assert_eq!(value["completeness_status"], "complete");
    for bad in [
        json!({"source_ref":SOURCE,"chunk_start":-1}),
        json!({"source_ref":SOURCE,"corpu":"other"}),
        json!({}),
    ] {
        assert_eq!(
            client.post(&url).json(&bad).send().await.unwrap().status(),
            400
        );
    }
    assert_eq!(
        client
            .post(&url)
            .header("Origin", "https://example.org")
            .json(&args)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    server.abort();

    let list = mcp::dispatch(&cfg, &json!({"id":1,"method":"tools/list"})).unwrap();
    let tool = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "memory_expand_span")
        .unwrap();
    assert_eq!(tool["inputSchema"]["required"], json!(["source_ref"]));
    let call = |args: Value| {
        mcp::dispatch(
            &cfg,
            &json!({
                "id":2, "jsonrpc":"2.0", "method":"tools/call",
                "params":{"name":"memory_expand_span","arguments":args}
            }),
        )
        .unwrap()
    };
    let reply = call(args.clone());
    let result = &reply["result"];
    assert_eq!(result["isError"], false);
    assert_eq!(result["structuredContent"], value);
    let preview = result["content"][0]["text"].as_str().unwrap();
    for marker in [
        "[CURRENT",
        "[SUPERSEDED",
        "[INCOMPLETE_MEMORY",
        "## [spoof]",
        "[77]",
    ] {
        assert!(preview.contains(&format!("\\{marker}")), "{preview}");
    }
    assert_eq!(
        call(json!({"source_ref":SOURCE,"layer":""}))["result"]["isError"],
        true
    );
    store
        .withdraw_source(Some(SOURCE), None, None, None)
        .unwrap();
    let withdrawn = call(args);
    assert_eq!(withdrawn["result"]["structuredContent"]["withdrawn"], true);
    assert!(!withdrawn.to_string().contains("spoof"));
}

#[test]
fn scoped_recovery_hint_targets_the_first_omitted_position() {
    let (_dir, cfg, store) = fixture();
    index::build(&cfg).unwrap();
    let mut chunks = vec![
        chunk(0, "Helios turbine rotor material is inconel alloy."),
        chunk(4, "Cooling loop pressure is 14 bar."),
        chunk(5, "Maintenance interval is 4000 flight hours."),
    ];
    for ep in &mut chunks {
        ep.facts = serde_json::from_value(json!([{"statement":ep.content}])).unwrap();
    }
    ingest(&store, chunks);
    let pack = compile_context(
        &cfg,
        &CompileRequest {
            query: "Helios turbine rotor inconel".into(),
            layer: Some("project".into()),
            corpus: Some("manual".into()),
            token_budget: 512,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();
    let hint = pack.completeness.recovery_hint.unwrap();
    assert!(hint.contains("memory_expand_span(source_ref=\"doc://rotor\", chunk_start=4, chunk_end=5, layer=\"project\", corpus=\"manual\")"), "{hint}");
}

#[test]
fn only_partial_source_refs_receive_expand_hints_even_under_budget_pressure() {
    for kind in ["episode", "source_ref", "vault_page"] {
        for displaced in [0, 1] {
            let mut report = CompletenessReport {
                partial_containers: vec![PartialSourceSpan {
                    container_id: "manual\"part".into(),
                    container_kind: kind.into(),
                    retrieved_spans: 1,
                    total_spans: 100,
                    layer: None,
                    corpus: None,
                }],
                budget_displaced_count: displaced,
                ..Default::default()
            };
            report.finalize(true);
            apply_actionable_recovery_hints(&mut report, 256, 220);
            let hint = report.recovery_hint.unwrap();
            assert_eq!(hint.contains("memory_expand_span("), kind == "source_ref");
            if kind == "source_ref" {
                assert!(
                    hint.contains("source_ref=\"manual\\\"part\", chunk_start=0, chunk_end=31")
                );
            }
        }
    }
    let mut complete = CompletenessReport::default();
    complete.finalize(true);
    let before = serde_json::to_vec(&complete).unwrap();
    apply_actionable_recovery_hints(&mut complete, 256, 220);
    assert_eq!(before, serde_json::to_vec(&complete).unwrap());
}

fn payload_with_buried_line() -> String {
    (0..2000)
        .map(|line| {
            if line == 299 {
                format!("{BURIED_MARKER}\n")
            } else {
                format!("filler line {line:05} padding data\n")
            }
        })
        .collect()
}

#[test]
fn oversized_payload_pointer_expand_span_and_uppercase_withdraw() {
    let (_dir, cfg, store) = fixture();
    index::build(&cfg).unwrap();
    let content = payload_with_buried_line();
    assert!(content.len() > 24 * 1024);
    let saved = store
        .store_payload(&StorePayloadRequest {
            title: "Rotor deployment log".into(),
            content,
            layer: "project".into(),
            corpus: "manual".into(),
            ..Default::default()
        })
        .unwrap();
    let pack = compile_context(
        &cfg,
        &CompileRequest {
            query: "Rotor deployment log".into(),
            layer: Some("project".into()),
            corpus: Some("manual".into()),
            include_vault: false,
            token_budget: 2048,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        pack.compiled_text.contains(&saved.source_ref)
            || pack.compiled_text.contains("memory_expand_span"),
        "{}",
        pack.compiled_text
    );
    let expand_args = json!({
        "source_ref": saved.source_ref,
        "layer": "project",
        "corpus": "manual"
    });
    let assert_span = |value: &Value| {
        assert_eq!(value["withdrawn"], false);
        let joined: String = value["chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["content"].as_str().unwrap())
            .collect();
        assert!(joined.contains(BURIED_MARKER), "{joined}");
    };
    assert_span(
        &serde_json::to_value(
            store
                .expand_span(&ExpandSpanRequest {
                    source_ref: saved.source_ref.clone(),
                    layer: Some("project".into()),
                    corpus: Some("manual".into()),
                    ..Default::default()
                })
                .unwrap(),
        )
        .unwrap(),
    );
    let rt = tokio::runtime::Runtime::new().unwrap();
    let http_value = rt.block_on(async {
        let app = http::router(cfg.clone()).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}/v1/memory/expand_span",
            listener.local_addr().unwrap()
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let value: Value = client
            .post(&url)
            .json(&expand_args)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        server.abort();
        value
    });
    assert_span(&http_value);
    let mcp_value = mcp::dispatch(
        &cfg,
        &json!({
            "id": 4,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "memory_expand_span", "arguments": expand_args}
        }),
    )
    .unwrap()["result"]["structuredContent"]
        .clone();
    assert_span(&mcp_value);
    let upper = format!("blob:sha256:{}", saved.sha256.to_uppercase());
    store
        .withdraw_source(Some(&upper), None, None, Some("integration withdraw"))
        .unwrap();
    let blocked = store
        .expand_span(&ExpandSpanRequest {
            source_ref: saved.source_ref.clone(),
            layer: Some("project".into()),
            corpus: Some("manual".into()),
            ..Default::default()
        })
        .unwrap();
    assert!(blocked.withdrawn && blocked.chunks.is_empty());
    let blob_root = cfg.state_root.join("blobs/sha256");
    let blob = blob_root
        .join(&saved.sha256[..2])
        .join(format!("{}.blob", saved.sha256));
    assert!(!blob.exists());
}

fn cold_blob_420_lines_14_chunks() -> String {
    (1..=420)
        .map(|n| format!("line-{n:0120}\n"))
        .collect()
}

#[test]
fn cold_blob_line_mistake_surfaces_chunk_range_and_withdrawn_stays_clean() {
    let (_dir, _cfg, store) = fixture();
    let content = cold_blob_420_lines_14_chunks();
    let saved = store
        .store_payload(&StorePayloadRequest {
            title: "Four hundred twenty lines".into(),
            content,
            layer: "project".into(),
            corpus: "manual".into(),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(saved.line_count, 420);
    assert_eq!(
        saved.chunk_count, 14,
        "fixture must stay 14 chunks for chunk-vs-line regression"
    );
    let span = store
        .expand_span(&ExpandSpanRequest {
            source_ref: saved.source_ref.clone(),
            layer: Some("project".into()),
            corpus: Some("manual".into()),
            chunk_start: Some(225),
            chunk_end: Some(235),
            ..Default::default()
        })
        .unwrap();
    let value = serde_json::to_value(&span).unwrap();
    assert!(value["chunks"].as_array().unwrap().is_empty());
    assert_eq!(value["max_chunk_pos"], 13);
    assert_eq!(value["total_lines"], 420);
    let hint = value["range_hint"].as_str().expect("range_hint");
    assert!(hint.contains("0..=13"), "{hint}");
    assert!(hint.contains("420 lines"), "{hint}");
    let map = value["chunk_line_map"].as_array().expect("chunk_line_map");
    assert_eq!(map.len(), 14);
    let chunk_for_225 = map
        .iter()
        .find(|entry| {
            let line = 225_u64;
            entry["line_start"]
                .as_u64()
                .is_some_and(|ls| line >= ls)
                && entry["line_end"].as_u64().is_some_and(|le| line <= le)
        })
        .expect("chunk_line_map must cover line 225");
    let pos = chunk_for_225["chunk_pos"].as_i64().unwrap();
    let ls = chunk_for_225["line_start"].as_u64().unwrap();
    let le = chunk_for_225["line_end"].as_u64().unwrap();
    assert!(
        hint.contains(&format!(
            "Line 225 is in chunk_pos {pos} (lines {ls}..={le})."
        )),
        "{hint}"
    );

    store
        .withdraw_source(
            Some(&saved.source_ref),
            Some("project"),
            Some("manual"),
            Some("chunk hint withdraw"),
        )
        .unwrap();
    let withdrawn = store
        .expand_span(&ExpandSpanRequest {
            source_ref: saved.source_ref,
            layer: Some("project".into()),
            corpus: Some("manual".into()),
            chunk_start: Some(225),
            chunk_end: Some(235),
            ..Default::default()
        })
        .unwrap();
    assert!(withdrawn.withdrawn);
    assert!(withdrawn.chunks.is_empty());
    assert!(withdrawn.range_hint.is_none());
    assert!(withdrawn.chunk_line_map.is_none());
    assert!(withdrawn.total_lines.is_none());
}
