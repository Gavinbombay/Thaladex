use std::fs;
use std::path::Path;

use rusqlite::Connection;
use tempfile::tempdir;
use thaladex_memory::lifecycle::{
    clear_hot_span_cache, hot_span_cache_configure_for_tests, hot_span_cache_serial_guard,
};
use thaladex_memory::{
    compiler::{CompileRequest, compile_context},
    config::Config,
    index,
    memory::{ExpandSpanRequest, MemoryStore, StorePayloadRequest},
};

fn test_config(root: &Path) -> Config {
    let vault = root.join("vault");
    let state = root.join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        compile_cache_entries: Some(0),
        ..Default::default()
    }
}

fn cold_marker_content(marker: &str) -> String {
    (1..=80)
        .map(|n| format!("{marker}-line-{n:04} token-c8-l2\n"))
        .collect()
}

#[test]
fn hot_span_cache_does_not_leak_across_distinct_store_roots() {
    let _serial = hot_span_cache_serial_guard();
    clear_hot_span_cache();
    hot_span_cache_configure_for_tests(64, thaladex_memory::memory::DEFAULT_HOT_SPAN_MAX_BYTES);

    let dir_a = tempdir().unwrap();
    let dir_b = tempdir().unwrap();
    let cfg_a = test_config(dir_a.path());
    let cfg_b = test_config(dir_b.path());
    index::build(&cfg_a).unwrap();
    index::build(&cfg_b).unwrap();
    let store_a = MemoryStore::open(&cfg_a.state_root).unwrap();
    let store_b = MemoryStore::open(&cfg_b.state_root).unwrap();

    let saved_a = store_a
        .store_payload(&StorePayloadRequest {
            title: "Store A cold".into(),
            content: cold_marker_content("store-a-c8"),
            layer: "project".into(),
            corpus: "manual".into(),
            ..Default::default()
        })
        .unwrap();
    let _saved_b = store_b
        .store_payload(&StorePayloadRequest {
            title: "Store B cold".into(),
            content: cold_marker_content("store-b-c8"),
            layer: "project".into(),
            corpus: "manual".into(),
            ..Default::default()
        })
        .unwrap();

    let req_a = ExpandSpanRequest {
        source_ref: saved_a.source_ref.clone(),
        layer: Some("project".into()),
        corpus: Some("manual".into()),
        chunk_start: Some(0),
        chunk_end: Some(0),
        ..Default::default()
    };
    let warm = store_a.expand_span(&req_a).unwrap();
    assert!(!warm.chunks.is_empty());
    assert!(warm.chunks[0].content.contains("store-a-c8"));

    let hit_b = store_b
        .expand_span(&ExpandSpanRequest {
            source_ref: saved_a.source_ref.clone(),
            layer: Some("project".into()),
            corpus: Some("manual".into()),
            chunk_start: Some(0),
            chunk_end: Some(0),
            ..Default::default()
        })
        .unwrap();
    assert!(
        hit_b.completeness_status == "not_found"
            || hit_b.chunks.is_empty()
            || hit_b.withdrawn,
        "other store root must not reuse hot cache payload from store A"
    );
}

#[test]
fn oob_payload_withdrawn_hidden_from_compile_and_partials() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let saved = store
        .store_payload(&StorePayloadRequest {
            title: "OOB withdraw probe".into(),
            content: cold_marker_content("oob-withdraw-c8"),
            layer: "project".into(),
            corpus: "manual".into(),
            ..Default::default()
        })
        .unwrap();

    let conn = Connection::open(MemoryStore::db_path(&cfg.state_root)).unwrap();
    conn.execute(
        "UPDATE payload_blobs SET withdrawn = 1 WHERE source_ref = ?1",
        [&saved.source_ref],
    )
    .unwrap();
    drop(conn);

    let pack = compile_context(
        &cfg,
        &CompileRequest {
            query: "oob-withdraw-c8 token-c8-l2".into(),
            layer: Some("project".into()),
            corpus: Some("manual".into()),
            token_budget: 2048,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(!pack.compiled_text.contains(&saved.source_ref));
    assert!(!pack.compiled_text.contains("chunks"));
    assert!(
        pack.completeness
            .partial_containers
            .iter()
            .all(|p| p.container_id != saved.source_ref)
    );
}

#[test]
fn oob_source_ref_tombstone_hidden_from_compile_and_partials() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let saved = store
        .store_payload(&StorePayloadRequest {
            title: "Tombstone probe".into(),
            content: cold_marker_content("oob-tomb-c8"),
            layer: "project".into(),
            corpus: "manual".into(),
            ..Default::default()
        })
        .unwrap();

    let conn = Connection::open(MemoryStore::db_path(&cfg.state_root)).unwrap();
    conn.execute(
        "INSERT INTO source_ref_tombstones(source_ref, scope_layer, scope_corpus, reason, withdrawn_at)
         VALUES (?1, '', '', 'c8-test', '2026-01-01T00:00:00Z')",
        [&saved.source_ref],
    )
    .unwrap();
    drop(conn);

    let pack = compile_context(
        &cfg,
        &CompileRequest {
            query: "oob-tomb-c8 token-c8-l2".into(),
            layer: Some("project".into()),
            corpus: Some("manual".into()),
            token_budget: 2048,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(!pack.compiled_text.contains(&saved.source_ref));
    assert!(
        pack.completeness
            .partial_containers
            .iter()
            .all(|p| p.container_id != saved.source_ref)
    );
}

#[test]
fn unscoped_compile_keeps_distinct_corpus_cold_partials() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let content = cold_marker_content("shared-sha-c8");
    let manual = store
        .store_payload(&StorePayloadRequest {
            title: "Manual corpus cold".into(),
            content: content.clone(),
            layer: "project".into(),
            corpus: "manual".into(),
            ..Default::default()
        })
        .unwrap();
    let other = store
        .store_payload(&StorePayloadRequest {
            title: "Other corpus cold".into(),
            content,
            layer: "project".into(),
            corpus: "other".into(),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(manual.source_ref, other.source_ref);

    let pack = compile_context(
        &cfg,
        &CompileRequest {
            query: "shared-sha-c8 token-c8-l2".into(),
            token_budget: 4096,
            include_vault: false,
            ..Default::default()
        },
    )
    .unwrap();

    let matching: Vec<_> = pack
        .completeness
        .partial_containers
        .iter()
        .filter(|p| p.container_id == manual.source_ref && p.container_kind == "source_ref")
        .collect();
    assert_eq!(
        matching.len(),
        2,
        "identical SHA in manual and other corpora must not collapse: {:?}",
        pack.completeness.partial_containers
    );
    let corpora: std::collections::HashSet<_> = matching
        .iter()
        .filter_map(|p| p.corpus.as_deref())
        .collect();
    assert!(corpora.contains("manual"));
    assert!(corpora.contains("other"));
}