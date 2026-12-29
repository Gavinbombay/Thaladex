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
    memory::{
        BatchEpisodeInput, BatchIngestRequest, ExpandSpanRequest, MemoryStore,
        StorePayloadRequest,
    },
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

const HOT_SPAN_SOURCE: &str = "doc://c8-l2-hot-span-isolation";

fn ingest_episode_span(store: &MemoryStore, marker: &str) {
    store
        .ingest_batch(
            &BatchIngestRequest {
                episodes: vec![BatchEpisodeInput {
                    layer: "project".into(),
                    corpus: "manual".into(),
                    title: "probe".into(),
                    content: cold_marker_content(marker),
                    source: "c8-test".into(),
                    source_ref: Some(HOT_SPAN_SOURCE.into()),
                    producer_id: Some("producer".into()),
                    event_id: Some(format!("evt-{marker}")),
                    chunk_pos: Some(0),
                    ..Default::default()
                }],
                facts: vec![],
            },
            None,
            "none",
        )
        .unwrap();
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

    ingest_episode_span(&store_a, "store-a-c8");
    ingest_episode_span(&store_b, "store-b-c8");

    let req = ExpandSpanRequest {
        source_ref: HOT_SPAN_SOURCE.into(),
        layer: Some("project".into()),
        corpus: Some("manual".into()),
        chunk_start: Some(0),
        chunk_end: Some(0),
        ..Default::default()
    };
    let warm = store_a.expand_span(&req).unwrap();
    assert!(!warm.chunks.is_empty());
    assert!(warm.chunks[0].content.contains("store-a-c8"));
    assert_eq!(thaladex_memory::lifecycle::hot_span_cache_stats().entries, 1);

    let hit_b = store_b.expand_span(&req).unwrap();
    assert!(
        hit_b.chunks.iter().any(|c| c.content.contains("store-b-c8")),
        "store B must read its own SQLite rows, not store A hot cache: {:?}",
        hit_b.chunks.first().map(|c| &c.content)
    );
    assert!(
        !hit_b.chunks.iter().any(|c| c.content.contains("store-a-c8")),
        "other store root must not reuse hot cache payload from store A"
    );
}

#[test]
fn hot_span_cache_bypasses_when_db_file_replaced_on_disk() {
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
    ingest_episode_span(&store_a, "replace-alpha-c8");
    ingest_episode_span(&store_b, "replace-beta-c8");

    let req = ExpandSpanRequest {
        source_ref: HOT_SPAN_SOURCE.into(),
        layer: Some("project".into()),
        corpus: Some("manual".into()),
        chunk_start: Some(0),
        chunk_end: Some(0),
        ..Default::default()
    };
    store_a.expand_span(&req).unwrap();
    store_a.expand_span(&req).unwrap();
    let warm_stats = thaladex_memory::lifecycle::hot_span_cache_stats();
    assert!(warm_stats.hits >= 1, "expected hot cache hit before replacement: {warm_stats:?}");

    MemoryStore::close_and_checkpoint_pool(&cfg_a.state_root).unwrap();
    MemoryStore::close_and_checkpoint_pool(&cfg_b.state_root).unwrap();
    let db_a = MemoryStore::db_path(&cfg_a.state_root);
    let db_b = MemoryStore::db_path(&cfg_b.state_root);
    let tmp_copy = cfg_a.state_root.join("restored.sqlite");
    fs::copy(&db_b, &tmp_copy).unwrap();
    let _ = fs::remove_file(cfg_a.state_root.join("memory_layers.sqlite-wal"));
    let _ = fs::remove_file(cfg_a.state_root.join("memory_layers.sqlite-shm"));
    fs::rename(&tmp_copy, &db_a).unwrap();

    let store_reopened = MemoryStore::open(&cfg_a.state_root).unwrap();
    let after = store_reopened.expand_span(&req).unwrap();
    assert!(
        after.chunks.iter().any(|c| c.content.contains("replace-beta-c8")),
        "replaced database file must be read from disk, got: {:?}",
        after.chunks.first().map(|c| &c.content)
    );
    assert!(
        !after.chunks.iter().any(|c| c.content.contains("replace-alpha-c8")),
        "hot span cache must not return payload from pre-replacement inode"
    );
}

#[cfg(not(unix))]
#[test]
fn hot_span_cache_disabled_when_db_identity_not_live() {
    let _serial = hot_span_cache_serial_guard();
    clear_hot_span_cache();
    hot_span_cache_configure_for_tests(64, thaladex_memory::memory::DEFAULT_HOT_SPAN_MAX_BYTES);

    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    index::build(&cfg).unwrap();
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    assert!(
        !store.db_file_identity().is_live(),
        "non-Unix fallback identity must be non-live for this harness"
    );
    ingest_episode_span(&store, "non-unix-c8");
    let req = ExpandSpanRequest {
        source_ref: HOT_SPAN_SOURCE.into(),
        layer: Some("project".into()),
        corpus: Some("manual".into()),
        chunk_start: Some(0),
        chunk_end: Some(0),
        ..Default::default()
    };
    store.expand_span(&req).unwrap();
    store.expand_span(&req).unwrap();
    let stats = thaladex_memory::lifecycle::hot_span_cache_stats();
    assert_eq!(
        stats.entries, 0,
        "non-live identity must never populate process-global hot span cache: {stats:?}"
    );
    assert_eq!(stats.hits, 0, "non-live identity must not hit hot span cache: {stats:?}");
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