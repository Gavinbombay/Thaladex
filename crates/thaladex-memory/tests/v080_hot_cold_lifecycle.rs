#![forbid(unsafe_code)]

use tempfile::tempdir;
use thaladex_memory::{
    lifecycle::{classify_fact_lifecycle, hot_span_cache_configure_for_tests, hot_span_cache_stats},
    memory::{
        self, BatchEpisodeInput, BatchIngestRequest, ExpandSpanRequest, MemoryStore, NewEpisode,
        SpanLifecycle, clear_hot_span_cache,
    },
};

const SOURCE: &str = "doc://hot-cold-span";
const AS_OF: &str = "2026-06-01T12:00:00Z";

fn setup_store() -> (
    std::sync::MutexGuard<'static, ()>,
    tempfile::TempDir,
    MemoryStore,
) {
    let serial = memory::hot_span_cache_serial_guard();
    let dir = tempdir().unwrap();
    let state = dir.path().join("state");
    std::fs::create_dir_all(&state).unwrap();
    clear_hot_span_cache();
    let store = MemoryStore::open(&state).unwrap();
    (serial, dir, store)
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

fn expand_req() -> ExpandSpanRequest {
    ExpandSpanRequest {
        source_ref: SOURCE.into(),
        layer: Some("project".into()),
        corpus: Some("manual".into()),
        ..Default::default()
    }
}

#[test]
fn classify_fact_lifecycle_distinguishes_four_states_and_withdrawn_wins() {
    let _serial = memory::hot_span_cache_serial_guard();
    assert_eq!(
        classify_fact_lifecycle("active", None, None, false, AS_OF),
        SpanLifecycle::Active
    );
    assert_eq!(
        classify_fact_lifecycle("superseded", None, Some(42), false, AS_OF),
        SpanLifecycle::SupersededHistorical
    );
    assert_eq!(
        classify_fact_lifecycle("active", Some("2026-01-01T00:00:00Z"), None, false, AS_OF),
        SpanLifecycle::Obsolete
    );
    assert_eq!(
        classify_fact_lifecycle("retracted", None, None, false, AS_OF),
        SpanLifecycle::Withdrawn
    );
    assert_eq!(
        classify_fact_lifecycle("superseded", None, Some(1), true, AS_OF),
        SpanLifecycle::Withdrawn
    );
    assert_eq!(
        classify_fact_lifecycle("active", Some("2030-01-01T00:00:00Z"), Some(9), true, AS_OF),
        SpanLifecycle::Withdrawn
    );
}

#[test]
fn hot_span_cache_hit_miss_and_lru_bounds() {
    let (_serial, _dir, store) = setup_store();
    hot_span_cache_configure_for_tests(2, memory::DEFAULT_HOT_SPAN_MAX_BYTES);
    let episodes: Vec<BatchEpisodeInput> = (0..3)
        .map(|idx| BatchEpisodeInput {
            source_ref: Some(format!("doc://evict-{idx}")),
            content: format!("payload-{idx}-{}", "x".repeat(32)),
            chunk_pos: Some(0),
            layer: "project".into(),
            corpus: "manual".into(),
            title: "t".into(),
            source: "s".into(),
            producer_id: Some("producer".into()),
            event_id: Some(format!("evict-{idx}")),
            ..Default::default()
        })
        .collect();
    ingest(&store, episodes);
    for idx in 0..3 {
        let req = ExpandSpanRequest {
            source_ref: format!("doc://evict-{idx}"),
            layer: Some("project".into()),
            corpus: Some("manual".into()),
            ..Default::default()
        };
        store.expand_span(&req).unwrap();
    }
    let stats = hot_span_cache_stats();
    assert!(stats.entries <= 2, "entries={}", stats.entries);
    assert!(stats.evictions >= 1, "evictions={}", stats.evictions);
    let probe = ExpandSpanRequest {
        source_ref: "doc://evict-0".into(),
        layer: Some("project".into()),
        corpus: Some("manual".into()),
        ..Default::default()
    };
    let before = hot_span_cache_stats();
    store.expand_span(&probe).unwrap();
    let after = hot_span_cache_stats();
    assert!(
        after.misses > before.misses,
        "evicted key should miss: before={before:?} after={after:?}"
    );
}

#[test]
fn hot_span_cache_invalidates_on_store_gen_bump() {
    let (_serial, _dir, store) = setup_store();
    hot_span_cache_configure_for_tests(64, memory::DEFAULT_HOT_SPAN_MAX_BYTES);
    ingest(&store, vec![chunk(0, "warm me"), chunk(1, "and me")]);
    let req = expand_req();
    store.expand_span(&req).unwrap();
    let warm = hot_span_cache_stats();
    assert_eq!(warm.entries, 1);
    store.expand_span(&req).unwrap();
    let hit = hot_span_cache_stats();
    assert!(hit.hits > warm.hits, "{hit:?}");
    store
        .add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "manual".into(),
            title: "bump gen".into(),
            content: "unrelated write".into(),
            source: "noise".into(),
        })
        .unwrap();
    store.expand_span(&req).unwrap();
    let after = hot_span_cache_stats();
    assert!(after.invalidations >= 1, "{after:?}");
    assert!(after.misses > hit.misses, "{after:?}");
}

#[test]
fn hot_span_cache_invalidates_on_tombstone_count_bump() {
    let (_serial, _dir, store) = setup_store();
    hot_span_cache_configure_for_tests(64, memory::DEFAULT_HOT_SPAN_MAX_BYTES);
    ingest(&store, vec![chunk(0, "tombstone probe")]);
    let req = expand_req();
    store.expand_span(&req).unwrap();
    store.expand_span(&req).unwrap();
    let before = hot_span_cache_stats();
    store
        .withdraw_source(Some("doc://other"), None, None, Some("scoped"))
        .unwrap();
    store.expand_span(&req).unwrap();
    let after = hot_span_cache_stats();
    assert!(after.invalidations > before.invalidations, "{before:?} -> {after:?}");
}

#[test]
fn expand_span_hot_hit_then_withdraw_clears_cache_without_leak() {
    let (_serial, _dir, store) = setup_store();
    hot_span_cache_configure_for_tests(64, memory::DEFAULT_HOT_SPAN_MAX_BYTES);
    ingest(
        &store,
        vec![
            chunk(0, "SECRET_HOT_CACHE_LINE"),
            chunk(1, "SECOND_LINE"),
        ],
    );
    let req = expand_req();
    let first = store.expand_span(&req).unwrap();
    assert_eq!(first.completeness_status, "complete");
    assert!(first.chunks[0].content.contains("SECRET_HOT_CACHE_LINE"));
    store.expand_span(&req).unwrap();
    let warmed = hot_span_cache_stats();
    assert!(warmed.hits >= 1, "{warmed:?}");
    store
        .withdraw_source(Some(SOURCE), None, None, Some("integration withdraw"))
        .unwrap();
    let withdrawn = store.expand_span(&req).unwrap();
    assert!(withdrawn.withdrawn);
    assert_eq!(withdrawn.completeness_status, "withdrawn");
    assert!(withdrawn.chunks.is_empty());
    store.expand_span(&req).unwrap();
    let fin = hot_span_cache_stats();
    assert_eq!(fin.entries, 0, "{fin:?}");
    assert!(
        !store
            .expand_span(&req)
            .unwrap()
            .chunks
            .iter()
            .any(|c| c.content.contains("SECRET_HOT_CACHE_LINE"))
    );
}

#[test]
fn expand_span_never_caches_withdrawn_partial_or_not_found() {
    let (_serial, _dir, store) = setup_store();
    hot_span_cache_configure_for_tests(64, memory::DEFAULT_HOT_SPAN_MAX_BYTES);
    let missing = ExpandSpanRequest {
        source_ref: "doc://missing".into(),
        layer: Some("project".into()),
        corpus: Some("manual".into()),
        ..Default::default()
    };
    let nf = store.expand_span(&missing).unwrap();
    assert_eq!(nf.completeness_status, "not_found");
    assert_eq!(hot_span_cache_stats().entries, 0);

    ingest(
        &store,
        vec![chunk(0, "only chunk zero"), chunk(2, "skip chunk one")],
    );
    let partial = ExpandSpanRequest {
        source_ref: SOURCE.into(),
        layer: Some("project".into()),
        corpus: Some("manual".into()),
        chunk_start: Some(0),
        chunk_end: Some(2),
        ..Default::default()
    };
    let p = store.expand_span(&partial).unwrap();
    assert_eq!(p.completeness_status, "partial");
    assert_eq!(hot_span_cache_stats().entries, 0);

    store
        .withdraw_source(Some(SOURCE), None, None, None)
        .unwrap();
    let wd = store.expand_span(&partial).unwrap();
    assert!(wd.withdrawn);
    assert_eq!(hot_span_cache_stats().entries, 0);
}