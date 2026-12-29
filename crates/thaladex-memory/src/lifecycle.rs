//! HorizonKV-inspired span lifecycle states and bounded hot span payload cache.

#![forbid(unsafe_code)]

use crate::{
    memory::{ExpandSpanRequest, ExpandSpanResult},
    prefix_cache::scope_live_tombstone_count,
};
use anyhow::Result;
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

pub const DEFAULT_HOT_SPAN_MAX_ENTRIES: usize = 64;
pub const DEFAULT_HOT_SPAN_MAX_BYTES: usize = 2 * 1024 * 1024;

/// Fine-grained knowledge span lifecycle (distinct from compile-time eligibility probes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanLifecycle {
    /// Current valid knowledge: eligible for hot cache and default retrieval.
    Active,
    /// Replaced by a newer version: retained for historical `as_of` / audit, not default retrieval.
    SupersededHistorical,
    /// Interval ended via `valid_until` or stale temporal window (not withdrawal).
    Obsolete,
    /// Tombstoned or retracted: excluded from hot cache and default retrieval.
    Withdrawn,
}

/// Classify a fact row's lifecycle at `as_of_rfc3339`. `Withdrawn` wins over all other states.
pub fn classify_fact_lifecycle(
    status: &str,
    valid_until: Option<&str>,
    superseded_by: Option<i64>,
    is_source_tombstoned: bool,
    as_of_rfc3339: &str,
) -> SpanLifecycle {
    if is_source_tombstoned || status == "retracted" {
        return SpanLifecycle::Withdrawn;
    }
    if status == "superseded" || superseded_by.is_some() {
        return SpanLifecycle::SupersededHistorical;
    }
    if valid_until.is_some_and(|vu| vu <= as_of_rfc3339) {
        return SpanLifecycle::Obsolete;
    }
    if status == "active" {
        return SpanLifecycle::Active;
    }
    SpanLifecycle::Obsolete
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HotSpanCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub invalidations: u64,
    pub evictions: u64,
    pub entries: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct SpanCacheKey {
    pub db_identity: crate::memory::DbFileIdentity,
    pub source_ref: String,
    pub layer: String,
    pub corpus: String,
    pub chunk_start: i64,
    pub chunk_end: i64,
}

impl SpanCacheKey {
    pub fn from_request(
        store: &crate::memory::MemoryStore,
        req: &ExpandSpanRequest,
        chunk_start: i64,
        chunk_end: i64,
    ) -> Self {
        Self {
            db_identity: store.db_file_identity(),
            source_ref: req.source_ref.trim().to_owned(),
            layer: req.layer.clone().unwrap_or_default(),
            corpus: req.corpus.clone().unwrap_or_default(),
            chunk_start,
            chunk_end,
        }
    }
}

struct HotSpanCacheEntry {
    result: ExpandSpanResult,
    payload_bytes: usize,
    last_used: u64,
    store_gen: i64,
    tombstone_count: i64,
}

#[derive(Default)]
struct HotSpanCacheInner {
    clock: u64,
    entries: HashMap<SpanCacheKey, HotSpanCacheEntry>,
    total_bytes: usize,
    hits: u64,
    misses: u64,
    invalidations: u64,
    evictions: u64,
    max_entries: usize,
    max_bytes: usize,
}

impl HotSpanCacheInner {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            ..Self::default()
        }
    }

    fn stats(&self) -> HotSpanCacheStats {
        HotSpanCacheStats {
            hits: self.hits,
            misses: self.misses,
            invalidations: self.invalidations,
            evictions: self.evictions,
            entries: self.entries.len(),
            bytes: self.total_bytes,
        }
    }

    fn remove_key(&mut self, key: &SpanCacheKey) {
        if let Some(entry) = self.entries.remove(key) {
            self.total_bytes = self.total_bytes.saturating_sub(entry.payload_bytes);
        }
    }

    fn invalidate_stale_generation(&mut self, store_gen: i64, tombstone_count: i64) {
        let stale: Vec<SpanCacheKey> = self
            .entries
            .iter()
            .filter(|(_, e)| e.store_gen != store_gen || e.tombstone_count != tombstone_count)
            .map(|(k, _)| k.clone())
            .collect();
        for key in stale {
            self.remove_key(&key);
            self.invalidations = self.invalidations.saturating_add(1);
        }
    }

    fn try_get(
        &mut self,
        key: &SpanCacheKey,
        store_gen: i64,
        tombstone_count: i64,
    ) -> Option<ExpandSpanResult> {
        if !key.db_identity.is_live() {
            return None;
        }
        let entry = self.entries.get(key)?;
        if entry.store_gen != store_gen || entry.tombstone_count != tombstone_count {
            self.invalidations = self.invalidations.saturating_add(1);
            self.remove_key(key);
            return None;
        }
        let next_clock = self.clock.saturating_add(1);
        self.clock = next_clock;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.last_used = next_clock;
        }
        self.hits = self.hits.saturating_add(1);
        Some(self.entries.get(key)?.result.clone())
    }

    fn insert(
        &mut self,
        key: SpanCacheKey,
        result: ExpandSpanResult,
        store_gen: i64,
        tombstone_count: i64,
    ) {
        if !key.db_identity.is_live() {
            return;
        }
        if !span_result_cacheable(&result) {
            return;
        }
        let payload_bytes = span_payload_bytes(&result);
        if payload_bytes > self.max_bytes {
            return;
        }
        if let Some(existing) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(existing.payload_bytes);
        }
        let next_clock = self.clock.saturating_add(1);
        self.clock = next_clock;
        self.entries.insert(
            key.clone(),
            HotSpanCacheEntry {
                result,
                payload_bytes,
                last_used: next_clock,
                store_gen,
                tombstone_count,
            },
        );
        self.total_bytes = self.total_bytes.saturating_add(payload_bytes);
        self.evict_to_bounds();
    }

    fn evict_to_bounds(&mut self) {
        while self.entries.len() > self.max_entries
            || self.total_bytes > self.max_bytes
        {
            let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.remove_key(&oldest_key);
            self.evictions = self.evictions.saturating_add(1);
        }
    }
}

fn span_result_cacheable(result: &ExpandSpanResult) -> bool {
    !result.withdrawn && result.completeness_status == "complete"
}

pub fn span_payload_bytes(result: &ExpandSpanResult) -> usize {
    let mut bytes = result.source_ref.len() + result.completeness_status.len();
    for chunk in &result.chunks {
        bytes = bytes
            .saturating_add(chunk.title.len())
            .saturating_add(chunk.content.len())
            .saturating_add(chunk.content_sha256.len())
            .saturating_add(chunk.event_time.as_deref().map(str::len).unwrap_or(0))
            .saturating_add(chunk.source_time_basis.as_deref().map(str::len).unwrap_or(0))
            .saturating_add(chunk.role.as_deref().map(str::len).unwrap_or(0));
    }
    bytes
        .saturating_add(result.missing_chunk_positions.len() * 8)
        .saturating_add(result.withdrawn_chunk_positions.len() * 8)
}

static HOT_SPAN_SERIAL: OnceLock<Mutex<()>> = OnceLock::new();

/// Serialize integration tests that reconfigure the process-global hot span cache.
pub fn hot_span_cache_serial_guard() -> std::sync::MutexGuard<'static, ()> {
    HOT_SPAN_SERIAL
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn hot_span_cache_mutex() -> &'static Mutex<HotSpanCacheInner> {
    static CACHE: OnceLock<Mutex<HotSpanCacheInner>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(HotSpanCacheInner::new(
            DEFAULT_HOT_SPAN_MAX_ENTRIES,
            DEFAULT_HOT_SPAN_MAX_BYTES,
        ))
    })
}

pub fn hot_span_cache_stats() -> HotSpanCacheStats {
    hot_span_cache_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .stats()
}

pub(crate) fn hot_span_remove_for_request(
    store: &crate::memory::MemoryStore,
    req: &ExpandSpanRequest,
    chunk_start: i64,
    chunk_end: i64,
) {
    let key = SpanCacheKey::from_request(store, req, chunk_start, chunk_end);
    let mut guard = hot_span_cache_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.remove_key(&key);
}

pub fn clear_hot_span_cache() {
    let mut guard = hot_span_cache_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.entries.clear();
    guard.total_bytes = 0;
}

/// Test-only: install tighter bounds for eviction coverage.
pub fn hot_span_cache_configure_for_tests(max_entries: usize, max_bytes: usize) {
    let mut guard = hot_span_cache_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.max_entries = max_entries;
    guard.max_bytes = max_bytes;
    guard.entries.clear();
    guard.total_bytes = 0;
    guard.hits = 0;
    guard.misses = 0;
    guard.invalidations = 0;
    guard.evictions = 0;
}

pub(crate) fn try_hot_span_cache_hit(
    store: &crate::memory::MemoryStore,
    req: &ExpandSpanRequest,
    chunk_start: i64,
    chunk_end: i64,
    store_gen: i64,
    tombstone_count: i64,
) -> Result<Option<ExpandSpanResult>> {
    if store.is_source_ref_tombstoned(
        req.source_ref.trim(),
        req.layer.as_deref(),
        req.corpus.as_deref(),
    )? {
        let key = SpanCacheKey::from_request(store, req, chunk_start, chunk_end);
        let mut guard = hot_span_cache_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove_key(&key);
        guard.misses = guard.misses.saturating_add(1);
        return Ok(None);
    }
    let key = SpanCacheKey::from_request(store, req, chunk_start, chunk_end);
    if !key.db_identity.is_live() {
        return Ok(None);
    }
    let mut guard = hot_span_cache_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.invalidate_stale_generation(store_gen, tombstone_count);
    if let Some(hit) = guard.try_get(&key, store_gen, tombstone_count) {
        return Ok(Some(hit));
    }
    guard.misses = guard.misses.saturating_add(1);
    Ok(None)
}

pub(crate) fn store_hot_span_cache(
    store: &crate::memory::MemoryStore,
    req: &ExpandSpanRequest,
    chunk_start: i64,
    chunk_end: i64,
    store_gen: i64,
    tombstone_count: i64,
    result: &ExpandSpanResult,
) {
    if !span_result_cacheable(result) {
        return;
    }
    let key = SpanCacheKey::from_request(store, req, chunk_start, chunk_end);
    if !key.db_identity.is_live() {
        return;
    }
    let mut guard = hot_span_cache_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.insert(key, result.clone(), store_gen, tombstone_count);
}

pub(crate) fn hot_span_snapshot_for_request(
    store: &crate::memory::MemoryStore,
    layer: Option<&str>,
    corpus: Option<&str>,
) -> Result<(i64, i64)> {
    let store_gen = store.store_gen()?;
    let tombstone_count = scope_live_tombstone_count(store, layer, corpus)?;
    Ok((store_gen, tombstone_count))
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::memory::ExpandedChunk;

    #[test]
    fn hot_span_cache_rejects_non_live_db_identity() {
        let mut inner = HotSpanCacheInner::new(64, DEFAULT_HOT_SPAN_MAX_BYTES);
        let key = SpanCacheKey {
            db_identity: crate::memory::DbFileIdentity::default(),
            source_ref: "doc://c8-non-live".into(),
            layer: "project".into(),
            corpus: "manual".into(),
            chunk_start: 0,
            chunk_end: 0,
        };
        let result = ExpandSpanResult {
            source_ref: key.source_ref.clone(),
            completeness_status: "complete".into(),
            chunks: vec![ExpandedChunk {
                episode_id: 1,
                chunk_pos: 0,
                title: "t".into(),
                content: "non-live-probe".into(),
                content_sha256: "00".into(),
                event_time: None,
                source_time_basis: None,
                role: None,
                revision: None,
            }],
            ..Default::default()
        };
        inner.insert(key.clone(), result, 1, 0);
        assert_eq!(inner.entries.len(), 0, "non-live identity must not be inserted");
        assert!(
            inner.try_get(&key, 1, 0).is_none(),
            "non-live identity must not be returned from cache"
        );
    }

    #[test]
    fn hot_span_cache_isolates_live_identities_on_get() {
        let mut inner = HotSpanCacheInner::new(64, DEFAULT_HOT_SPAN_MAX_BYTES);
        let key_a = SpanCacheKey {
            db_identity: crate::memory::DbFileIdentity { dev: 1, ino: 42 },
            source_ref: "blob:sha256:aa".into(),
            layer: "project".into(),
            corpus: "manual".into(),
            chunk_start: 0,
            chunk_end: 0,
        };
        let key_b = SpanCacheKey {
            db_identity: crate::memory::DbFileIdentity { dev: 2, ino: 42 },
            ..key_a.clone()
        };
        let result_a = ExpandSpanResult {
            source_ref: key_a.source_ref.clone(),
            completeness_status: "complete".into(),
            chunks: vec![ExpandedChunk {
                episode_id: 1,
                chunk_pos: 0,
                title: "a".into(),
                content: "store-a-body".into(),
                content_sha256: "aa".into(),
                event_time: None,
                source_time_basis: None,
                role: None,
                revision: None,
            }],
            ..Default::default()
        };
        inner.insert(key_a.clone(), result_a, 1, 0);
        assert!(
            inner.try_get(&key_b, 1, 0).is_none(),
            "distinct live device ids must not share cached spans"
        );
        let hit = inner.try_get(&key_a, 1, 0).expect("original key should hit");
        assert!(hit.chunks[0].content.contains("store-a-body"));
    }

    #[test]
    fn span_cache_key_separates_same_inode_across_devices() {
        let mut map = std::collections::HashMap::new();
        let base = SpanCacheKey {
            db_identity: crate::memory::DbFileIdentity { dev: 1, ino: 42 },
            source_ref: "blob:sha256:aa".into(),
            layer: "project".into(),
            corpus: "manual".into(),
            chunk_start: 0,
            chunk_end: 0,
        };
        let other_dev = SpanCacheKey {
            db_identity: crate::memory::DbFileIdentity { dev: 2, ino: 42 },
            ..base.clone()
        };
        map.insert(base.clone(), 1u8);
        map.insert(other_dev.clone(), 2u8);
        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&base), Some(&1));
        assert_eq!(map.get(&other_dev), Some(&2));
    }

    #[test]
    fn withdrawn_precedes_superseded_and_obsolete() {
        let as_of = "2026-01-01T00:00:00Z";
        assert_eq!(
            classify_fact_lifecycle("active", None, None, true, as_of),
            SpanLifecycle::Withdrawn
        );
        assert_eq!(
            classify_fact_lifecycle("retracted", None, None, false, as_of),
            SpanLifecycle::Withdrawn
        );
        assert_eq!(
            classify_fact_lifecycle("superseded", Some("2025-01-01T00:00:00Z"), Some(9), false, as_of),
            SpanLifecycle::SupersededHistorical
        );
        assert_eq!(
            classify_fact_lifecycle("active", Some("2025-06-01T00:00:00Z"), None, false, as_of),
            SpanLifecycle::Obsolete
        );
        assert_eq!(
            classify_fact_lifecycle("active", None, None, false, as_of),
            SpanLifecycle::Active
        );
    }
}