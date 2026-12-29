pub use crate::occurrence::{
    OccurrenceEntry, OccurrenceRecallRequest, OccurrenceRecallResult,
};
pub use crate::payload_store::{
    ChunkLineRange, PayloadChunk, PayloadSpanResult, ReadPayloadSpanRequest, StorePayloadRequest,
    StorePayloadResult,
};
use crate::{
    cognitive,
    config::Config,
    embedding::Embedder,
    lifecycle::{self, store_hot_span_cache, try_hot_span_cache_hit},
    payload_store,
    ppr::personalized_pagerank,
    redaction::{self, RedactionBlocked},
    search,
};

pub use crate::lifecycle::{
    classify_fact_lifecycle, clear_hot_span_cache, hot_span_cache_configure_for_tests,
    hot_span_cache_serial_guard, hot_span_cache_stats, span_payload_bytes, HotSpanCacheStats,
    SpanLifecycle, DEFAULT_HOT_SPAN_MAX_BYTES, DEFAULT_HOT_SPAN_MAX_ENTRIES,
};
use anyhow::{Context, Result, ensure};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params, params_from_iter, types::Value as SqlValue};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque},
    fs,
    io::Write as _,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock, RwLock,
        atomic::{AtomicU64, Ordering as AtomicOrdering},
    },
    time::{Duration, Instant},
};

pub const DEFAULT_LAYERS: [&str; 5] = [
    "agent_memory",
    "knowledge_base",
    "episodic",
    "semantic",
    "procedural",
];
pub const MAX_CONTENT_CHARS: usize = 32_768;
pub const MAX_LABEL_CHARS: usize = 128;
pub const MAX_TIMESTAMP_CHARS: usize = 64;
const MAX_FTS_TERM_CHARS: usize = 128;
const MEMORY_SCHEMA_VERSION: i64 = 8;
pub const DISK_ANN_AUTO_COMPACT_THRESHOLD: i64 = 500_000;
const DISK_ANN_CACHE_RAM_BYTES: usize = crate::ann_disk::DEFAULT_MAX_RAM_BYTES;
const MAX_CACHED_DISK_STORES: usize = 8;
const EMBED_BATCH_LIMIT: i64 = 500;
const CONSOLIDATE_ROW_LIMIT: i64 = 5_000;
const RRF_K: f64 = 60.0;
pub const DEFAULT_BLOCK_MAX_CHARS: usize = 4_096;
pub const MAX_BLOCK_CHARS_CAP: usize = 16_384;
pub const MAX_BATCH_INGEST_ITEMS: usize = 500;
pub const MAX_SPAN_CHUNKS: usize = 32;
pub const MAX_SPAN_CHARS: usize = 65_536;
pub const MAX_SOURCE_REF_CHARS: usize = 512;

/// Stable identity for an open `memory_layers.sqlite` file (device + inode on Unix).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DbFileIdentity {
    pub dev: u64,
    pub ino: u64,
}

impl DbFileIdentity {
    pub fn from_path(path: &Path) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(path)
                .map(|m| Self {
                    dev: m.dev(),
                    ino: m.ino(),
                })
                .unwrap_or_default()
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            Self::default()
        }
    }

    pub fn is_live(self) -> bool {
        self.ino != 0
    }
}

/// Episode rows excluded from default FTS retrieval when withdrawn out-of-band.
macro_rules! episode_retrieval_filters {
    () => {
        "
                       AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = e.id AND s.withdrawn = 1)
                       AND NOT EXISTS(SELECT 1 FROM payload_blobs pb WHERE pb.pointer_episode_id = e.id AND pb.withdrawn = 1)
                       AND NOT EXISTS(
                         SELECT 1 FROM source_ref_tombstones t
                         WHERE e.source_ref IS NOT NULL AND TRIM(e.source_ref) != ''
                           AND t.source_ref = TRIM(e.source_ref)
                           AND (t.scope_layer = '' OR t.scope_layer = e.layer)
                           AND (t.scope_corpus = '' OR t.scope_corpus = e.corpus))"
    };
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpandSpanRequest {
    pub source_ref: String,
    pub chunk_start: Option<i64>,
    pub chunk_end: Option<i64>,
    pub layer: Option<String>,
    pub corpus: Option<String>,
    pub verify_sha256: Option<bool>,
}

impl ExpandSpanRequest {
    fn bounds(&self) -> Result<(i64, i64)> {
        ensure!(
            !self.source_ref.trim().is_empty()
                && !self.source_ref.chars().any(char::is_control)
                && self.source_ref.chars().count() <= MAX_SOURCE_REF_CHARS,
            "invalid source_ref"
        );
        if let Some(layer) = &self.layer {
            validate_label(layer, "layer")?;
        }
        if let Some(corpus) = &self.corpus {
            validate_label(corpus, "corpus")?;
        }
        let start = self.chunk_start.unwrap_or(0);
        let cap = start.saturating_add(MAX_SPAN_CHUNKS as i64 - 1);
        let end = self.chunk_end.unwrap_or(cap);
        ensure!(start >= 0 && end >= start, "invalid chunk range");
        Ok((start, end.min(cap)))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpandedChunk {
    pub episode_id: i64,
    pub chunk_pos: i64,
    pub title: String,
    /// Verbatim stored text. Escape provenance markers only when rendering it.
    pub content: String,
    pub content_sha256: String,
    pub event_time: Option<String>,
    pub source_time_basis: Option<String>,
    pub role: Option<String>,
    pub revision: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExpandSpanResult {
    pub source_ref: String,
    pub chunks: Vec<ExpandedChunk>,
    pub missing_chunk_positions: Vec<i64>,
    pub withdrawn_chunk_positions: Vec<i64>,
    pub total_known_chunks: usize,
    pub has_more_before: bool,
    pub has_more_after: bool,
    pub truncated: bool,
    pub withdrawn: bool,
    pub completeness_status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_chunk_pos: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_lines: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range_hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_line_map: Option<Vec<ChunkLineRange>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSummary {
    pub name: String,
    pub episodes: i64,
    pub facts: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskAnnCompactReport {
    pub model: String,
    pub dim: usize,
    pub vectors_compacted: u64,
    pub segment_bytes: u64,
    pub vec_gen: i64,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorSearchStatus {
    NotRequested,
    DiskAnn,
    RamAnn,
    ExactScan,
    LexicalFallback,
}

#[derive(Debug, Clone)]
pub struct HybridSearchOutput {
    pub hits: Vec<Value>,
    pub vector_status: VectorSearchStatus,
    pub vector_model: Option<String>,
    pub vector_dim: Option<usize>,
    pub fallback_reason: Option<String>,
    pub truncated_by_limit_count: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DiskAnnStatus {
    pub segment_count: usize,
    pub vectors_on_disk: u64,
    pub disk_bytes: u64,
    pub estimated_ram_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    pub id: i64,
    pub layer: String,
    pub corpus: String,
    pub title: String,
    pub content: String,
    pub source: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewEpisode {
    #[serde(default = "default_layer")]
    pub layer: String,
    #[serde(default = "default_corpus")]
    pub corpus: String,
    pub title: String,
    pub content: String,
    #[serde(default = "default_source")]
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fact {
    pub id: i64,
    pub episode_id: i64,
    pub layer: String,
    pub corpus: String,
    pub statement: String,
    pub confidence: f64,
    pub status: String,
    pub citation: String,
    pub valid_from: String,
    pub valid_until: Option<String>,
    pub ingested_at: String,
    pub supersedes_fact_id: Option<i64>,
    pub access_count: i64,
    pub last_accessed_at: String,
    pub retention: f64,
}

/// Result of a bounded, keyset-paged scan over active authorized facts.
#[derive(Debug, Clone)]
pub struct PagedFacts {
    pub facts: Vec<Fact>,
    pub truncated: bool,
    pub total_scanned: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewFact {
    pub episode_id: i64,
    pub statement: String,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
    #[serde(default)]
    pub supersedes_fact_id: Option<i64>,
    #[serde(default)]
    pub subject: Option<String>,
    #[serde(default)]
    pub predicate: Option<String>,
    #[serde(default)]
    pub object: Option<String>,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub auto_supersede: bool,
}

impl Default for NewFact {
    fn default() -> Self {
        Self {
            episode_id: 0,
            statement: String::new(),
            confidence: default_confidence(),
            status: default_status(),
            valid_from: None,
            valid_until: None,
            supersedes_fact_id: None,
            subject: None,
            predicate: None,
            object: None,
            aliases: Vec::new(),
            auto_supersede: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FolioEntry {
    pub id: i64,
    pub ts: String,
    pub action: String,
    pub layer: String,
    pub corpus: String,
    pub entity_id: String,
    pub summary: String,
    #[serde(default)]
    pub prev_hash: String,
    #[serde(default)]
    pub entry_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryBlock {
    pub namespace: String,
    pub block_key: String,
    pub content: String,
    pub max_chars: usize,
    pub version: i64,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertMemoryBlock {
    #[serde(default = "default_corpus")]
    pub namespace: String,
    pub block_key: String,
    pub content: String,
    #[serde(default)]
    pub max_chars: Option<usize>,
    #[serde(default)]
    pub expected_version: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockVersionConflict {
    pub namespace: String,
    pub block_key: String,
    pub expected_version: i64,
    pub actual_version: i64,
}

impl std::fmt::Display for BlockVersionConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "VERSION_CONFLICT: memory block '{}:{}' expected version {}, found {}",
            self.namespace, self.block_key, self.expected_version, self.actual_version
        )
    }
}

impl std::error::Error for BlockVersionConflict {}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchFactInput {
    pub statement: String,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
    #[serde(default)]
    pub supersedes_fact_id: Option<i64>,
    #[serde(default)]
    pub subject: Option<String>,
    #[serde(default)]
    pub predicate: Option<String>,
    #[serde(default)]
    pub object: Option<String>,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub auto_supersede: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchEpisodeInput {
    #[serde(default = "default_layer")]
    pub layer: String,
    #[serde(default = "default_corpus")]
    pub corpus: String,
    pub title: String,
    pub content: String,
    #[serde(default = "default_source")]
    pub source: String,
    #[serde(default)]
    pub facts: Vec<BatchFactInput>,
    #[serde(default)]
    pub producer_id: Option<String>,
    #[serde(default)]
    pub event_id: Option<String>,
    #[serde(default)]
    pub revision: Option<i64>,
    #[serde(default)]
    pub chunk_pos: Option<i64>,
    #[serde(default)]
    pub event_order: Option<i64>,
    #[serde(default)]
    pub event_time: Option<String>,
    #[serde(default)]
    pub source_ref: Option<String>,
    #[serde(default)]
    pub source_time_basis: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
}

#[derive(Debug, Clone)]
pub struct HybridSearchOptions {
    pub query_model: Option<String>,
    pub touch_on_search: bool,
    pub strict_valid_time: bool,
}

impl Default for HybridSearchOptions {
    fn default() -> Self {
        Self {
            query_model: None,
            touch_on_search: true,
            strict_valid_time: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SleepPolicy {
    pub safe: bool,
    pub preview_only: bool,
}

/// Request for a resumable, zero-LLM maintenance pass over stored facts.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaintenancePassRequest {
    #[serde(default)]
    pub layer: Option<String>,
    #[serde(default)]
    pub corpus: Option<String>,
    #[serde(default)]
    pub cursor_fact_id: Option<i64>,
    #[serde(default)]
    pub max_items: Option<usize>,
    #[serde(default)]
    pub dry_run: Option<bool>,
    #[serde(default)]
    pub run_wal_optimize: Option<bool>,
}

impl MaintenancePassRequest {
    /// True when a `memory_sleep` caller asked for the maintenance runner.
    pub fn requested_by_sleep_args(args: &Value) -> bool {
        args.get("maintenance").and_then(Value::as_bool) == Some(true)
            || args.get("cursor_fact_id").is_some()
            || args.get("max_items").is_some()
            || args.get("dry_run").is_some()
            || args.get("run_wal_optimize").is_some()
    }

    /// Build a maintenance request from `memory_sleep` arguments, ignoring sleep-only keys.
    pub fn from_sleep_args(args: &Value) -> Self {
        Self {
            layer: args
                .get("layer")
                .and_then(Value::as_str)
                .map(str::to_string),
            corpus: args
                .get("corpus")
                .and_then(Value::as_str)
                .map(str::to_string),
            cursor_fact_id: args.get("cursor_fact_id").and_then(Value::as_i64),
            max_items: args
                .get("max_items")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
            dry_run: args.get("dry_run").and_then(Value::as_bool),
            run_wal_optimize: args.get("run_wal_optimize").and_then(Value::as_bool),
        }
    }
}

/// Structured contradiction flag. Original facts stay unmodified.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MaintenanceContradictionFlag {
    pub layer: String,
    pub corpus: String,
    pub subject: String,
    pub predicate: String,
    pub fact_id_a: i64,
    pub fact_id_b: i64,
    pub object_a: String,
    pub object_b: String,
    pub valid_from_a: String,
    pub valid_from_b: String,
    pub ingested_at_a: String,
    pub ingested_at_b: String,
}

/// Receipt returned by [`MemoryStore::run_maintenance_pass`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaintenancePassReceipt {
    pub scanned_facts: usize,
    pub missing_embeddings: usize,
    pub contradictions_found: usize,
    pub contradiction_pairs: Vec<MaintenanceContradictionFlag>,
    pub consolidated_count: usize,
    pub next_cursor_fact_id: i64,
    pub has_more: bool,
    pub wal_optimized: bool,
    pub dry_run: bool,
    pub elapsed_ms: u64,
    pub store_gen: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchIngestRequest {
    #[serde(default)]
    pub episodes: Vec<BatchEpisodeInput>,
    #[serde(default)]
    pub facts: Vec<NewFact>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum RecordKey {
    Fact(i64),
    Episode(i64),
}

fn default_layer() -> String {
    "agent_memory".to_string()
}
fn default_corpus() -> String {
    "default".to_string()
}
fn default_source() -> String {
    "api".to_string()
}
fn default_confidence() -> f64 {
    0.9
}
fn default_status() -> String {
    "active".to_string()
}

/// Adaptive Ebbinghaus retention: R(t) = exp(-t / S), where stability S grows
/// logarithmically with access_count. The `procedural` layer is exempt from decay.
pub fn ebbinghaus_retention(last_accessed_rfc3339: &str, access_count: i64, layer: &str) -> f64 {
    if layer == "procedural" {
        return 1.0;
    }
    let last = DateTime::parse_from_rfc3339(last_accessed_rfc3339)
        .map(|d| d.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now());
    let days = (Utc::now() - last).num_seconds().max(0) as f64 / 86_400.0;
    let base_half_life_days = match layer {
        "knowledge_base" | "semantic" => 180.0,
        _ => 45.0,
    };
    let stability = base_half_life_days * (1.0 + (1.0 + access_count.max(0) as f64).ln());
    (-days / stability).exp().clamp(0.15, 1.0)
}

pub fn validate_label(val: &str, field: &str) -> Result<()> {
    ensure!(
        !val.is_empty()
            && val.len() <= MAX_LABEL_CHARS
            && val
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')),
        "{field} must be 1..={MAX_LABEL_CHARS} safe ASCII characters"
    );
    Ok(())
}

pub fn canonical_utc_rfc3339(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(chrono::SecondsFormat::Nanos, true)
}

pub fn validate_timestamp(val: &str, field: &str) -> Result<String> {
    ensure!(
        !val.is_empty() && val.len() <= MAX_TIMESTAMP_CHARS,
        "{field} must be 1..={MAX_TIMESTAMP_CHARS} bytes"
    );
    let parsed = DateTime::parse_from_rfc3339(val)
        .with_context(|| format!("{field} must be a valid RFC 3339 timestamp"))?;
    Ok(canonical_utc_rfc3339(parsed.with_timezone(&Utc)))
}

fn compare_timestamps(a: &str, b: &str) -> std::cmp::Ordering {
    match (DateTime::parse_from_rfc3339(a), DateTime::parse_from_rfc3339(b)) {
        (Ok(da), Ok(db)) => da.with_timezone(&Utc).cmp(&db.with_timezone(&Utc)),
        _ => a.cmp(b),
    }
}

fn validate_fact_interval(valid_from: &str, valid_until: Option<&str>) -> Result<()> {
    if let Some(vu) = valid_until {
        ensure!(
            compare_timestamps(vu, valid_from) == std::cmp::Ordering::Greater,
            "valid_until ({vu}) must be strictly after valid_from ({valid_from})"
        );
    }
    Ok(())
}

/// Compute the closed `valid_until` for an existing fact interval `[old_valid_from, old_valid_until)`
/// when replaced by an assertion starting at `replacement_start`.
/// Rule: close at `min(old_valid_until, effective_cutoff)` and never lengthen an existing end.
/// - For automatic/consolidation closures (`allow_explicit_precedence == false`), require
///   `replacement_start > old_valid_from` (rejecting backdated and ambiguous same-start closures).
/// - For explicit revision precedence (`allow_explicit_precedence == true`), if
///   `replacement_start <= old_valid_from` (same-start or past correction), clamp cutoff to
///   `old_valid_from` so the predecessor becomes an empty half-open interval `[old_vf, old_vf)`
///   with zero overlap and never an inverted interval (`valid_until < valid_from`).
fn compute_closed_valid_until(
    old_valid_from: &str,
    old_valid_until: Option<&str>,
    replacement_start: &str,
    allow_explicit_precedence: bool,
) -> Result<String> {
    let effective_cutoff = match compare_timestamps(replacement_start, old_valid_from) {
        std::cmp::Ordering::Less => {
            if !allow_explicit_precedence {
                anyhow::bail!(
                    "replacement valid_from ({replacement_start}) precedes predecessor valid_from ({old_valid_from})"
                );
            }
            old_valid_from
        }
        std::cmp::Ordering::Equal => {
            if !allow_explicit_precedence {
                anyhow::bail!(
                    "ambiguous same-start replacement at {replacement_start} without explicit revision precedence"
                );
            }
            old_valid_from
        }
        std::cmp::Ordering::Greater => replacement_start,
    };
    let closed = match old_valid_until {
        Some(existing_end)
            if compare_timestamps(existing_end, effective_cutoff) != std::cmp::Ordering::Greater =>
        {
            existing_end.to_string()
        }
        _ => effective_cutoff.to_string(),
    };
    Ok(closed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CloseMode {
    ExplicitSupersede,
    AutoOrConsolidate,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CloseOutcome {
    Closed { closed_valid_until: String },
    SkippedNotActive,
    SkippedAmbiguousOrFuture,
}

/// Copula complements that are real single-valued relations, not passive events.
const COPULA_RELATIONS: &[(&str, &str)] = &[
    ("founded in the city of ", "founded_in"),
    ("founded in ", "founded_in"),
    ("founded by ", "founded_by"),
    ("located in the continent of ", "located_in"),
    ("located in ", "located_in"),
    ("affiliated with the religion of ", "affiliated_with"),
    ("affiliated with ", "affiliated_with"),
    ("associated with the sport of ", "associated_with"),
    ("associated with ", "associated_with"),
    ("married to ", "married_to"),
    ("a citizen of ", "citizen_of"),
    ("born in the city of ", "born_in"),
    ("born in ", "born_in"),
    ("educated at ", "educated_at"),
    ("employed by ", "employed_by"),
    ("performed by ", "performed_by"),
    ("created by ", "created_by"),
    ("written by ", "written_by"),
    ("directed by ", "directed_by"),
    ("spoken in ", "spoken_in"),
    ("headquartered in ", "headquartered_in"),
    ("famous for ", "famous_for"),
    ("known for ", "known_for"),
    ("part of ", "part_of"),
];

/// Head of a copula complement, cut at the next comma or semicolon.
/// Digit grouping commas (`1,000`) stay inside the head.
fn copula_complement_head(rhs: &str) -> &str {
    let trimmed = rhs.trim();
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let boundary = bytes[i] == b',' || bytes[i] == b';';
        let digit_comma = bytes[i] == b','
            && i > 0
            && bytes[i - 1].is_ascii_digit()
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_digit();
        if boundary && !digit_comma {
            return trimmed[..i].trim();
        }
        i += 1;
    }
    trimmed
}

fn split_top_level_clauses(statement: &str) -> Vec<&str> {
    let bytes = statement.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let boundary = bytes[i] == b',' || bytes[i] == b';';
        let digit_comma = bytes[i] == b','
            && i > 0
            && bytes[i - 1].is_ascii_digit()
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_digit();
        if boundary && !digit_comma {
            let clause = statement[start..i].trim();
            if !clause.is_empty() {
                out.push(clause);
            }
            start = i + 1;
        }
        i += 1;
    }
    let tail = statement[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    if out.is_empty() {
        let trimmed = statement.trim();
        if !trimmed.is_empty() {
            out.push(trimmed);
        }
    }
    out
}

fn is_irregular_past_participle(word: &str) -> bool {
    const WORDS: &[&str] = &[
        "beaten",
        "begun",
        "bent",
        "born",
        "bought",
        "bound",
        "brought",
        "built",
        "burst",
        "cast",
        "caught",
        "chosen",
        "come",
        "cost",
        "crept",
        "cut",
        "dealt",
        "done",
        "drawn",
        "driven",
        "dug",
        "eaten",
        "fallen",
        "fed",
        "felt",
        "flung",
        "forbidden",
        "forgotten",
        "fought",
        "found",
        "frozen",
        "given",
        "gone",
        "ground",
        "grown",
        "heard",
        "held",
        "hidden",
        "hit",
        "hung",
        "hurt",
        "kept",
        "knelt",
        "laid",
        "led",
        "left",
        "lent",
        "lit",
        "lost",
        "made",
        "meant",
        "met",
        "paid",
        "put",
        "read",
        "reset",
        "ridden",
        "risen",
        "run",
        "said",
        "seen",
        "sent",
        "set",
        "shown",
        "shut",
        "slept",
        "slid",
        "sold",
        "sought",
        "spent",
        "split",
        "spoken",
        "spread",
        "spun",
        "stolen",
        "struck",
        "stuck",
        "sung",
        "swept",
        "sworn",
        "swung",
        "taken",
        "taught",
        "thought",
        "told",
        "torn",
        "wept",
        "withdrawn",
        "woken",
        "worn",
        "wound",
        "written",
    ];
    WORDS.contains(&word)
}

fn is_regular_past_participle(word: &str) -> bool {
    const NOT_PARTICIPLE: &[&str] = &[
        "bleed", "breed", "creed", "deed", "exceed", "feed", "greed", "heed", "hundred", "indeed",
        "need", "proceed", "seed", "speed", "steed", "succeed", "thousand", "tweed", "weed",
    ];
    word.len() >= 4
        && word.ends_with("ed")
        && !NOT_PARTICIPLE.contains(&word)
        && word
            .chars()
            .any(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y'))
}

fn is_past_participle_token(word: &str) -> bool {
    is_irregular_past_participle(word) || is_regular_past_participle(word)
}

/// Adjectival or scalar state values. A copula plus one of these is an assignment
/// (`status is enabled`), not a passive-voice event (`status was built by Acme`).
fn is_scalar_state_adjective(word: &str) -> bool {
    matches!(
        word,
        "enabled"
            | "disabled"
            | "deprecated"
            | "required"
            | "archived"
            | "locked"
            | "unlocked"
            | "muted"
            | "paused"
            | "closed"
            | "verified"
            | "confirmed"
            | "approved"
            | "rejected"
            | "cancelled"
            | "expired"
            | "installed"
            | "configured"
            | "connected"
            | "disconnected"
            | "selected"
            | "preferred"
            | "assigned"
            | "completed"
            | "finished"
            | "scheduled"
    )
}

/// Finite main verbs that make a comma clause an active assertion even with no copula.
fn is_finite_main_verb(word: &str) -> bool {
    matches!(
        word,
        "works"
            | "work"
            | "runs"
            | "run"
            | "lives"
            | "live"
            | "owns"
            | "own"
            | "manages"
            | "manage"
            | "uses"
            | "use"
            | "hosts"
            | "host"
            | "contains"
            | "contain"
            | "depends"
            | "talks"
            | "listens"
            | "binds"
            | "deploys"
            | "forwards"
            | "routes"
            | "connects"
            | "targets"
            | "resides"
            | "backs"
            | "stays"
            | "needs"
            | "need"
            | "serves"
            | "leads"
            | "writes"
            | "sends"
            | "calls"
            | "helps"
            | "provides"
            | "supports"
            | "includes"
            | "operates"
            | "controls"
            | "monitors"
            | "handles"
            | "reports"
            | "knows"
            | "sees"
            | "makes"
            | "keeps"
            | "gets"
            | "goes"
            | "comes"
            | "says"
            | "wants"
            | "want"
            | "does"
            | "do"
            | "did"
            | "has"
            | "have"
            | "had"
    )
}

fn clause_token(raw: &str) -> &str {
    raw.trim_matches(|c: char| !c.is_ascii_alphanumeric())
}

/// Passive voice needs a participle plus an agent, location, or clause link.
/// `used when ...` stays passive. Bare scalars such as `enabled` do not unless
/// an explicit agent follows (`completed by Alice`).
fn has_passive_voice_cue(head: &str) -> bool {
    let mut words = head.split_whitespace();
    let Some(first) = words.next().map(clause_token) else {
        return false;
    };
    if first.is_empty() || !is_past_participle_token(first) {
        return false;
    }
    if is_scalar_state_adjective(first) {
        let Some(second) = words.next().map(clause_token) else {
            return false;
        };
        return second == "by";
    }
    let Some(second) = words.next().map(clause_token) else {
        return false;
    };
    matches!(
        second,
        "by" | "in" | "at" | "to" | "from" | "on" | "into" | "under" | "through" | "for"
            | "when" | "while" | "after" | "before" | "because" | "although" | "though" | "if"
            | "where" | "once" | "until" | "unless" | "during"
    )
}

/// True when a copula complement is a genuine passive (`built by`, `moved to`,
/// `stored in`, `reviewed by`, `used for`, `used when`) rather than a scalar
/// state (`enabled`, `disabled`, `required`) or a known single-valued relation
/// (`founded in`, `married to`, `set to`).
fn is_passive_event_rhs(rhs: &str) -> bool {
    let lower = rhs.to_ascii_lowercase();
    let head = copula_complement_head(&lower);
    if head.is_empty()
        || head.starts_with("set to ")
        || head == "set to"
        || COPULA_RELATIONS
            .iter()
            .any(|(prefix, _)| head.starts_with(prefix))
    {
        return false;
    }
    has_passive_voice_cue(head)
}

fn is_relative_clause(clause: &str) -> bool {
    let first = clause.split_whitespace().next().unwrap_or("");
    matches!(
        clause_token(first),
        "which" | "who" | "whom" | "whose" | "that" | "where"
    )
}

fn clause_is_active_assertion(clause: &str) -> bool {
    clause
        .split_whitespace()
        .any(|raw| is_finite_main_verb(clause_token(raw)))
}

/// `Some(true)` when this clause's own copula complement is passive voice.
/// `Some(false)` when the clause has a copula that is an assignment or relation.
/// `None` when the clause has no copula. Negation is not scanned here.
fn classify_copula_clause(clause: &str) -> Option<bool> {
    let lower = clause.to_ascii_lowercase();
    const PATTERNS: &[(&str, bool)] = &[
        (" is set to ", true),
        (" was set to ", true),
        (" set to ", true),
        (" equals ", true),
        (" is ", false),
        (" are ", false),
        (" was ", false),
        (" were ", false),
    ];
    const LEADING: &[(&str, bool)] = &[
        ("is set to ", true),
        ("was set to ", true),
        ("set to ", true),
        ("equals ", true),
        ("is ", false),
        ("are ", false),
        ("was ", false),
        ("were ", false),
    ];
    let mut best: Option<(usize, usize, bool)> = None;
    for &(pat, assignment) in PATTERNS {
        if let Some(idx) = lower.find(pat) {
            let take = match best {
                None => true,
                Some((bidx, blen, _)) => idx < bidx || (idx == bidx && pat.len() > blen),
            };
            if take {
                best = Some((idx, pat.len(), assignment));
            }
        }
    }
    for &(pat, assignment) in LEADING {
        if lower.starts_with(pat) {
            let take = match best {
                None => true,
                Some((bidx, blen, _)) => bidx > 0 || pat.len() > blen,
            };
            if take {
                best = Some((0, pat.len(), assignment));
            }
        }
    }
    let (idx, len, assignment) = best?;
    if assignment {
        return Some(false);
    }
    Some(is_passive_event_rhs(&lower[idx + len..]))
}

/// Passive only on the operative primary clause, or on the copula clause that
/// actually produced the triple. An active first clause without a copula
/// (`Alice works at Beta`) is not vetoed by a later relative clause
/// (`which was built by Acme`). A leading adjunct still reveals a later passive
/// (`Noted Monday, Server port was moved to 9090`). A later
/// `which was built by ...` cannot cancel `port is 9090`. `Beta, not Alpha`
/// stays an active correction because negation is not scanned across clauses.
fn is_passive_event_statement(statement: &str) -> bool {
    let trimmed = strip_statement_prefixes_for_parsing(statement);
    let clauses = split_top_level_clauses(trimmed);
    let Some(primary) = clauses.first().copied() else {
        return false;
    };
    if let Some(passive) = classify_copula_clause(primary) {
        return passive;
    }
    if clause_is_active_assertion(primary) {
        return false;
    }
    for clause in clauses.iter().skip(1) {
        if is_relative_clause(clause) {
            continue;
        }
        if let Some(passive) = classify_copula_clause(clause) {
            return passive;
        }
        if clause_is_active_assertion(clause) {
            return false;
        }
    }
    false
}

/// Sanitize a free-text query into a safe SQLite FTS5 MATCH expression by
/// extracting alphanumeric/underscore/hyphen/dot terms, wrapping each in double
/// quotes, and joining with `OR`. Punctuation, operators, and unmatched quotes
/// can never cause FTS5 syntax errors or injection.
pub(crate) fn is_fts5_stop_word(lower: &str) -> bool {
    matches!(
        lower,
        "a" | "an" | "and" | "are" | "as" | "at" | "be" | "been" | "but" | "by"
            | "can" | "could" | "did" | "do" | "does" | "for" | "from" | "had" | "has"
            | "have" | "he" | "her" | "here" | "him" | "his" | "how" | "i" | "if"
            | "in" | "into" | "is" | "it" | "its" | "just" | "me" | "more" | "my"
            | "of" | "on" | "one" | "or" | "our" | "out" | "she" | "so" | "some"
            | "than" | "that" | "the" | "their" | "them" | "then" | "there" | "these"
            | "they" | "this" | "those" | "to" | "too" | "up" | "us" | "was" | "we"
            | "were" | "what" | "when" | "where" | "which" | "who" | "why" | "will"
            | "with" | "would" | "you" | "your"
    )
}

pub fn sanitize_fts5_query(query: &str) -> Option<String> {
    let mut content_terms = Vec::new();
    let mut fallback_terms = Vec::new();
    let mut seen = HashSet::new();
    let mut total_unique = 0usize;
    for raw in query.split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '.'))) {
        let trimmed = raw.trim_matches(|c: char| matches!(c, '-' | '.' | '_'));
        if trimmed.is_empty() || !trimmed.chars().any(|c| c.is_alphanumeric()) {
            continue;
        }
        let bounded: String = trimmed.chars().take(MAX_FTS_TERM_CHARS).collect();
        let lower = bounded.to_ascii_lowercase();
        if seen.insert(lower.clone()) {
            total_unique += 1;
            let quoted = format!("\"{bounded}\"");
            if fallback_terms.len() < 64 {
                fallback_terms.push(quoted.clone());
            }
            if !is_fts5_stop_word(&lower) && content_terms.len() < 64 {
                content_terms.push(quoted);
            }
        }
    }
    // Only filter stop words on long multi-sentence queries (>32 unique terms)
    // so short/medium QA queries retain exact lexical signal while long prompts
    // do not saturate the 64-term FTS5 cap with stop words.
    let chosen = if total_unique > 32 && !content_terms.is_empty() {
        content_terms
    } else {
        fallback_terms
    };
    if chosen.is_empty() {
        None
    } else {
        Some(chosen.join(" OR "))
    }
}

fn encode_vector(vector: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for &x in vector {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    bytes
}

fn cosine_similarity_le_bytes(query: &[f32], blob: &[u8]) -> Option<f64> {
    if query.is_empty() || blob.len() != query.len().saturating_mul(4) {
        return None;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&qx, chunk) in query.iter().zip(blob.as_chunks::<4>().0.iter()) {
        let vx = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !vx.is_finite() {
            return None;
        }
        let qf = f64::from(qx);
        let vf = f64::from(vx);
        dot += qf * vf;
        na += qf * qf;
        nb += vf * vf;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(f64::EPSILON);
    let sim = dot / denom;
    sim.is_finite().then_some(sim)
}

fn cosine_similarity_le_blobs(a: &[u8], b: &[u8]) -> Option<f64> {
    if a.is_empty() || a.len() != b.len() || !a.len().is_multiple_of(4) {
        return None;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (ca, cb) in a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
    {
        let va = f32::from_le_bytes([ca[0], ca[1], ca[2], ca[3]]);
        let vb = f32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]);
        if !va.is_finite() || !vb.is_finite() {
            return None;
        }
        let fa = f64::from(va);
        let fb = f64::from(vb);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(f64::EPSILON);
    let sim = dot / denom;
    sim.is_finite().then_some(sim)
}

fn stem_synonym_token(tok: &str) -> String {
    let t = tok.to_ascii_lowercase();
    if t.len() <= 3 || t.chars().any(|c| c.is_ascii_digit()) {
        return t;
    }
    if let Some(base) = t.strip_suffix("ies")
        && base.len() >= 3
    {
        return format!("{base}y");
    }
    for suffix in ["ing", "ed", "es", "s"] {
        if let Some(base) = t.strip_suffix(suffix)
            && base.len() >= 3
        {
            return base.to_string();
        }
    }
    t
}

fn entity_synonym_tokens(raw: &str) -> Vec<String> {
    const STOP: [&str; 12] = [
        "the", "a", "an", "of", "for", "and", "node", "host", "server", "machine", "box", "system",
    ];
    raw.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(stem_synonym_token)
        .filter(|t| !STOP.contains(&t.as_str()))
        .collect()
}

fn entity_digit_signature(tokens: &[String]) -> Vec<String> {
    let mut digits: Vec<String> = tokens
        .iter()
        .filter(|t| t.chars().any(|c| c.is_ascii_digit()))
        .cloned()
        .collect();
    digits.sort();
    digits.dedup();
    digits
}

fn entity_acronym(raw: &str) -> Option<String> {
    let words: Vec<&str> = raw
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() < 2 || words.len() > 6 {
        return None;
    }
    let acro: String = words
        .iter()
        .filter_map(|w| w.chars().next())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    (acro.len() >= 2).then_some(acro)
}

fn lexical_entity_synonym_similarity(
    a_canon: &str,
    a_aliases: &[String],
    b_canon: &str,
    b_aliases: &[String],
) -> Option<(f64, &'static str)> {
    let a_forms = std::iter::once(a_canon).chain(a_aliases.iter().map(String::as_str));
    let b_forms: Vec<&str> = std::iter::once(b_canon)
        .chain(b_aliases.iter().map(String::as_str))
        .collect();

    let mut best: Option<(f64, &'static str)> = None;
    for af in a_forms {
        let a_toks = entity_synonym_tokens(af);
        if a_toks.is_empty() {
            continue;
        }
        let a_digits = entity_digit_signature(&a_toks);
        let a_set: HashSet<&str> = a_toks.iter().map(String::as_str).collect();
        let a_acro = entity_acronym(af);
        let a_single = (a_toks.len() == 1 && a_toks[0].chars().all(|c| c.is_ascii_alphabetic()))
            .then_some(a_toks[0].as_str());

        for &bf in &b_forms {
            let b_toks = entity_synonym_tokens(bf);
            if b_toks.is_empty() {
                continue;
            }
            let b_digits = entity_digit_signature(&b_toks);
            if a_digits != b_digits {
                continue;
            }
            let b_set: HashSet<&str> = b_toks.iter().map(String::as_str).collect();
            let b_acro = entity_acronym(bf);
            let b_single = (b_toks.len() == 1 && b_toks[0].chars().all(|c| c.is_ascii_alphabetic()))
                .then_some(b_toks[0].as_str());

            let cand = if a_set == b_set {
                let src = if af == a_canon && bf == b_canon {
                    "lexical_stem"
                } else {
                    "alias_overlap"
                };
                Some((0.90, src))
            } else if a_single.is_some() && a_single == b_acro.as_deref()
                || b_single.is_some() && b_single == a_acro.as_deref()
            {
                Some((0.85, "acronym"))
            } else {
                let inter = a_set.intersection(&b_set).count();
                let union = a_set.union(&b_set).count();
                if union >= 2 && inter > 0 {
                    let jaccard = inter as f64 / union as f64;
                    let has_substantive = a_set.intersection(&b_set).any(|t| t.len() >= 3);
                    if has_substantive && jaccard >= 0.78 {
                        Some((jaccard.min(0.89), "lexical_overlap"))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            if let Some(c) = cand
                && best.is_none_or(|b| c.0 > b.0)
            {
                best = Some(c);
            }
        }
    }
    best
}

#[derive(Clone, Copy, Debug)]
struct MinScored {
    score: f64,
    key: RecordKey,
}

impl PartialEq for MinScored {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.key == other.key
    }
}

impl Eq for MinScored {}

impl PartialOrd for MinScored {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinScored {
    // Reversed ordering so BinaryHeap pops the weakest score first.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.key.cmp(&other.key))
    }
}

fn strip_punctuation(s: &str) -> &str {
    s.trim().trim_matches(|c: char| {
        matches!(
            c,
            '.' | ',' | ';' | ':' | '!' | '?' | '\'' | '"' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>'
        )
    })
}

fn basic_normalize_entity(raw: &str) -> String {
    let mut trimmed = strip_punctuation(raw).trim().to_string();
    let lower = trimmed.to_ascii_lowercase();
    for article in ["the ", "a ", "an "] {
        if lower.starts_with(article) && trimmed.len() > article.len() {
            trimmed = trimmed[article.len()..].trim().to_string();
            break;
        }
    }
    if let Some(stripped) = trimmed
        .strip_suffix("'s")
        .or_else(|| trimmed.strip_suffix("'S"))
        .or_else(|| trimmed.strip_suffix('\''))
    {
        trimmed = stripped.trim().to_string();
    }
    let collapsed: Vec<&str> = trimmed.split_whitespace().collect();
    collapsed.join(" ").to_ascii_lowercase()
}

/// Canonicalize an entity name by lowercasing, collapsing whitespace, trimming
/// punctuation/articles/possessives, and mapping common host/node/server
/// suffixes (e.g. "warp host" / "warp node" -> "warp").
pub fn canonicalize_entity_name(raw: &str) -> String {
    let base = basic_normalize_entity(raw);
    if base.is_empty() {
        return String::new();
    }
    const ROLE_SUFFIXES: [&str; 5] = [" host", " node", " server", " machine", " box"];
    const STOP_PREFIXES: [&str; 10] = [
        "the", "a", "an", "this", "that", "each", "every", "new", "old", "other",
    ];
    for suffix in ROLE_SUFFIXES {
        if let Some(prefix) = base.strip_suffix(suffix) {
            let prefix = prefix.trim();
            if prefix.len() >= 2 && !STOP_PREFIXES.contains(&prefix) {
                return prefix.to_string();
            }
        }
    }
    base
}

/// Normalize a predicate phrase into a stable snake_case identifier.
pub fn normalize_predicate(raw: &str) -> String {
    let cleaned = strip_punctuation(raw).to_ascii_lowercase();
    let tokens: Vec<&str> = cleaned
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    tokens.join("_")
}

fn normalize_object_display(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_end_matches(['.', ';', '!', '?'])
        .trim();
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn normalize_object_compare(raw: &str) -> String {
    normalize_object_display(raw).to_ascii_lowercase()
}

fn is_entity_like_object(raw: &str) -> bool {
    let obj = normalize_object_display(raw);
    if obj.is_empty() || obj.len() > 64 {
        return false;
    }
    let words: Vec<&str> = obj.split_whitespace().collect();
    if words.is_empty() || words.len() > 6 {
        return false;
    }
    if !obj.chars().any(|c| c.is_alphabetic()) {
        return false;
    }
    let lower = obj.to_ascii_lowercase();
    const STOP_VALUES: [&str; 18] = [
        "true", "false", "yes", "no", "none", "null", "n/a", "active", "inactive", "enabled",
        "disabled", "ok", "hourly", "daily", "weekly", "monthly", "always", "never",
    ];
    if STOP_VALUES.contains(&lower.as_str()) {
        return false;
    }
    // Reject values that look like numeric measurements (e.g. "125W", "44 percent", "10 hours", "595.99").
    if let Some(first) = words.first() {
        let first_clean = first.trim_matches(|c: char| matches!(c, '+' | '-' | '$'));
        if first_clean.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            let numeric_measurement = words.len() <= 2
                && first_clean
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '.')
                    .count()
                    >= 1
                && (words.len() == 1
                    || matches!(
                        words[1].to_ascii_lowercase().as_str(),
                        "percent"
                            | "%"
                            | "w"
                            | "watts"
                            | "mhz"
                            | "ghz"
                            | "gb"
                            | "gib"
                            | "mb"
                            | "mib"
                            | "kb"
                            | "s"
                            | "sec"
                            | "secs"
                            | "seconds"
                            | "ms"
                            | "min"
                            | "mins"
                            | "minutes"
                            | "h"
                            | "hr"
                            | "hrs"
                            | "hour"
                            | "hours"
                            | "day"
                            | "days"
                    ));
            if numeric_measurement {
                return false;
            }
        }
    }
    true
}

fn find_case_insensitive_phrase(haystack: &str, needle_lower: &str) -> Option<usize> {
    let h_lower = haystack.to_ascii_lowercase();
    h_lower.find(needle_lower)
}

fn split_subject_and_predicate_from_lhs(
    lhs: &str,
    known_entity_lookup: &dyn Fn(&str) -> bool,
) -> Option<(String, String)> {
    let trimmed = strip_punctuation(lhs).trim();
    if trimmed.is_empty() {
        return None;
    }

    // Possessive form: "Echo's GPU driver" -> ("Echo", "GPU driver")
    if let Some(idx) = trimmed.find("'s ").or_else(|| trimmed.find("'S ")) {
        let subj = trimmed[..idx].trim();
        let pred = trimmed[idx + 3..].trim();
        if !subj.is_empty() && !pred.is_empty() {
            return Some((subj.to_string(), pred.to_string()));
        }
    }

    // Prepositional form: "Power limit on Warp" / "Fan floor of Echo node"
    for prep in [" of ", " on ", " for "] {
        if let Some(idx) = find_case_insensitive_phrase(trimmed, prep) {
            let pred = trimmed[..idx].trim();
            let subj = trimmed[idx + prep.len()..].trim();
            if !subj.is_empty() && !pred.is_empty() {
                return Some((subj.to_string(), pred.to_string()));
            }
        }
    }

    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    if words.len() == 1 {
        return Some((words[0].to_string(), "is".to_string()));
    }

    // Prefer longest prefix matching an existing known entity/alias when leaving a predicate.
    let max_prefix = (words.len() - 1).min(4);
    for len in (1..=max_prefix).rev() {
        let cand = words[..len].join(" ");
        let norm = basic_normalize_entity(&cand);
        let canon = canonicalize_entity_name(&cand);
        if (!norm.is_empty() && known_entity_lookup(&norm))
            || (!canon.is_empty() && known_entity_lookup(&canon))
        {
            let pred = words[len..].join(" ");
            if !pred.is_empty() {
                return Some((cand, pred));
            }
        }
    }

    // Explicit host/node/server/machine/box phrase at start: "Warp host power limit"
    const ROLE_WORDS: [&str; 5] = ["host", "node", "server", "machine", "box"];
    if words.len() >= 3 && ROLE_WORDS.contains(&words[1].to_ascii_lowercase().as_str()) {
        let subj = words[..2].join(" ");
        let pred = words[2..].join(" ");
        return Some((subj, pred));
    }

    // Leading proper-noun / model identifier run (e.g. "RTX 3060 driver version" or "Service Alpha port")
    // while leaving at least one trailing word as the predicate.
    let mut subj_len = 1usize;
    while subj_len < words.len() - 1 && subj_len < 3 {
        let next = words[subj_len];
        let starts_upper = next.chars().next().is_some_and(|c| c.is_uppercase());
        let starts_digit = next.chars().next().is_some_and(|c| c.is_ascii_digit());
        if starts_upper || starts_digit {
            subj_len += 1;
        } else {
            break;
        }
    }
    let subj = words[..subj_len].join(" ");
    let pred = words[subj_len..].join(" ");
    Some((subj, pred))
}

fn strip_statement_prefixes_for_parsing(statement: &str) -> &str {
    let mut s = statement.trim();
    loop {
        let before = s;
        // Strip leading speaker tags ("user:", "assistant:", "system:", "human:", "ai:") for parsing only.
        for tag in ["user:", "assistant:", "system:", "human:", "ai:"] {
            if s.len() >= tag.len()
                && s.is_char_boundary(tag.len())
                && s[..tag.len()].eq_ignore_ascii_case(tag)
            {
                s = s[tag.len()..].trim_start();
                break;
            }
        }
        // Strip leading numbered list prefixes like "475. ", "1) ", "12: " (requires whitespace after
        // punctuation so IP addresses like "127.0.0.1:5820" or decimals like "3.14" stay intact).
        let digit_len = s.bytes().take_while(|b| b.is_ascii_digit()).count();
        if (1..=6).contains(&digit_len) && s.len() > digit_len + 1 {
            let delim = s.as_bytes()[digit_len];
            let after = s.as_bytes()[digit_len + 1];
            if matches!(delim, b'.' | b')' | b':') && after.is_ascii_whitespace() {
                s = s[digit_len + 1..].trim_start();
            }
        }
        // Strip leading bullet markers ("- ", "* ")
        if let Some(rest) = s.strip_prefix("- ").or_else(|| s.strip_prefix("* ")) {
            s = rest.trim_start();
        }
        if s == before {
            break;
        }
    }
    s
}

fn is_invalid_triple_subject(subj: &str) -> bool {
    let trimmed = subj.trim().trim_matches(|c: char| !c.is_alphanumeric());
    if trimmed.is_empty() || trimmed.chars().count() > 120 {
        return true;
    }
    if trimmed.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    const INVALID_SUBJECTS: &[&str] = &[
        "i", "me", "my", "mine", "myself",
        "we", "us", "our", "ours",
        "you", "your", "yours",
        "he", "him", "his",
        "she", "her", "hers",
        "it", "its",
        "they", "them", "their", "theirs",
        "this", "that", "these", "those",
        "there", "here",
        "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
        "someone", "somebody", "something",
        "anyone", "anybody", "anything",
        "everyone", "everybody", "everything",
        "nobody", "nothing",
        "user", "assistant", "system", "human", "ai",
        "none", "all", "the", "a", "an",
    ];
    if INVALID_SUBJECTS.contains(&lower.as_str()) {
        return true;
    }
    // Reject conversational/interrogative phrases starting with a 1st/2nd-person pronoun,
    // interrogative, or expletive (e.g. "I think my card", "my card", "what limit").
    const INVALID_FIRST_WORDS: &[&str] = &[
        "i", "my", "we", "our", "you", "your", "there",
        "what", "why", "where", "when", "who", "whom", "whose", "how",
    ];
    let orig_words: Vec<&str> = trimmed.split_whitespace().collect();
    let is_title_case_proper_noun = orig_words.len() >= 2
        && orig_words[1..]
            .iter()
            .all(|w| w.chars().next().is_some_and(|c| c.is_uppercase()));
    if !is_title_case_proper_noun
        && let Some(first) = lower.split_whitespace().next()
        && INVALID_FIRST_WORDS.contains(&first)
    {
        return true;
    }
    false
}

/// When a copula verb connects a bare subject (predicate == "is") to a passive/relational
/// phrase (e.g. "founded in the city of Taipei", "located in the continent of Asia",
/// "married to Amala Paul"), promote the relation into the predicate so distinct relations
/// on the same entity stay multi-valued instead of falsely superseding each other, and the
/// object stays a clean entity name for graph linking.
fn refine_copula_relation(pred: String, rhs: String) -> (String, String) {
    if pred != "is" {
        return (pred, rhs);
    }
    let rhs_lower = rhs.to_ascii_lowercase();
    for (prefix, rel_pred) in COPULA_RELATIONS {
        if rhs_lower.starts_with(prefix) && rhs.len() > prefix.len() {
            let clean_obj = rhs[prefix.len()..].trim().to_string();
            if !clean_obj.is_empty() {
                return ((*rel_pred).to_string(), clean_obj);
            }
        }
    }
    (pred, rhs)
}

fn validated_triple(subj: String, pred: String, obj: String) -> Option<(String, String, String)> {
    if is_invalid_triple_subject(&subj) || pred.is_empty() || obj.is_empty() {
        return None;
    }
    Some((subj, pred, obj))
}

/// Conservative allowlist of predicates whose cardinality is known to be single-valued
/// (scalar settings, functional attributes, or exclusive roles).
/// Unknown, ambiguous, or multi-valued predicates (e.g. `has`, `uses`, `connects_to`,
/// `runs`, `contains`, bare `is`, or arbitrary relations) default to `false` so both
/// facts are preserved unless the caller supplies an explicit `supersedes_fact_id`.
fn is_conflict_diagnostic_predicate(predicate: &str) -> bool {
    if is_supersession_eligible_predicate(predicate) {
        return true;
    }
    let p = predicate.trim().to_ascii_lowercase();
    const EXTRA_SCALAR_ATTRS: &[&str] = &[
        "timeout", "region", "zone", "interval", "duration", "ttl", "quota",
        "retention", "environment", "env", "branch", "leader", "manager",
        "channel", "protocol", "cipher", "replica_count",
    ];
    if EXTRA_SCALAR_ATTRS.contains(&p.as_str()) {
        return true;
    }
    const EXTRA_SUFFIXES: &[&str] = &[
        "_timeout", "_region", "_zone", "_interval", "_duration", "_ttl",
        "_quota", "_retention", "_environment", "_env", "_branch", "_leader",
        "_manager", "_protocol",
    ];
    EXTRA_SUFFIXES.iter().any(|suf| p.ends_with(suf))
}

fn is_supersession_eligible_predicate(predicate: &str) -> bool {
    let p = predicate.trim().to_ascii_lowercase();
    if p.is_empty() {
        return false;
    }
    const EXACT_SINGLE_VALUED: &[&str] = &[
        "power_limit", "driver_version", "driver", "version", "port",
        "status", "state", "mode", "frontend", "backend",
        "owner", "author", "the_author", "ceo", "chief_executive_officer",
        "the_chief_executive_officer", "capital", "the_capital",
        "headquarters", "the_headquarters", "original_language", "the_original_language",
        "founded_in", "founded_by", "born_in", "married_to", "spouse",
        "citizen_of", "affiliated_with", "associated_with", "performed_by",
        "created_by", "written_by", "directed_by", "located_in",
        "headquartered_in", "educated_at", "employed_by", "spoken_in",
        "limit", "cap", "ceiling", "floor", "threshold", "budget",
        "count", "size", "rate", "ratio", "policy", "rule", "schedule",
        "scope", "endpoint", "address", "url", "host", "ip", "model",
        "profile", "default", "tier", "price", "cost", "salary",
        "deadline", "date", "time", "age", "name", "title", "role",
        "location", "city", "country", "religion", "language",
        "description", "target", "fan_floor", "fan_curve",
    ];
    if EXACT_SINGLE_VALUED.contains(&p.as_str()) {
        return true;
    }
    const SINGLE_VALUED_SUFFIXES: &[&str] = &[
        "_limit", "_cap", "_version", "_port", "_status", "_state", "_mode",
        "_url", "_endpoint", "_path", "_dir", "_count", "_rate", "_ratio",
        "_size", "_budget", "_date", "_time", "_name", "_title", "_role",
        "_owner", "_author", "_ceo", "_policy", "_rule", "_schedule", "_scope",
        "_ceiling", "_ceilings", "_floor", "_target", "_address", "_host",
        "_model", "_profile", "_tier", "_price", "_cost", "_deadline",
        "_location", "_city", "_country", "_language", "_religion",
        "_frontend", "_backend", "_driver",
    ];
    if SINGLE_VALUED_SUFFIXES.iter().any(|suf| p.ends_with(suf)) {
        return true;
    }
    const SINGLE_VALUED_PREFIXES: &[&str] = &[
        "current_", "latest_", "primary_", "active_", "default_", "max_", "min_",
    ];
    SINGLE_VALUED_PREFIXES.iter().any(|pre| p.starts_with(pre))
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SupersessionKey {
    Triple(i64, String),
    Copula {
        subject: String,
        verb: &'static str,
        family: &'static str,
    },
}

fn present_copula(statement: &str) -> Option<(&str, &'static str, &str)> {
    let text = strip_statement_prefixes_for_parsing(statement);
    let lower = text.to_ascii_lowercase();
    [" is ", " are "]
        .into_iter()
        .filter_map(|verb| lower.find(verb).map(|idx| (idx, verb)))
        .min()
        .map(|(idx, verb)| (&text[..idx], verb.trim(), &text[idx + verb.len()..]))
}

fn supersession_key(
    subject_id: i64,
    predicate: &str,
    object: &str,
    statement: &str,
) -> Option<(SupersessionKey, String)> {
    if is_passive_event_statement(statement) {
        return None;
    }
    let copula = present_copula(statement);
    if copula.is_some_and(|(_, _, rhs)| {
        copula_complement_head(rhs)
            .split_whitespace()
            .any(|word| {
                ["not", "never", "neither"]
                    .iter()
                    .any(|negation| clause_token(word).eq_ignore_ascii_case(negation))
            })
    }) {
        return None;
    }
    if is_supersession_eligible_predicate(predicate) {
        return Some((
            SupersessionKey::Triple(subject_id, predicate.to_owned()),
            normalize_object_compare(object),
        ));
    }

    // Bare copulas can describe several independent properties of a subject.
    // Match only complete state values from the same mutually exclusive set.
    // Recover the full subject from prose, including for previously indexed triples.
    const STATE_SETS: &[&[&str]] = &[
        &["enabled", "disabled"],
        &["on", "off"],
        &["true", "false"],
        &["active", "inactive"],
        &["open", "closed"],
        &["required", "optional"],
        &["allowed", "denied"],
        &["locked", "unlocked"],
        &["running", "stopped", "paused"],
        &["available", "unavailable"],
        &["online", "offline"],
        &["connected", "disconnected"],
        &["muted", "unmuted"],
        &["approved", "rejected", "pending"],
        &["current", "expired"],
    ];
    let (subject, verb, rhs) = copula?;
    if statement.trim_end().ends_with('?')
        || subject.contains([',', ';', ':', '?', '!'])
        || is_invalid_triple_subject(subject)
    {
        return None;
    }
    let state = normalize_object_compare(rhs);
    let family = STATE_SETS
        .iter()
        .find(|values| values.contains(&state.as_str()))?[0];
    let subject = subject
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    Some((SupersessionKey::Copula { subject, verb, family }, state))
}

fn supersession_roles_allow(older: Option<&str>, newer: Option<&str>) -> bool {
    !(older.is_some_and(|role| role.trim().eq_ignore_ascii_case("user"))
        && newer.is_some_and(|role| role.trim().eq_ignore_ascii_case("assistant")))
}

fn extract_triple_deterministic(
    statement: &str,
    known_entity_lookup: &dyn Fn(&str) -> bool,
) -> Option<(String, String, String)> {
    let trimmed = strip_statement_prefixes_for_parsing(statement);
    if trimmed.is_empty() || trimmed.ends_with('?') {
        return None;
    }

    // Pattern A: "<Subject>: <predicate> = <object>" or "<Subject>: <predicate> is <object>"
    if let Some(colon_idx) = trimmed.find(':') {
        let left = trimmed[..colon_idx].trim();
        let right = trimmed[colon_idx + 1..].trim();
        // Avoid splitting URLs or host:port at the beginning unless left looks like an entity label.
        if !left.is_empty()
            && !right.is_empty()
            && !right.starts_with("//")
            && !left.contains('=')
            && !is_invalid_triple_subject(left)
            && left.split_whitespace().count() <= 4
        {
            if let Some(eq_idx) = right.find('=') {
                let pred = right[..eq_idx].trim();
                let obj = normalize_object_display(&right[eq_idx + 1..]);
                if let Some(t) = validated_triple(left.to_string(), normalize_predicate(pred), obj) {
                    return Some(t);
                }
            }
            for verb in [" is set to ", " set to ", " equals ", " is ", " are "] {
                if let Some(v_idx) = find_case_insensitive_phrase(right, verb) {
                    let pred = right[..v_idx].trim();
                    let obj = normalize_object_display(&right[v_idx + verb.len()..]);
                    if let Some(t) = validated_triple(left.to_string(), normalize_predicate(pred), obj) {
                        return Some(t);
                    }
                }
            }
        }
    }

    // Pattern B: "<Subject> <predicate> = <object>"
    if let Some(eq_idx) = trimmed.find('=') {
        let lhs = trimmed[..eq_idx].trim();
        let rhs = normalize_object_display(&trimmed[eq_idx + 1..]);
        if !lhs.is_empty()
            && !rhs.is_empty()
            && let Some((subj, pred)) = split_subject_and_predicate_from_lhs(lhs, known_entity_lookup)
        {
            let norm_pred = normalize_predicate(&pred);
            if let Some(t) = validated_triple(subj, norm_pred, rhs) {
                return Some(t);
            }
        }
    }

    // Pattern C: Action/relation verbs where full LHS is the subject.
    const ACTION_VERBS: [&str; 20] = [
        " connects to ",
        " routes to ",
        " forwards to ",
        " depends on ",
        " deploys to ",
        " backs up to ",
        " talks to ",
        " listens on ",
        " binds to ",
        " lives on ",
        " resides on ",
        " runs on ",
        " runs ",
        " uses ",
        " hosts ",
        " manages ",
        " owns ",
        " has ",
        " contains ",
        " targets ",
    ];
    for verb in ACTION_VERBS {
        if let Some(idx) = find_case_insensitive_phrase(trimmed, verb) {
            let lhs = trimmed[..idx].trim();
            let rhs = normalize_object_display(&trimmed[idx + verb.len()..]);
            if !lhs.is_empty() && !rhs.is_empty() && lhs.split_whitespace().count() <= 6
                && let Some(t) = validated_triple(lhs.to_string(), normalize_predicate(verb), rhs)
            {
                return Some(t);
            }
        }
    }

    // Pattern D: Copula / assignment verbs.
    const COPULA_VERBS: [&str; 8] = [
        " is set to ",
        " was set to ",
        " set to ",
        " equals ",
        " is ",
        " are ",
        " was ",
        " were ",
    ];
    for verb in COPULA_VERBS {
        if let Some(idx) = find_case_insensitive_phrase(trimmed, verb) {
            let lhs = trimmed[..idx].trim();
            let rhs = normalize_object_display(&trimmed[idx + verb.len()..]);
            if !lhs.is_empty() && !rhs.is_empty() {
                // First check if the copula RHS starts with a known relational phrase
                // (e.g. "Charles Darwin is married to Amala Paul", "Amala Paul is a citizen of Belgium").
                // When so, preserve the full multi-word LHS as the subject entity rather than
                // splitting "Charles Darwin" into ("charles", "darwin").
                if lhs.split_whitespace().count() <= 6 {
                    let (rel_pred, rel_obj) = refine_copula_relation("is".to_string(), rhs.clone());
                    if rel_pred != "is"
                        && let Some(t) = validated_triple(lhs.to_string(), rel_pred, rel_obj)
                    {
                        return Some(t);
                    }
                }
                if matches!(verb, " is " | " are " | " was " | " were ")
                    && is_passive_event_rhs(&rhs)
                {
                    return None;
                }
                if let Some((subj, pred)) =
                    split_subject_and_predicate_from_lhs(lhs, known_entity_lookup)
                {
                    let (refined_pred, refined_rhs) =
                        refine_copula_relation(normalize_predicate(&pred), rhs);
                    if let Some(t) = validated_triple(subj, refined_pred, refined_rhs) {
                        return Some(t);
                    }
                }
            }
        }
    }

    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DiskAnnManifest {
    model: String,
    model_hash: String,
    dim: usize,
    vec_gen: i64,
    segment_file: String,
    vectors_compacted: u64,
    segment_bytes: u64,
}

fn disk_ann_model_hash(model: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(model.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn pack_disk_record_id(record_type: &str, record_id: i64) -> Option<i64> {
    if record_id <= 0 {
        return None;
    }
    match record_type {
        "fact" => Some(record_id),
        "episode" => record_id.checked_neg(),
        _ => None,
    }
}

fn unpack_disk_record_id(packed: i64) -> Option<RecordKey> {
    if packed > 0 {
        Some(RecordKey::Fact(packed))
    } else if packed < 0 {
        packed.checked_neg().map(RecordKey::Episode)
    } else {
        None
    }
}

fn decode_vector_le_bytes(blob: &[u8], dim: usize) -> Option<Vec<f32>> {
    if dim == 0 || blob.len() != dim.saturating_mul(4) {
        return None;
    }
    let mut out = Vec::with_capacity(dim);
    let mut norm_sq = 0.0_f64;
    for chunk in blob.as_chunks::<4>().0 {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return None;
        }
        norm_sq += f64::from(v) * f64::from(v);
        out.push(v);
    }
    if norm_sq <= f64::EPSILON {
        return None;
    }
    Some(out)
}

fn is_safe_segment_filename(name: &str) -> bool {
    if !name.starts_with("seg-") || !name.ends_with(".tseg") || name.contains("..") {
        return false;
    }
    name.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn ensure_private_dir(dir: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(dir) {
        ensure!(
            !meta.file_type().is_symlink() && meta.is_dir(),
            "ann_segments path {} must be a real directory",
            dir.display()
        );
    } else {
        fs::create_dir_all(dir)
            .with_context(|| format!("create ann_segments dir {}", dir.display()))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("chmod 0700 {}", dir.display()))?;
    }
    Ok(())
}

fn read_manifest_file(path: &Path) -> Option<DiskAnnManifest> {
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 64 * 1024 {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    let manifest: DiskAnnManifest = serde_json::from_slice(&bytes).ok()?;
    if manifest.model.trim().is_empty()
        || manifest.dim == 0
        || !is_safe_segment_filename(&manifest.segment_file)
    {
        return None;
    }
    Some(manifest)
}

fn write_manifest_atomic(path: &Path, manifest: &DiskAnnManifest) -> Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("manifest path missing parent"))?;
    let seq = TMP_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
    let tmp_name = format!(
        ".manifest-tmp-{}-{seq}.json",
        std::process::id()
    );
    let tmp_path = parent.join(tmp_name);
    let payload = serde_json::to_vec_pretty(manifest)?;
    {
        let mut file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)
            .with_context(|| format!("create temp manifest {}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        file.write_all(&payload)?;
        file.sync_all()?;
    }
    fs::rename(&tmp_path, path)
        .with_context(|| format!("publish manifest {}", path.display()))?;
    Ok(())
}

type DiskAnnCacheKey = (PathBuf, String, usize, i64);

struct CachedDiskAnn {
    store: crate::ann_disk::DiskSegmentStore,
    synced_vec_gen: i64,
}

struct DiskAnnRegistryEntry {
    cached: Arc<RwLock<CachedDiskAnn>>,
    last_used: u64,
}

struct DiskAnnRegistryState {
    entries: HashMap<DiskAnnCacheKey, DiskAnnRegistryEntry>,
    clock: u64,
}

struct DiskAnnRegistry;

impl DiskAnnRegistry {
    fn global() -> &'static Mutex<DiskAnnRegistryState> {
        static REGISTRY: OnceLock<Mutex<DiskAnnRegistryState>> = OnceLock::new();
        REGISTRY.get_or_init(|| {
            Mutex::new(DiskAnnRegistryState {
                entries: HashMap::new(),
                clock: 0,
            })
        })
    }

    fn get_or_open(
        db_path: &Path,
        manifest: &DiskAnnManifest,
        seg_path: &Path,
        max_ram_bytes: usize,
    ) -> Result<Arc<RwLock<CachedDiskAnn>>> {
        let key: DiskAnnCacheKey = (
            db_path.to_path_buf(),
            manifest.model.clone(),
            manifest.dim,
            manifest.vec_gen,
        );
        {
            let mut reg = Self::global()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let next_clock = reg.clock.saturating_add(1);
            if let Some(entry) = reg.entries.get_mut(&key) {
                entry.last_used = next_clock;
                let cached = Arc::clone(&entry.cached);
                reg.clock = next_clock;
                return Ok(cached);
            }
        }

        // Open and verify .tseg outside the registry mutex so other DBs never stall.
        let seg = crate::ann_disk::DiskSegment::open_with_config(
            seg_path,
            crate::ann_disk::DiskSegmentOpenConfig {
                max_ram_bytes,
                verify_checksum: true,
            },
        )?;
        anyhow::ensure!(
            seg.header().dim as usize == manifest.dim,
            "segment dim {} does not match manifest dim {}",
            seg.header().dim,
            manifest.dim
        );
        let mut store = crate::ann_disk::DiskSegmentStore::new(max_ram_bytes);
        store.set_model(&manifest.model)?;
        store.add_segment(seg)?;
        let fresh = Arc::new(RwLock::new(CachedDiskAnn {
            store,
            synced_vec_gen: manifest.vec_gen,
        }));

        let mut reg = Self::global()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let next_clock = reg.clock.saturating_add(1);
        if let Some(existing) = reg.entries.get_mut(&key) {
            existing.last_used = next_clock;
            let cached = Arc::clone(&existing.cached);
            reg.clock = next_clock;
            return Ok(cached);
        }

        // Drop older generations for the same (db_path, model, dim) immediately.
        reg.entries.retain(|k, _| {
            !(k.0 == key.0 && k.1 == key.1 && k.2 == key.2 && k.3 != key.3)
        });

        while reg.entries.len() >= MAX_CACHED_DISK_STORES {
            if let Some(oldest_key) = reg
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            {
                reg.entries.remove(&oldest_key);
            } else {
                break;
            }
        }

        reg.clock = reg.clock.saturating_add(1);
        let clock = reg.clock;
        reg.entries.insert(
            key,
            DiskAnnRegistryEntry {
                cached: Arc::clone(&fresh),
                last_used: clock,
            },
        );
        Ok(fresh)
    }

    fn invalidate_model(db_path: &Path, model: &str) {
        let mut reg = Self::global()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.entries
            .retain(|k, _| !(k.0 == db_path && k.1 == model));
    }

    fn estimated_ram_bytes_for_db(db_path: &Path) -> usize {
        let handles: Vec<Arc<RwLock<CachedDiskAnn>>> = {
            let reg = Self::global()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            reg.entries
                .iter()
                .filter(|(k, _)| k.0 == db_path)
                .map(|(_, v)| Arc::clone(&v.cached))
                .collect()
        };
        let mut total = 0usize;
        for h in handles {
            if let Ok(guard) = h.read() {
                total = total.saturating_add(guard.store.telemetry().estimated_ram_bytes);
            }
        }
        total
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AuxTablePresence {
    pub has_blocks: bool,
    pub has_vectors: bool,
    pub has_open_foresight: bool,
    pub has_scenes: bool,
    pub has_trajectories: bool,
}

struct PooledConn(Option<Connection>);

impl std::ops::Deref for PooledConn {
    type Target = Connection;
    fn deref(&self) -> &Connection {
        self.0.as_ref().expect("pooled connection active before Drop")
    }
}

impl std::ops::DerefMut for PooledConn {
    fn deref_mut(&mut self) -> &mut Connection {
        self.0.as_mut().expect("pooled connection active before Drop")
    }
}

pub struct MemoryStore {
    oversized_payload_bytes: usize,
    max_payload_bytes: usize,
    conn: PooledConn,
    db_path: PathBuf,
    db_identity: DbFileIdentity,
}

impl MemoryStore {
    pub fn oversized_payload_bytes(&self) -> usize {
        self.oversized_payload_bytes
    }

    fn payload_root(&self) -> Result<&Path> {
        self.db_path
            .parent()
            .context("invalid memory database path")
    }

    pub fn store_payload(&self, req: &StorePayloadRequest) -> Result<StorePayloadResult> {
        validate_label(&req.layer, "layer")?;
        validate_label(&req.corpus, "corpus")?;
        ensure!(!req.content.is_empty(), "payload must not be empty");
        ensure!(
            req.content.len() <= self.max_payload_bytes,
            "payload exceeds max_payload_bytes"
        );
        for (field, value, cap) in [
            ("title", Some(req.title.as_str()), 256),
            (
                "content_type",
                Some(req.content_type.as_str()),
                MAX_LABEL_CHARS,
            ),
            ("source_ref", req.source_ref.as_deref(), MAX_LABEL_CHARS),
            (
                "source_time_basis",
                req.source_time_basis.as_deref(),
                MAX_LABEL_CHARS,
            ),
            ("role", req.role.as_deref(), MAX_LABEL_CHARS),
            ("event_time", req.event_time.as_deref(), MAX_TIMESTAMP_CHARS),
        ] {
            if let Some(value) = value {
                ensure!(
                    !value.trim().is_empty()
                        && value.chars().count() <= cap
                        && !value.chars().any(char::is_control),
                    "invalid payload {field}"
                );
            }
        }
        // The existing policy blocks the whole write. Never hash rejected input
        // or include any caller-provided fields in the rejection audit.
        for value in [
            Some(req.layer.as_str()),
            Some(&req.corpus),
            Some(&req.title),
            Some(&req.content_type),
            req.source_ref.as_deref(),
            req.event_time.as_deref(),
            req.source_time_basis.as_deref(),
            req.role.as_deref(),
            Some(&req.content),
        ]
        .into_iter()
        .flatten()
        {
            if let Err(blocked) = redaction::check_secrets(value) {
                let _ = self.record_audit(
                    "redaction_blocked",
                    "[REDACTED]",
                    "[REDACTED]",
                    "payload:blocked",
                    &format!("Blocked payload write by rule {}", blocked.rule),
                );
                return Err(blocked.into());
            }
        }
        let event_time = req
            .event_time
            .as_deref()
            .map(|t| validate_timestamp(t, "event_time"))
            .transpose()?;
        let bytes = req.content.as_bytes();
        let sha = payload_store::digest(bytes);
        let source = format!("{}{sha}", payload_store::PREFIX);
        let label = req.source_ref.as_deref().unwrap_or(&source);
        ensure!(
            !label.starts_with(payload_store::PREFIX) || label == source,
            "invalid payload source_ref"
        );
        let offsets = payload_store::offsets(&req.content);
        let line_count = offsets.last().context("empty payload")?.line_end;
        let chunk_count = offsets.len();
        let tx = self.begin_immediate_tx()?;
        ensure!(
            !Self::source_withdrawn(&tx, &source, &req.layer, &req.corpus)?,
            "source_ref_tombstoned: cannot resurrect withdrawn source_ref '{source}'"
        );
        let existing = tx
            .query_row(
                "SELECT pointer_episode_id, withdrawn FROM payload_blobs
             WHERE source_ref=?1 AND layer=?2 AND corpus=?3",
                params![source, req.layer, req.corpus],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, bool>(1)?)),
            )
            .optional()?;
        let pointer_episode_id = if let Some((id, withdrawn)) = existing {
            ensure!(!withdrawn, "source_ref_tombstoned: payload withdrawn");
            id
        } else {
            let head: String = req.content.chars().take(512).collect();
            let excerpt = head.lines().take(4).collect::<Vec<_>>().join("\n");
            let max_chunk_pos = chunk_count.saturating_sub(1);
            let mut directory = payload_store::chunk_line_map(&offsets, payload_store::CHUNK_LINE_MAP_CAP)
                .iter()
                .map(|c| format!("{}:L{}-{}", c.chunk_pos, c.line_start, c.line_end))
                .collect::<Vec<_>>()
                .join(", ");
            if chunk_count > payload_store::CHUNK_LINE_MAP_CAP {
                directory.push_str(&format!(", ... ({chunk_count} total chunks)"));
            }
            let summary = format!(
                "{label} | {} bytes, {line_count} lines, {chunk_count} chunks\nSHA-256 {sha}\nChunk index: {directory}\nExpand with memory_expand_span using source_ref {source} (pick targeted chunk_start..chunk_end from 0..{max_chunk_pos}; lines are NOT chunk numbers).\n{excerpt}",
                bytes.len()
            );
            redaction::check_secrets(&summary)?;
            let episode = Self::insert_episode_on(
                &tx,
                &NewEpisode {
                    layer: req.layer.clone(),
                    corpus: req.corpus.clone(),
                    title: req.title.clone(),
                    content: summary,
                    source: source.clone(),
                },
                &source,
            )?;
            tx.execute(
                "UPDATE episodes SET source_ref=?1, event_time=?2, source_time_basis=?3, role=?4 WHERE id=?5",
                params![source, event_time, req.source_time_basis, req.role, episode.id],
            )?;
            tx.execute(
                "INSERT INTO payload_blobs(sha256,source_ref,layer,corpus,title,content_type,
                    total_bytes,line_count,chunk_count,chunk_index_json,pointer_episode_id,
                    created_at,event_time,source_time_basis,role)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",
                params![
                    sha,
                    source,
                    req.layer,
                    req.corpus,
                    episode.title,
                    req.content_type,
                    bytes.len() as i64,
                    line_count as i64,
                    chunk_count as i64,
                    serde_json::to_string(&offsets)?,
                    episode.id,
                    episode.created_at,
                    event_time,
                    req.source_time_basis,
                    req.role
                ],
            )?;
            episode.id
        };
        // Publish only after all SQL has succeeded, while other writers are excluded.
        let deduplicated = payload_store::put(self.payload_root()?, &sha, bytes)?;
        tx.commit()?;
        Ok(StorePayloadResult {
            source_ref: source,
            sha256: sha,
            pointer_episode_id,
            total_bytes: bytes.len(),
            line_count,
            chunk_count,
            deduplicated,
            oversized: bytes.len() >= self.oversized_payload_bytes,
        })
    }

    pub fn read_payload_span(&self, req: &ReadPayloadSpanRequest) -> Result<PayloadSpanResult> {
        validate_label(&req.layer, "layer")?;
        validate_label(&req.corpus, "corpus")?;
        let sha = payload_store::parse_sha(&req.source_ref)?;
        let source = format!("{}{sha}", payload_store::PREFIX);
        let mut result = PayloadSpanResult {
            sha256: sha,
            source_ref: source,
            ..Default::default()
        };
        let tx = self.conn.unchecked_transaction()?;
        let scope = params![result.source_ref, req.layer, req.corpus];
        let tombstoned = Self::source_withdrawn(&tx, &result.source_ref, &req.layer, &req.corpus)?;
        let active = tx.query_row(
            "SELECT withdrawn=0 FROM payload_blobs WHERE source_ref=?1 AND layer=?2 AND corpus=?3",
            scope, |r| r.get::<_, bool>(0),
        ).optional()?;
        if tombstoned || active != Some(true) {
            result.withdrawn = tombstoned || active == Some(false);
            result.status = if result.withdrawn {
                "withdrawn"
            } else {
                "not_found"
            }
            .into();
            result.completeness_status.clone_from(&result.status);
            return Ok(result);
        }
        ensure!(
            req.chunk_end.is_none_or(|end| end >= req.chunk_start),
            "invalid chunk range"
        );
        let (size, lines, count, json) = tx.query_row(
            "SELECT total_bytes,line_count,chunk_count,chunk_index_json FROM payload_blobs
             WHERE source_ref=?1 AND layer=?2 AND corpus=?3",
            scope,
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?, r.get::<_, String>(3)?)),
        )?;
        let size = usize::try_from(size)?;
        let lines = usize::try_from(lines)?;
        let count = usize::try_from(count)?;
        let index: Vec<payload_store::Offset> = serde_json::from_str(&json)?;
        ensure!(
            !index.is_empty() && index.len() == count,
            "invalid payload chunk index"
        );
        result.chunks =
            payload_store::read_chunks(self.payload_root()?, &result.sha256, size, &index, req)?;
        result.total_bytes = size;
        result.total_chunks = count;
        result.line_count = lines;
        result.has_more_before = req.chunk_start > 0;
        result.has_more_after = req.chunk_start.saturating_add(result.chunks.len()) < count;
        result.status = "ok".into();
        result.completeness_status = if result.has_more_before || result.has_more_after {
            "partial"
        } else {
            "complete"
        }
        .into();
        Ok(result)
    }

    // Run after the withdrawal commits, so a rollback can never lose an active blob.
    // Retake the writer lock before counting references to serialize with new scopes.
    fn remove_unreferenced_payload(&self, sha: &str) -> Result<()> {
        let tx = self.begin_immediate_tx()?;
        let referenced: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM payload_blobs WHERE sha256=?1 AND withdrawn=0)",
            [sha],
            |r| r.get(0),
        )?;
        if !referenced {
            payload_store::remove(self.payload_root()?, sha)?;
        }
        tx.commit()?;
        Ok(())
    }
}

impl Drop for MemoryStore {
    fn drop(&mut self) {
        let Some(conn) = self.conn.0.take() else {
            return;
        };
        let live = self.db_identity.is_live()
            && conn.is_autocommit()
            && Self::path_identity(&self.db_path) == self.db_identity;
        if live {
            let mut pool = Self::conn_pool()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let total: usize = pool.values().map(Vec::len).sum();
            if total >= 8 {
                pool.clear();
            }
            let bucket = pool
                .entry((self.db_path.clone(), self.db_identity))
                .or_default();
            if bucket.len() < 2 {
                bucket.push(conn);
                return;
            }
        }
        drop(conn);
    }
}

/// Inputs for [`MemoryStore::diagnose_other_matching_scopes`].
pub(crate) struct CrossScopeProbeInput<'a> {
    pub query: &'a str,
    pub layer: Option<&'a str>,
    pub corpus: Option<&'a str>,
    pub as_of: Option<&'a str>,
    pub strict_valid_time: bool,
    pub selected_texts: &'a [&'a str],
    pub selected_empty: bool,
}

impl MemoryStore {
    fn conn_pool() -> &'static std::sync::Mutex<HashMap<(PathBuf, DbFileIdentity), Vec<Connection>>> {
        #[allow(clippy::type_complexity)]
        static POOL: std::sync::OnceLock<
            std::sync::Mutex<HashMap<(PathBuf, DbFileIdentity), Vec<Connection>>>,
        > = std::sync::OnceLock::new();
        POOL.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
    }

    fn path_identity(path: &Path) -> DbFileIdentity {
        DbFileIdentity::from_path(path)
    }

    fn path_inode(path: &Path) -> u64 {
        Self::path_identity(path).ino
    }

    pub fn db_path(state_root: &Path) -> PathBuf {
        state_root.join("memory_layers.sqlite")
    }

    pub(crate) fn state_root(&self) -> &Path {
        self.db_path.parent().expect("store path includes filename")
    }

    pub fn db_inode(&self) -> u64 {
        self.db_identity.ino
    }

    pub fn db_file_identity(&self) -> DbFileIdentity {
        self.db_identity
    }

    pub fn current_path_identity(&self) -> DbFileIdentity {
        Self::path_identity(&self.db_path)
    }

    fn hot_span_cache_enabled(&self) -> bool {
        let id = self.db_file_identity();
        id.is_live() && self.current_path_identity() == id
    }

    pub fn current_path_inode(&self) -> u64 {
        Self::path_inode(&self.db_path)
    }

    /// Explicitly checkpoint the SQLite WAL file (TRUNCATE mode) for clean shutdown.
    pub fn checkpoint_wal(&self) -> Result<(i64, i64, i64)> {
        let row = self.conn.query_row(
            "PRAGMA wal_checkpoint(TRUNCATE)",
            [],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?)),
        )?;
        Ok(row)
    }

    /// Close all pooled connections for `state_root` and run a final TRUNCATE WAL checkpoint.
    pub fn close_and_checkpoint_pool(state_root: &Path) -> Result<()> {
        let db_path = Self::db_path(state_root);
        {
            let mut pool = Self::conn_pool()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pool.retain(|(p, _), _| p != &db_path);
        }
        if db_path.exists() {
            let conn = Connection::open(&db_path)?;
            conn.busy_timeout(Duration::from_millis(5_000))?;
            let (busy, log, checkpointed): (i64, i64, i64) =
                conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                })?;
            anyhow::ensure!(
                busy == 0,
                "WAL checkpoint busy: {log} frames, {checkpointed} checkpointed"
            );
        }
        Ok(())
    }

    pub fn open_with_config(config: &Config) -> Result<Self> {
        let mut store = Self::open(&config.state_root)?;
        store.oversized_payload_bytes = config.oversized_payload_bytes;
        store.max_payload_bytes = config.max_payload_bytes;
        Ok(store)
    }

    pub fn upload_payload_chunk(
        &self,
        config: &Config,
        req: &crate::payload_upload::PayloadUploadChunkRequest,
    ) -> Result<crate::payload_upload::PayloadUploadChunkResponse> {
        crate::payload_upload::handle_upload_chunk(config, self, req)
    }

    pub fn open(state_root: &Path) -> Result<Self> {
        let db_path = Self::db_path(state_root);
        let existing_identity = Self::path_identity(&db_path);
        if existing_identity.is_live() {
            let pooled = Self::conn_pool()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_mut(&(db_path.clone(), existing_identity))
                .and_then(Vec::pop);
            if let Some(conn) = pooled {
                let ver: i64 = conn
                    .query_row("PRAGMA user_version", [], |r| r.get(0))
                    .unwrap_or(-1);
                if ver == MEMORY_SCHEMA_VERSION && conn.table_exists(None, "payload_blobs")? {
                    return Ok(Self {
                        oversized_payload_bytes: crate::config::default_oversized_payload_bytes(),
                        max_payload_bytes: crate::config::default_max_payload_bytes(),
                        conn: PooledConn(Some(conn)),
                        db_path,
                        db_identity: existing_identity,
                    });
                }
            }
        }
        std::fs::create_dir_all(state_root)
            .with_context(|| format!("create state dir {}", state_root.display()))?;
        let mut conn = Connection::open(&db_path)?;
        conn.busy_timeout(Duration::from_millis(5_000))?;
        // Bound retained pages per pooled connection. The pool outlives requests.
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -5376;",
        )?;

        let user_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        ensure!(user_version <= MEMORY_SCHEMA_VERSION, "unsupported newer memory schema {user_version}");
        if user_version < MEMORY_SCHEMA_VERSION {
            static SCHEMA_INIT_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> =
                std::sync::OnceLock::new();
            let _init_guard = SCHEMA_INIT_LOCK
                .get_or_init(|| std::sync::Mutex::new(()))
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let recheck_ver: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
            if recheck_ver < MEMORY_SCHEMA_VERSION {
                // WAL mode must be set outside a transaction; serialized under SCHEMA_INIT_LOCK.
                conn.execute_batch("PRAGMA journal_mode = WAL;")?;
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let current_ver: i64 = tx.query_row("PRAGMA user_version", [], |r| r.get(0))?;
                if current_ver < MEMORY_SCHEMA_VERSION {
                tx.execute_batch(
                    "CREATE TABLE IF NOT EXISTS layers (
                         name TEXT PRIMARY KEY,
                         created_at TEXT NOT NULL
                     );
                     CREATE TABLE IF NOT EXISTS episodes (
                         id INTEGER PRIMARY KEY AUTOINCREMENT,
                         layer TEXT NOT NULL REFERENCES layers(name),
                         corpus TEXT NOT NULL,
                         title TEXT NOT NULL,
                         content TEXT NOT NULL,
                         source TEXT NOT NULL,
                         created_at TEXT NOT NULL
                     );
                     CREATE TABLE IF NOT EXISTS facts (
                         id INTEGER PRIMARY KEY AUTOINCREMENT,
                         episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
                         layer TEXT NOT NULL REFERENCES layers(name),
                         corpus TEXT NOT NULL,
                         statement TEXT NOT NULL,
                         confidence REAL NOT NULL,
                         status TEXT NOT NULL,
                         valid_from TEXT NOT NULL,
                         valid_until TEXT,
                         ingested_at TEXT NOT NULL,
                         supersedes_fact_id INTEGER REFERENCES facts(id) ON DELETE SET NULL,
                         access_count INTEGER NOT NULL DEFAULT 0,
                         last_accessed_at TEXT NOT NULL
                     );
                     CREATE TABLE IF NOT EXISTS folio_audit (
                         id INTEGER PRIMARY KEY AUTOINCREMENT,
                         ts TEXT NOT NULL,
                         action TEXT NOT NULL,
                         layer TEXT NOT NULL,
                         corpus TEXT NOT NULL,
                         entity_id TEXT NOT NULL,
                         summary TEXT NOT NULL,
                         prev_hash TEXT NOT NULL DEFAULT '',
                         entry_hash TEXT NOT NULL DEFAULT ''
                     );
                     CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(title, content);
                     CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(statement);
                     CREATE TABLE IF NOT EXISTS memory_vectors (
                         record_type TEXT NOT NULL,
                         record_id INTEGER NOT NULL,
                         model TEXT NOT NULL,
                         dim INTEGER NOT NULL,
                         vector BLOB NOT NULL,
                         PRIMARY KEY(record_type, record_id)
                     );
                     CREATE TABLE IF NOT EXISTS entities (
                         id INTEGER PRIMARY KEY AUTOINCREMENT,
                         canonical_name TEXT NOT NULL UNIQUE,
                         display_name TEXT NOT NULL,
                         created_at TEXT NOT NULL
                     );
                     CREATE TABLE IF NOT EXISTS entity_aliases (
                         alias TEXT PRIMARY KEY,
                         entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE
                     );
                     CREATE TABLE IF NOT EXISTS fact_entities (
                         fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
                         entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                         role TEXT NOT NULL,
                         PRIMARY KEY(fact_id, entity_id, role)
                     );
                     CREATE TABLE IF NOT EXISTS fact_triples (
                         fact_id INTEGER PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
                         subject_entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                         predicate TEXT NOT NULL,
                         object_value TEXT NOT NULL
                     );
                     CREATE TABLE IF NOT EXISTS entity_vectors (
                         entity_id INTEGER PRIMARY KEY REFERENCES entities(id) ON DELETE CASCADE,
                         model TEXT NOT NULL,
                         dim INTEGER NOT NULL,
                         vector BLOB NOT NULL
                     );
                     CREATE TABLE IF NOT EXISTS entity_synonym_edges (
                         entity_a INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                         entity_b INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                         similarity REAL NOT NULL,
                         source TEXT NOT NULL,
                         PRIMARY KEY(entity_a, entity_b)
                     );
                     CREATE TABLE IF NOT EXISTS memory_blocks (
                         namespace TEXT NOT NULL,
                         block_key TEXT NOT NULL,
                         content TEXT NOT NULL,
                         max_chars INTEGER NOT NULL,
                         version INTEGER NOT NULL DEFAULT 1,
                         updated_at TEXT NOT NULL,
                         PRIMARY KEY(namespace, block_key)
                     );
                     CREATE INDEX IF NOT EXISTS idx_episodes_layer_corpus ON episodes(layer, corpus);
                     CREATE INDEX IF NOT EXISTS idx_episodes_title ON episodes(title);
                     CREATE INDEX IF NOT EXISTS idx_episodes_corpus_layer_title ON episodes(corpus, layer, title);
                     CREATE INDEX IF NOT EXISTS idx_facts_layer_corpus ON facts(layer, corpus);
                     CREATE INDEX IF NOT EXISTS idx_facts_validity ON facts(valid_from, valid_until);
                     CREATE INDEX IF NOT EXISTS idx_facts_episode ON facts(episode_id);
                     CREATE INDEX IF NOT EXISTS idx_facts_supersedes ON facts(supersedes_fact_id);
                     CREATE INDEX IF NOT EXISTS idx_memory_vectors_type_dim ON memory_vectors(record_type, dim);
                     CREATE TABLE IF NOT EXISTS memory_meta (
                         key TEXT PRIMARY KEY,
                         val INTEGER NOT NULL DEFAULT 0
                     );
                     INSERT OR IGNORE INTO memory_meta(key, val) VALUES ('vec_gen', 0);
                 INSERT OR IGNORE INTO memory_meta(key, val) VALUES ('store_gen', 0);
                     CREATE TABLE IF NOT EXISTS memory_vector_delta (
                         seq INTEGER PRIMARY KEY AUTOINCREMENT,
                         vec_gen INTEGER NOT NULL,
                         record_type TEXT NOT NULL,
                         record_id INTEGER NOT NULL,
                         model TEXT NOT NULL,
                         dim INTEGER NOT NULL,
                         op TEXT NOT NULL
                     );
                     CREATE INDEX IF NOT EXISTS idx_memory_vectors_model_dim ON memory_vectors(model, dim);
                     CREATE INDEX IF NOT EXISTS idx_mvd_model_dim_gen ON memory_vector_delta(model, dim, vec_gen);
                     CREATE INDEX IF NOT EXISTS idx_fact_entities_entity ON fact_entities(entity_id);
                     CREATE INDEX IF NOT EXISTS idx_fact_triples_subj_pred ON fact_triples(subject_entity_id, predicate);
                     CREATE INDEX IF NOT EXISTS idx_entity_vectors_model_dim ON entity_vectors(model, dim);
                     CREATE INDEX IF NOT EXISTS idx_entity_synonym_b ON entity_synonym_edges(entity_b);
                     CREATE INDEX IF NOT EXISTS idx_memory_blocks_ns ON memory_blocks(namespace);",
                )?;
                let now = canonical_utc_rfc3339(Utc::now());
                for layer in DEFAULT_LAYERS {
                    tx.execute(
                        "INSERT OR IGNORE INTO layers(name, created_at) VALUES (?1, ?2)",
                        params![layer, now],
                    )?;
                }

                // One-time idempotent FTS5 backfill for pre-existing databases.
                let ep_count: i64 =
                    tx.query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0))?;
                let ep_fts_count: i64 =
                    tx.query_row("SELECT COUNT(*) FROM episodes_fts", [], |r| r.get(0))?;
                if ep_fts_count < ep_count {
                    tx.execute(
                        "INSERT INTO episodes_fts(rowid, title, content)
                         SELECT e.id, e.title, e.content FROM episodes e
                         WHERE NOT EXISTS (SELECT 1 FROM episodes_fts ft WHERE ft.rowid = e.id)",
                        [],
                    )?;
                }

                let fact_count: i64 =
                    tx.query_row("SELECT COUNT(*) FROM facts", [], |r| r.get(0))?;
                let fact_fts_count: i64 =
                    tx.query_row("SELECT COUNT(*) FROM facts_fts", [], |r| r.get(0))?;
                if fact_fts_count < fact_count {
                    tx.execute(
                        "INSERT INTO facts_fts(rowid, statement)
                         SELECT f.id, f.statement FROM facts f
                         WHERE NOT EXISTS (SELECT 1 FROM facts_fts ft WHERE ft.rowid = f.id)",
                        [],
                    )?;
                }

                // One-time entity-graph backfill for legacy databases upgraded from user_version < 2.
                if current_ver < 2 && fact_count > 0 {
                    let fe_count: i64 =
                        tx.query_row("SELECT COUNT(*) FROM fact_entities", [], |r| r.get(0))?;
                    if fe_count == 0 {
                        let existing: Vec<(i64, String)> = {
                            let mut stmt =
                                tx.prepare("SELECT id, statement FROM facts ORDER BY id ASC")?;
                            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                                .collect::<std::result::Result<Vec<_>, _>>()?
                        };
                        for (fid, statement) in existing {
                            let _ = Self::index_fact_entities_and_triple_on(
                                &tx, fid, &statement, None, None, None, &[],
                            );
                        }
                    }
                }

                if current_ver < 3 {
                    let ts_rows: Vec<(i64, String, Option<String>)> = {
                        let mut stmt = tx.prepare(
                            "SELECT id, valid_from, valid_until FROM facts ORDER BY id ASC",
                        )?;
                        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                            .collect::<std::result::Result<Vec<_>, _>>()?
                    };
                    for (fid, vf, vu) in ts_rows {
                        let new_vf = DateTime::parse_from_rfc3339(&vf)
                            .map(|d| canonical_utc_rfc3339(d.with_timezone(&Utc)))
                            .unwrap_or_else(|_| vf.clone());
                        let new_vu = vu.as_ref().map(|s| {
                            DateTime::parse_from_rfc3339(s)
                                .map(|d| canonical_utc_rfc3339(d.with_timezone(&Utc)))
                                .unwrap_or_else(|_| s.clone())
                        });
                        if new_vf != vf || new_vu != vu {
                            tx.execute(
                                "UPDATE facts SET valid_from = ?1, valid_until = ?2 WHERE id = ?3",
                                params![new_vf, new_vu, fid],
                            )?;
                        }
                    }
                }

                    if current_ver < 7 {
                        tx.execute_batch(
                            "DROP TRIGGER IF EXISTS trg_mv_ins;
                             DROP TRIGGER IF EXISTS trg_mv_upd;
                             DROP TRIGGER IF EXISTS trg_mv_del;
                             DROP TRIGGER IF EXISTS trg_facts_del;
                             DROP TRIGGER IF EXISTS trg_episodes_del;
                             CREATE TRIGGER trg_mv_ins AFTER INSERT ON memory_vectors
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'vec_gen';
                                 INSERT INTO memory_vector_delta(vec_gen, record_type, record_id, model, dim, op)
                                 SELECT val, NEW.record_type, NEW.record_id, NEW.model, NEW.dim, 'upsert'
                                 FROM memory_meta WHERE key = 'vec_gen';
                             END;
                             CREATE TRIGGER trg_mv_upd AFTER UPDATE ON memory_vectors
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'vec_gen';
                                 INSERT INTO memory_vector_delta(vec_gen, record_type, record_id, model, dim, op)
                                 SELECT val, NEW.record_type, NEW.record_id, NEW.model, NEW.dim, 'upsert'
                                 FROM memory_meta WHERE key = 'vec_gen';
                             END;
                             CREATE TRIGGER trg_mv_del AFTER DELETE ON memory_vectors
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'vec_gen';
                                 INSERT INTO memory_vector_delta(vec_gen, record_type, record_id, model, dim, op)
                                 SELECT val, OLD.record_type, OLD.record_id, OLD.model, OLD.dim, 'delete'
                                 FROM memory_meta WHERE key = 'vec_gen';
                             END;
                             CREATE TRIGGER trg_facts_del AFTER DELETE ON facts
                             BEGIN
                                 DELETE FROM memory_vectors WHERE record_type = 'fact' AND record_id = OLD.id;
                                 DELETE FROM facts_fts WHERE rowid = OLD.id;
                             END;
                             CREATE TRIGGER trg_episodes_del AFTER DELETE ON episodes
                             BEGIN
                                 DELETE FROM memory_vectors WHERE record_type = 'episode' AND record_id = OLD.id;
                                 DELETE FROM episodes_fts WHERE rowid = OLD.id;
                             END;",
                        )?;
                    }
                    if current_ver < 8 {
                        tx.execute_batch(
                            "INSERT OR IGNORE INTO memory_meta(key, val) VALUES ('store_gen', 0);
                             DROP TRIGGER IF EXISTS trg_sgen_facts_ins;
                             DROP TRIGGER IF EXISTS trg_sgen_facts_upd;
                             DROP TRIGGER IF EXISTS trg_sgen_facts_del;
                             DROP TRIGGER IF EXISTS trg_sgen_episodes_ins;
                             DROP TRIGGER IF EXISTS trg_sgen_episodes_upd;
                             DROP TRIGGER IF EXISTS trg_sgen_episodes_del;
                             DROP TRIGGER IF EXISTS trg_sgen_blocks_ins;
                             DROP TRIGGER IF EXISTS trg_sgen_blocks_upd;
                             DROP TRIGGER IF EXISTS trg_sgen_blocks_del;
                             DROP TRIGGER IF EXISTS trg_sgen_mv_ins;
                             DROP TRIGGER IF EXISTS trg_sgen_mv_upd;
                             DROP TRIGGER IF EXISTS trg_sgen_mv_del;
                             CREATE TRIGGER trg_sgen_facts_ins AFTER INSERT ON facts
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_facts_upd
                             AFTER UPDATE OF episode_id, layer, corpus, statement, confidence, status, valid_from, valid_until, supersedes_fact_id ON facts
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_facts_del AFTER DELETE ON facts
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_episodes_ins AFTER INSERT ON episodes
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_episodes_upd AFTER UPDATE ON episodes
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_episodes_del AFTER DELETE ON episodes
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_blocks_ins AFTER INSERT ON memory_blocks
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_blocks_upd AFTER UPDATE ON memory_blocks
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_blocks_del AFTER DELETE ON memory_blocks
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_mv_ins AFTER INSERT ON memory_vectors
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_mv_upd AFTER UPDATE ON memory_vectors
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;
                             CREATE TRIGGER trg_sgen_mv_del AFTER DELETE ON memory_vectors
                             BEGIN
                                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
                             END;",
                        )?;
                    }
                    crate::ledger::ensure_ledger_columns(&tx)?;
                    tx.pragma_update(None, "user_version", MEMORY_SCHEMA_VERSION)?;
                }
                tx.commit()?;
            }
        }

        {
            let db_identity = Self::path_identity(&db_path);
            static READY_DBS: std::sync::OnceLock<
                std::sync::Mutex<HashSet<(PathBuf, DbFileIdentity)>>,
            > = std::sync::OnceLock::new();
            let ready_key = (db_path.clone(), db_identity);
            let already_ready = db_identity.is_live()
                && user_version >= MEMORY_SCHEMA_VERSION
                && READY_DBS
                    .get_or_init(|| std::sync::Mutex::new(HashSet::new()))
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .contains(&ready_key);
            if !already_ready {
                crate::scenes::ensure_scenes_schema(&conn)?;
                Self::ensure_scene_store_gen_triggers(&conn)?;
                Self::ensure_track_b_side_tables(&conn)?;
                if db_identity.is_live() {
                    let mut g = READY_DBS
                        .get_or_init(|| std::sync::Mutex::new(HashSet::new()))
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if g.len() >= 256 {
                        g.clear();
                    }
                    g.insert(ready_key);
                }
            }
        }

        // Additive for existing version 8 databases, including those already in READY_DBS.
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS payload_blobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sha256 TEXT NOT NULL,
                source_ref TEXT NOT NULL,
                layer TEXT NOT NULL,
                corpus TEXT NOT NULL,
                title TEXT NOT NULL,
                content_type TEXT NOT NULL DEFAULT 'text/plain',
                total_bytes INTEGER NOT NULL,
                line_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                chunk_index_json TEXT NOT NULL,
                pointer_episode_id INTEGER,
                created_at TEXT NOT NULL,
                event_time TEXT,
                source_time_basis TEXT,
                role TEXT,
                withdrawn INTEGER NOT NULL DEFAULT 0,
                UNIQUE(source_ref, layer, corpus)
             );
             CREATE INDEX IF NOT EXISTS idx_payload_blobs_sha256 ON payload_blobs(sha256);",
        )?;
        let db_identity = Self::path_identity(&db_path);
        Ok(Self {
            oversized_payload_bytes: crate::config::default_oversized_payload_bytes(),
            max_payload_bytes: crate::config::default_max_payload_bytes(),
            conn: PooledConn(Some(conn)),
            db_path,
            db_identity,
        })
    }

    fn ensure_track_b_side_tables(conn: &Connection) -> Result<()> {
        // Fast read-only check so repeated open() on 25K benchmarks takes microseconds with zero writes.
        let side_tables: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master
                 WHERE type = 'table' AND name IN ('event_identities', 'event_tombstones', 'v06_sources', 'pending_embeddings')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if side_tables == 4 {
            return Ok(());
        }
        static TRACK_B_INIT_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> =
            std::sync::OnceLock::new();
        let _guard = TRACK_B_INIT_LOCK
            .get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let recheck: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master
                 WHERE type = 'table' AND name IN ('event_identities', 'event_tombstones', 'v06_sources', 'pending_embeddings')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if recheck == 4 {
            return Ok(());
        }
        // Serialize additive migration across HTTP and independent MCP processes.
        let tx = rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
        let mut ep_cols: HashSet<String> = HashSet::new();
        {
            let mut stmt = conn.prepare("PRAGMA table_info(episodes)")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
            for c in rows.flatten() {
                ep_cols.insert(c);
            }
        }
        for (col, ddl) in [
            ("producer_id", "ALTER TABLE episodes ADD COLUMN producer_id TEXT"),
            ("event_id", "ALTER TABLE episodes ADD COLUMN event_id TEXT"),
            ("revision", "ALTER TABLE episodes ADD COLUMN revision INTEGER"),
            ("chunk_pos", "ALTER TABLE episodes ADD COLUMN chunk_pos INTEGER"),
            ("event_order", "ALTER TABLE episodes ADD COLUMN event_order INTEGER"),
            ("event_time", "ALTER TABLE episodes ADD COLUMN event_time TEXT"),
            ("source_ref", "ALTER TABLE episodes ADD COLUMN source_ref TEXT"),
            ("source_time_basis", "ALTER TABLE episodes ADD COLUMN source_time_basis TEXT"),
            ("role", "ALTER TABLE episodes ADD COLUMN role TEXT"),
        ] {
            if !ep_cols.contains(col) {
                tx.execute(ddl, [])?;
            }
        }
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS event_identities (
                 producer_id TEXT NOT NULL,
                 event_id TEXT NOT NULL,
                 revision INTEGER NOT NULL DEFAULT 0,
                 chunk_pos INTEGER NOT NULL DEFAULT 0,
                 episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
                 payload_digest TEXT NOT NULL,
                 created_at TEXT NOT NULL,
                 PRIMARY KEY (producer_id, event_id, revision, chunk_pos)
             );
             CREATE INDEX IF NOT EXISTS idx_event_identities_ep ON event_identities(episode_id);
             CREATE TABLE IF NOT EXISTS event_tombstones (
                 producer_id TEXT NOT NULL,
                 event_id TEXT NOT NULL,
                 reason TEXT,
                 withdrawn_at TEXT NOT NULL,
                 PRIMARY KEY (producer_id, event_id)
             );
             CREATE TABLE IF NOT EXISTS source_ref_tombstones (
                 source_ref TEXT NOT NULL,
                 scope_layer TEXT NOT NULL DEFAULT '',
                 scope_corpus TEXT NOT NULL DEFAULT '',
                 reason TEXT,
                 withdrawn_at TEXT NOT NULL,
                 PRIMARY KEY (source_ref, scope_layer, scope_corpus)
             );
             CREATE TABLE IF NOT EXISTS pending_embeddings (
                 record_type TEXT NOT NULL CHECK(record_type IN ('episode', 'fact', 'entity')),
                 record_id INTEGER NOT NULL,
                 model TEXT NOT NULL,
                 attempts INTEGER NOT NULL DEFAULT 1,
                 last_error TEXT NOT NULL DEFAULT 'transient_none',
                 updated_at TEXT NOT NULL,
                 PRIMARY KEY (record_type, record_id, model)
             );
             CREATE INDEX IF NOT EXISTS idx_pending_embeddings_model
                 ON pending_embeddings(model, attempts, record_id);
             CREATE TABLE IF NOT EXISTS v06_sources (
                 episode_id INTEGER PRIMARY KEY REFERENCES episodes(id) ON DELETE CASCADE,
                 withdrawn INTEGER NOT NULL CHECK(withdrawn IN (0,1))
             );
             CREATE TRIGGER IF NOT EXISTS v06_source_insert AFTER INSERT ON v06_sources
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;
             CREATE TRIGGER IF NOT EXISTS v06_source_update AFTER UPDATE ON v06_sources
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;
             CREATE TRIGGER IF NOT EXISTS v06_no_append BEFORE INSERT ON facts
             WHEN EXISTS(SELECT 1 FROM v06_sources WHERE episode_id = NEW.episode_id AND withdrawn=1)
             BEGIN
                 SELECT RAISE(ABORT, 'withdrawn source');
             END;
             CREATE TRIGGER IF NOT EXISTS v06_hide_deleted_parent BEFORE DELETE ON facts
             BEGIN
                 INSERT OR IGNORE INTO v06_sources(episode_id,withdrawn)
                     SELECT id,0 FROM episodes WHERE id=OLD.episode_id;
             END;
             CREATE VIEW IF NOT EXISTS v06_parents AS
                SELECT e.* FROM episodes e
                WHERE NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id=e.id)
                  AND NOT EXISTS(SELECT 1 FROM facts f WHERE f.episode_id=e.id AND f.status!='active');
             CREATE INDEX IF NOT EXISTS idx_v06_event_time ON episodes(event_time)
                 WHERE event_time IS NOT NULL;
             CREATE INDEX IF NOT EXISTS idx_v06_facts_valid_until ON facts(valid_until)
                 WHERE valid_until IS NOT NULL;
             -- P1 removed the FTS row even for unkeyed withdrawals. Quarantine
             -- ambiguous missing rows as well. Never reconstruct the source from a vector.
             INSERT OR IGNORE INTO v06_sources(episode_id,withdrawn)
               SELECT e.id,1 FROM episodes e
               WHERE EXISTS (SELECT 1 FROM event_tombstones t
                  WHERE t.producer_id=e.producer_id AND t.event_id=e.event_id)
                  OR NOT EXISTS (SELECT 1 FROM episodes_fts ft WHERE ft.rowid=e.id);
             UPDATE facts SET status='retracted'
               WHERE episode_id IN (SELECT episode_id FROM v06_sources WHERE withdrawn=1)
                 AND status!='retracted';",
        )?;
        tx.commit()?;
        Ok(())
    }

    fn ensure_scene_store_gen_triggers(conn: &Connection) -> Result<()> {
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger' AND name IN (
                'trg_sgen_foresight_ins', 'trg_sgen_foresight_upd', 'trg_sgen_foresight_del',
                'trg_sgen_scenes_ins', 'trg_sgen_scenes_upd', 'trg_sgen_scenes_del',
                'trg_sgen_trajectories_ins', 'trg_sgen_trajectories_upd', 'trg_sgen_trajectories_del'
            )",
            [],
            |r| r.get(0),
        )?;
        if count == 9 {
            return Ok(());
        }
        let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
        tx.execute_batch(
            "INSERT OR IGNORE INTO memory_meta(key, val) VALUES ('store_gen', 0);
             CREATE TRIGGER IF NOT EXISTS trg_sgen_foresight_ins AFTER INSERT ON foresight_states
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;
             CREATE TRIGGER IF NOT EXISTS trg_sgen_foresight_upd AFTER UPDATE ON foresight_states
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;
             CREATE TRIGGER IF NOT EXISTS trg_sgen_foresight_del AFTER DELETE ON foresight_states
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;
             CREATE TRIGGER IF NOT EXISTS trg_sgen_scenes_ins AFTER INSERT ON mem_scenes
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;
             CREATE TRIGGER IF NOT EXISTS trg_sgen_scenes_upd AFTER UPDATE ON mem_scenes
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;
             CREATE TRIGGER IF NOT EXISTS trg_sgen_scenes_del AFTER DELETE ON mem_scenes
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;
             CREATE TRIGGER IF NOT EXISTS trg_sgen_trajectories_ins AFTER INSERT ON agent_trajectories
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;
             CREATE TRIGGER IF NOT EXISTS trg_sgen_trajectories_upd AFTER UPDATE ON agent_trajectories
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;
             CREATE TRIGGER IF NOT EXISTS trg_sgen_trajectories_del AFTER DELETE ON agent_trajectories
             BEGIN
                 UPDATE memory_meta SET val = val + 1 WHERE key = 'store_gen';
             END;",
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Monotonic generation counter bumped atomically by SQLite triggers across
    /// `facts` (excluding read-only `touch_facts` access counters), `episodes`,
    /// `memory_blocks`, `foresight_states`, `mem_scenes`, `agent_trajectories`,
    /// and `memory_vectors`.
    pub fn store_gen(&self) -> Result<i64> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT val FROM memory_meta WHERE key = 'store_gen'")?;
        let sgen: i64 = stmt.query_row([], |r| r.get(0)).optional()?.unwrap_or(0);
        Ok(sgen)
    }

    /// Generation-cached exact presence flags for auxiliary tables (`memory_blocks`,
    /// `memory_vectors`, `foresight_states`, `mem_scenes`, `agent_trajectories`),
    /// all of which maintain `trg_sgen_*` triggers on insert/update/delete.
    pub fn aux_table_presence(&self, store_gen: i64) -> Result<AuxTablePresence> {
        #[allow(clippy::type_complexity)]
        static AUX_CACHE: std::sync::OnceLock<
            std::sync::Mutex<HashMap<(PathBuf, DbFileIdentity, i64), AuxTablePresence>>,
        > = std::sync::OnceLock::new();
        let key = (self.db_path.clone(), self.db_identity, store_gen);
        {
            let guard = AUX_CACHE
                .get_or_init(|| std::sync::Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&hit) = guard.get(&key) {
                return Ok(hit);
            }
        }
        let mut stmt = self.conn.prepare_cached(
            "SELECT
                EXISTS(SELECT 1 FROM memory_blocks LIMIT 1),
                EXISTS(SELECT 1 FROM memory_vectors LIMIT 1),
                EXISTS(SELECT 1 FROM foresight_states WHERE status = 'open' LIMIT 1),
                EXISTS(SELECT 1 FROM mem_scenes LIMIT 1),
                EXISTS(SELECT 1 FROM agent_trajectories LIMIT 1)",
        )?;
        let pres = stmt.query_row([], |r| {
            Ok(AuxTablePresence {
                has_blocks: r.get(0)?,
                has_vectors: r.get(1)?,
                has_open_foresight: r.get(2)?,
                has_scenes: r.get(3)?,
                has_trajectories: r.get(4)?,
            })
        })?;
        {
            let mut guard = AUX_CACHE
                .get_or_init(|| std::sync::Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.len() >= 512 {
                guard.clear();
            }
            guard.insert(key, pres);
        }
        Ok(pres)
    }

    fn begin_immediate_tx(&self) -> Result<rusqlite::Transaction<'_>> {
        rusqlite::Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)
            .map_err(Into::into)
    }

    pub fn is_source_ref_tombstoned(
        &self,
        source_ref: &str,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<bool> {
        self.conn.query_row(
            "SELECT EXISTS(
                 SELECT 1 FROM source_ref_tombstones
                 WHERE source_ref = ?1
                   AND (?2 IS NULL OR scope_layer = '' OR scope_layer = ?2)
                   AND (?3 IS NULL OR scope_corpus = '' OR scope_corpus = ?3)
             )",
            params![source_ref, layer, corpus],
            |row| row.get(0),
        )
        .map_err(Into::into)
    }

    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    pub fn proactive_context_signals(
        &self,
        query: &str,
        corpus: Option<&str>,
        as_of: Option<&str>,
        limit: usize,
    ) -> Result<crate::scenes::ProactiveContextSignals> {
        crate::scenes::proactive_context_signals(&self.conn, query, corpus, as_of, limit)
    }

    fn record_audit_on(
        conn: &Connection,
        action: &str,
        layer: &str,
        corpus: &str,
        entity_id: &str,
        summary: &str,
    ) -> Result<()> {
        let now = canonical_utc_rfc3339(Utc::now());
        let safe_action: String = action.chars().take(64).collect();
        let safe_layer: String = layer.chars().take(MAX_LABEL_CHARS).collect();
        let safe_corpus: String = corpus.chars().take(MAX_LABEL_CHARS).collect();
        let safe_entity_id: String = entity_id.chars().take(MAX_LABEL_CHARS).collect();
        let safe_summary: String = summary.chars().take(240).collect();
        let _ = crate::ledger::append_audit_entry(
            conn,
            &now,
            &safe_action,
            &safe_layer,
            &safe_corpus,
            &safe_entity_id,
            &safe_summary,
        )?;
        Ok(())
    }

    pub fn record_audit(
        &self,
        action: &str,
        layer: &str,
        corpus: &str,
        entity_id: &str,
        summary: &str,
    ) -> Result<()> {
        Self::record_audit_on(&self.conn, action, layer, corpus, entity_id, summary)
    }

    pub fn verify_ledger(&self) -> Result<crate::ledger::LedgerVerification> {
        crate::ledger::verify_ledger(&self.conn)
    }

    pub fn list_layers(&self) -> Result<Vec<LayerSummary>> {
        let mut stmt = self.conn.prepare(
            "SELECT l.name,
                    (SELECT COUNT(*) FROM episodes e WHERE e.layer = l.name),
                    (SELECT COUNT(*) FROM facts f WHERE f.layer = l.name)
             FROM layers l
             ORDER BY l.name ASC",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok(LayerSummary {
                    name: r.get(0)?,
                    episodes: r.get(1)?,
                    facts: r.get(2)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn has_vectors(&self) -> Result<bool> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT EXISTS(SELECT 1 FROM memory_vectors LIMIT 1)")?;
        let exists: bool = stmt.query_row([], |r| r.get(0))?;
        Ok(exists)
    }

    pub fn set_vector(
        &self,
        record_type: &str,
        record_id: i64,
        model: &str,
        vec: &[f32],
    ) -> Result<()> {
        ensure!(
            matches!(record_type, "episode" | "fact"),
            "record_type must be episode or fact"
        );
        ensure!(!model.trim().is_empty(), "model must not be empty");
        ensure!(
            !vec.is_empty() && vec.iter().all(|x| x.is_finite()),
            "vector must be non-empty and finite"
        );
        let model_trimmed = model.trim();
        let prev_space: Option<(String, i64)> = self
            .conn
            .query_row(
                "SELECT model, dim FROM memory_vectors WHERE record_type = ?1 AND record_id = ?2",
                params![record_type, record_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let blob = encode_vector(vec);
        self.conn.execute(
            "INSERT OR REPLACE INTO memory_vectors(record_type, record_id, model, dim, vector)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![record_type, record_id, model_trimmed, vec.len() as i64, blob],
        )?;
        let _ = self.conn.execute(
            "DELETE FROM pending_embeddings WHERE record_type = ?1 AND record_id = ?2 AND model = ?3",
            params![record_type, record_id, model_trimmed],
        );
        let key_type = if record_type == "episode" {
            crate::ann::RECORD_TYPE_EPISODE
        } else {
            crate::ann::RECORD_TYPE_FACT
        };
        if let Some((old_model, old_dim)) = prev_space
            && (old_model != model_trimmed || old_dim != vec.len() as i64)
            && let Ok(old_dim_usize) = usize::try_from(old_dim)
            && old_dim_usize > 0
        {
            crate::ann::AnnRegistry::remove_if_loaded(
                &self.db_path,
                old_dim_usize,
                &old_model,
                (key_type, record_id),
            );
            if let Ok(old_fp) = self.vector_fingerprint_for_model(&old_model, old_dim) {
                crate::ann::AnnRegistry::update_fingerprint(
                    &self.db_path,
                    old_dim_usize,
                    &old_model,
                    old_fp,
                );
            }
        }
        crate::ann::AnnRegistry::upsert_if_loaded(
            &self.db_path,
            vec.len(),
            model_trimmed,
            (key_type, record_id),
            vec,
        );
        if let Ok(fp) = self.vector_fingerprint_for_model(model_trimmed, vec.len() as i64) {
            crate::ann::AnnRegistry::update_fingerprint(&self.db_path, vec.len(), model_trimmed, fp);
        }
        Ok(())
    }

    /// Write multiple record vectors in one atomic SQLite transaction and
    /// refresh the in-memory ANN registry once at the end.
    pub fn set_vectors_batch(&self, items: &[(&str, i64, &str, &[f32])]) -> Result<usize> {
        if items.is_empty() {
            return Ok(0);
        }
        for &(record_type, _, model, vec) in items {
            ensure!(
                matches!(record_type, "episode" | "fact"),
                "record_type must be episode or fact"
            );
            ensure!(!model.trim().is_empty(), "model must not be empty");
            ensure!(
                !vec.is_empty() && vec.iter().all(|x| x.is_finite()),
                "vector must be non-empty and finite"
            );
        }
        let tx = self.begin_immediate_tx()?;
        let mut moved_keys: Vec<(u8, i64, String, usize)> = Vec::new();
        {
            let mut prev_stmt = tx.prepare(
                "SELECT model, dim FROM memory_vectors WHERE record_type = ?1 AND record_id = ?2",
            )?;
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO memory_vectors(record_type, record_id, model, dim, vector)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            let mut clear_pending_stmt = tx.prepare(
                "DELETE FROM pending_embeddings WHERE record_type = ?1 AND record_id = ?2 AND model = ?3",
            )?;
            for &(record_type, record_id, model, vec) in items {
                let model_trimmed = model.trim();
                let prev: Option<(String, i64)> = prev_stmt
                    .query_row(params![record_type, record_id], |r| Ok((r.get(0)?, r.get(1)?)))
                    .optional()?;
                if let Some((old_model, old_dim)) = prev
                    && (old_model != model_trimmed || old_dim != vec.len() as i64)
                    && let Ok(old_dim_usize) = usize::try_from(old_dim)
                    && old_dim_usize > 0
                {
                    let key_type = if record_type == "episode" {
                        crate::ann::RECORD_TYPE_EPISODE
                    } else {
                        crate::ann::RECORD_TYPE_FACT
                    };
                    moved_keys.push((key_type, record_id, old_model, old_dim_usize));
                }
                let blob = encode_vector(vec);
                stmt.execute(params![
                    record_type,
                    record_id,
                    model_trimmed,
                    vec.len() as i64,
                    blob
                ])?;
                let _ = clear_pending_stmt.execute(params![record_type, record_id, model_trimmed]);
            }
        }
        tx.commit()?;
        let mut spaces_seen: HashSet<(String, usize)> = HashSet::new();
        for (key_type, record_id, old_model, old_dim) in moved_keys {
            crate::ann::AnnRegistry::remove_if_loaded(
                &self.db_path,
                old_dim,
                &old_model,
                (key_type, record_id),
            );
            spaces_seen.insert((old_model, old_dim));
        }
        for &(record_type, record_id, model, vec) in items {
            let model_trimmed = model.trim();
            let key_type = if record_type == "episode" {
                crate::ann::RECORD_TYPE_EPISODE
            } else {
                crate::ann::RECORD_TYPE_FACT
            };
            crate::ann::AnnRegistry::upsert_if_loaded(
                &self.db_path,
                vec.len(),
                model_trimmed,
                (key_type, record_id),
                vec,
            );
            spaces_seen.insert((model_trimmed.to_string(), vec.len()));
        }
        for (model_key, dim) in spaces_seen {
            if let Ok(fp) = self.vector_fingerprint_for_model(&model_key, dim as i64) {
                crate::ann::AnnRegistry::update_fingerprint(&self.db_path, dim, &model_key, fp);
            }
        }
        Ok(items.len())
    }

    fn vector_fingerprint_for_model(&self, model: &str, dim: i64) -> Result<(i64, i64, i64)> {
        let vec_gen: i64 = self
            .conn
            .query_row(
                "SELECT val FROM memory_meta WHERE key = 'vec_gen'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let max_id: i64 = self
            .conn
            .query_row(
                "SELECT COALESCE(MAX(record_id), 0) FROM memory_vectors WHERE model = ?1 AND dim = ?2",
                params![model, dim],
                |r| r.get(0),
            )
            .unwrap_or(0);
        Ok((vec_gen, max_id, dim))
    }

    fn model_dimension(&self, model: &str) -> Option<usize> {
        self.conn
            .query_row(
                "SELECT dim FROM memory_vectors WHERE model = ?1 LIMIT 1",
                params![model],
                |r| r.get::<_, i64>(0),
            )
            .optional()
            .ok()
            .flatten()
            .and_then(|d| usize::try_from(d).ok())
            .filter(|&d| d > 0)
    }

    pub fn ann_segments_dir(&self) -> PathBuf {
        self.db_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("ann_segments")
    }

    pub fn default_vector_model(&self, preferred: Option<&str>) -> Option<String> {
        if let Some(pref) = preferred.map(str::trim).filter(|s| !s.is_empty())
            && self.model_dimension(pref).is_some()
        {
            return Some(pref.to_string());
        }
        self.conn
            .query_row(
                "SELECT model FROM memory_vectors GROUP BY model ORDER BY COUNT(*) DESC, MAX(rowid) DESC LIMIT 1",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
    }

    /// Scoped fact deletion enforcing optional layer and corpus boundaries.
    pub fn delete_fact_scoped(
        &self,
        fact_id: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<bool> {
        if let Some(l) = layer {
            validate_label(l, "layer")?;
        }
        if let Some(c) = corpus {
            validate_label(c, "corpus")?;
        }
        let matches: bool = self
            .conn
            .query_row(
                "SELECT 1 FROM facts WHERE id = ?1 AND (?2 IS NULL OR layer = ?2) AND (?3 IS NULL OR corpus = ?3)",
                params![fact_id, layer, corpus],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);
        if !matches {
            return Ok(false);
        }
        self.delete_fact(fact_id)
    }

    /// Internal/test helper: prefer `delete_fact_scoped` or `withdraw_source_scoped`.
    #[doc(hidden)]
    pub fn delete_fact(&self, fact_id: i64) -> Result<bool> {
        ensure!(fact_id > 0, "fact_id must be positive");
        let existing: Option<(String, String, Option<String>, Option<i64>)> = self
            .conn
            .query_row(
                "SELECT f.layer, f.corpus,
                        (SELECT mv.model FROM memory_vectors mv
                         WHERE mv.record_type = 'fact' AND mv.record_id = f.id LIMIT 1),
                        (SELECT mv.dim FROM memory_vectors mv
                         WHERE mv.record_type = 'fact' AND mv.record_id = f.id LIMIT 1)
                 FROM facts f
                 WHERE f.id = ?1",
                params![fact_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        let Some((layer, corpus, vec_model, vec_dim)) = existing else {
            return Ok(false);
        };
        let tx = self.begin_immediate_tx()?;
        let changed = tx.execute("DELETE FROM facts WHERE id = ?1", params![fact_id])?;
        if changed > 0 {
            Self::record_audit_on(
                &tx,
                "fact_delete",
                &layer,
                &corpus,
                &format!("fact:{fact_id}"),
                &format!("Deleted fact:{fact_id}"),
            )?;
        }
        tx.commit()?;
        if changed > 0
            && let Some(model) = vec_model.filter(|m| !m.trim().is_empty())
            && let Some(dim) = vec_dim.and_then(|d| usize::try_from(d).ok()).filter(|&d| d > 0)
        {
            crate::ann::AnnRegistry::remove_if_loaded(
                &self.db_path,
                dim,
                &model,
                (crate::ann::RECORD_TYPE_FACT, fact_id),
            );
            if let Ok(fp) = self.vector_fingerprint_for_model(&model, dim as i64) {
                crate::ann::AnnRegistry::update_fingerprint(&self.db_path, dim, &model, fp);
            }
        }
        Ok(changed > 0)
    }

    pub fn compact_disk_ann(&self, model: &str) -> Result<DiskAnnCompactReport> {
        let started = Instant::now();
        let model = model.trim();
        ensure!(!model.is_empty(), "model must not be empty");

        // Snapshot vec_gen + matching memory_vectors inside a single WAL read snapshot
        // so concurrent writers after this point get vec_gen > snapshot_vec_gen and land in delta.
        self.conn.execute_batch("BEGIN DEFERRED")?;
        let snapshot_res: Result<(i64, Option<(usize, crate::ann_disk::DiskSegmentBuilder)>)> =
            (|| {
                let vec_gen: i64 = self
                    .conn
                    .query_row(
                        "SELECT val FROM memory_meta WHERE key = 'vec_gen'",
                        [],
                        |r| r.get(0),
                    )
                    .unwrap_or(0);
                let dim_opt: Option<usize> = self
                    .conn
                    .query_row(
                        "SELECT dim FROM memory_vectors WHERE model = ?1 GROUP BY dim ORDER BY COUNT(*) DESC, MAX(rowid) DESC LIMIT 1",
                        params![model],
                        |r| r.get::<_, i64>(0),
                    )
                    .optional()?
                    .and_then(|d| usize::try_from(d).ok())
                    .filter(|&d| d > 0);
                let Some(dim) = dim_opt else {
                    return Ok((vec_gen, None));
                };

                let mut cfg = crate::ann_disk::DiskSegmentBuildConfig::new(dim);
                cfg.quant_mode = crate::ann_disk::QuantMode::BinaryAsym4;
                let mut builder = crate::ann_disk::DiskSegmentBuilder::new(cfg)?;

                let mut stmt = self.conn.prepare(
                    "SELECT record_type, record_id, vector
                     FROM memory_vectors
                     WHERE model = ?1 AND dim = ?2
                     ORDER BY record_type ASC, record_id ASC",
                )?;
                let mut rows = stmt.query(params![model, dim as i64])?;
                while let Some(row) = rows.next()? {
                    let rtype: String = row.get(0)?;
                    let rid: i64 = row.get(1)?;
                    let blob = row.get_ref(2)?.as_blob()?;
                    if let Some(packed_id) = pack_disk_record_id(&rtype, rid)
                        && let Some(vec) = decode_vector_le_bytes(blob, dim)
                    {
                        builder.push(packed_id, &vec)?;
                    }
                }
                Ok((vec_gen, Some((dim, builder))))
            })();

        let _ = self.conn.execute_batch("COMMIT");

        let (vec_gen, built_opt) = snapshot_res?;
        let Some((dim, builder)) = built_opt else {
            return Ok(DiskAnnCompactReport {
                model: model.to_string(),
                dim: 0,
                vectors_compacted: 0,
                segment_bytes: 0,
                vec_gen,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            });
        };

        let seg_dir = self.ann_segments_dir();
        ensure_private_dir(&seg_dir)?;

        let model_hash = disk_ann_model_hash(model);
        let segment_file = format!("seg-{model_hash}-{vec_gen}.tseg");
        let seg_path = seg_dir.join(&segment_file);
        let build_report = builder.finish(&seg_path)?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&seg_path, fs::Permissions::from_mode(0o600));
        }

        let manifest = DiskAnnManifest {
            model: model.to_string(),
            model_hash: model_hash.clone(),
            dim,
            vec_gen,
            segment_file: segment_file.clone(),
            vectors_compacted: build_report.count,
            segment_bytes: build_report.disk_bytes,
        };
        let manifest_path = seg_dir.join(format!("manifest-{model_hash}.json"));
        write_manifest_atomic(&manifest_path, &manifest)?;

        // Remove superseded old .tseg files for this model hash.
        let prefix = format!("seg-{model_hash}-");
        if let Ok(entries) = fs::read_dir(&seg_dir) {
            for entry in entries.flatten() {
                let fname = entry.file_name();
                let fname_str = fname.to_string_lossy();
                if fname_str.starts_with(&prefix)
                    && fname_str.ends_with(".tseg")
                    && fname_str.as_ref() != segment_file
                {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }

        // Prune already-compacted journal rows for this model.
        let _ = self.conn.execute(
            "DELETE FROM memory_vector_delta WHERE model = ?1 AND vec_gen <= ?2",
            params![model, vec_gen],
        );

        DiskAnnRegistry::invalidate_model(&self.db_path, model);

        self.record_audit(
            "ann_compact",
            "all",
            "all",
            &format!("ann:{model_hash}"),
            &format!(
                "Compacted {} vectors (dim={dim}, vec_gen={vec_gen}, bytes={}) for model {model}",
                build_report.count, build_report.disk_bytes
            ),
        )?;

        Ok(DiskAnnCompactReport {
            model: model.to_string(),
            dim,
            vectors_compacted: build_report.count,
            segment_bytes: build_report.disk_bytes,
            vec_gen,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn disk_ann_status(&self) -> DiskAnnStatus {
        let seg_dir = self.ann_segments_dir();
        let mut status = DiskAnnStatus {
            estimated_ram_bytes: DiskAnnRegistry::estimated_ram_bytes_for_db(&self.db_path),
            ..DiskAnnStatus::default()
        };
        let Ok(entries) = fs::read_dir(&seg_dir) else {
            return status;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !fname.starts_with("manifest-") || !fname.ends_with(".json") {
                continue;
            }
            let Some(manifest) = read_manifest_file(&path) else {
                continue;
            };
            let seg_path = seg_dir.join(&manifest.segment_file);
            let Ok(meta) = fs::symlink_metadata(&seg_path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            status.segment_count += 1;
            status.vectors_on_disk = status
                .vectors_on_disk
                .saturating_add(manifest.vectors_compacted);
            status.disk_bytes = status.disk_bytes.saturating_add(meta.len());
        }
        status
    }

    fn find_disk_ann_manifest_for_space(
        &self,
        model: &str,
        dim: usize,
    ) -> Option<(DiskAnnManifest, PathBuf)> {
        let model = model.trim();
        if model.is_empty() || dim == 0 {
            return None;
        }
        let seg_dir = self.ann_segments_dir();
        let entries = fs::read_dir(&seg_dir).ok()?;
        let mut candidates: Vec<(DiskAnnManifest, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !fname.starts_with("manifest-") || !fname.ends_with(".json") {
                continue;
            }
            let Some(manifest) = read_manifest_file(&path) else {
                continue;
            };
            if manifest.model != model || manifest.dim != dim {
                continue;
            }
            let seg_path = seg_dir.join(&manifest.segment_file);
            let Ok(meta) = fs::symlink_metadata(&seg_path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            candidates.push((manifest, seg_path));
        }
        candidates.sort_by_key(|c| std::cmp::Reverse(c.0.vec_gen));
        candidates.into_iter().next()
    }

    fn sync_disk_ann_delta(
        &self,
        cached: &Arc<RwLock<CachedDiskAnn>>,
        model: &str,
        dim: usize,
    ) -> Result<()> {
        let current_vec_gen: i64 = self
            .conn
            .query_row(
                "SELECT val FROM memory_meta WHERE key = 'vec_gen'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        {
            let guard = cached
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.synced_vec_gen >= current_vec_gen {
                return Ok(());
            }
        }

        let mut guard = cached
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.synced_vec_gen >= current_vec_gen {
            return Ok(());
        }
        let from_gen = guard.synced_vec_gen;

        let mut delta_stmt = self.conn.prepare(
            "SELECT record_type, record_id, op
             FROM memory_vector_delta
             WHERE model = ?1 AND dim = ?2 AND vec_gen > ?3
             ORDER BY seq ASC",
        )?;
        let delta_events: Vec<(String, i64, String)> = delta_stmt
            .query_map(params![model, dim as i64, from_gen], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut vec_stmt = self.conn.prepare(
            "SELECT vector FROM memory_vectors
             WHERE record_type = ?1 AND record_id = ?2 AND model = ?3 AND dim = ?4",
        )?;

        for (rtype, rid, op) in delta_events {
            let Some(packed_id) = pack_disk_record_id(&rtype, rid) else {
                continue;
            };
            if op == "delete" {
                guard.store.tombstone(packed_id)?;
            } else {
                let mut rows = vec_stmt.query(params![rtype, rid, model, dim as i64])?;
                if let Some(row) = rows.next()? {
                    let blob = row.get_ref(0)?.as_blob()?;
                    if let Some(vec) = decode_vector_le_bytes(blob, dim) {
                        guard
                            .store
                            .upsert_delta_for_model(model, packed_id, &vec, crate::ann::RECORD_TYPE_FACT)?;
                    }
                } else {
                    guard.store.tombstone(packed_id)?;
                }
            }
        }
        guard.synced_vec_gen = current_vec_gen;
        Ok(())
    }

    /// Prune stale `pending_embeddings` entries whose target records were subsequently
    /// embedded, retracted, superseded, withdrawn, or deleted.
    fn prune_stale_pending_embeddings(&self) -> Result<()> {
        self.conn.execute(
            "DELETE FROM pending_embeddings
             WHERE (record_type = 'episode' AND (
                        NOT EXISTS (SELECT 1 FROM episodes e WHERE e.id = pending_embeddings.record_id)
                        OR EXISTS (SELECT 1 FROM v06_sources s WHERE s.episode_id = pending_embeddings.record_id AND s.withdrawn = 1)
                        OR EXISTS (SELECT 1 FROM memory_vectors mv WHERE mv.record_type = 'episode' AND mv.record_id = pending_embeddings.record_id AND mv.model = pending_embeddings.model)
                    ))
                OR (record_type = 'fact' AND (
                        NOT EXISTS (SELECT 1 FROM facts f WHERE f.id = pending_embeddings.record_id AND f.status = 'active')
                        OR EXISTS (SELECT 1 FROM facts f JOIN v06_sources s ON s.episode_id = f.episode_id WHERE f.id = pending_embeddings.record_id AND s.withdrawn = 1)
                        OR EXISTS (SELECT 1 FROM memory_vectors mv WHERE mv.record_type = 'fact' AND mv.record_id = pending_embeddings.record_id AND mv.model = pending_embeddings.model)
                    ))
                OR (record_type = 'entity' AND (
                        NOT EXISTS (SELECT 1 FROM entities e WHERE e.id = pending_embeddings.record_id)
                        OR EXISTS (SELECT 1 FROM entity_vectors ev WHERE ev.entity_id = pending_embeddings.record_id AND ev.model = pending_embeddings.model)
                    ))",
            [],
        )?;
        Ok(())
    }

    fn record_pending_embeddings_batch(
        &self,
        items: &[(&str, i64)],
        model: &str,
        reason: &str,
    ) -> Result<()> {
        let model_trimmed = model.trim();
        if items.is_empty() || model_trimmed.is_empty() {
            return Ok(());
        }
        let now = Utc::now().to_rfc3339();
        let tx = self.begin_immediate_tx()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO pending_embeddings(record_type, record_id, model, attempts, last_error, updated_at)
                 VALUES (?1, ?2, ?3, 1, ?4, ?5)
                 ON CONFLICT(record_type, record_id, model) DO UPDATE SET
                     attempts = pending_embeddings.attempts + 1,
                     last_error = excluded.last_error,
                     updated_at = excluded.updated_at",
            )?;
            for &(rtype, rid) in items {
                stmt.execute(params![rtype, rid, model_trimmed, reason, &now])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Count active, non-withdrawn unembedded rows explicitly tracked for backfill recovery.
    pub fn pending_embeddings_count(&self, model: Option<&str>) -> Result<usize> {
        let _ = self.prune_stale_pending_embeddings();
        let model_filter = model.map(str::trim).filter(|s| !s.is_empty());
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM pending_embeddings
             WHERE (?1 IS NULL OR model = ?1)",
            params![model_filter],
            |r| r.get(0),
        )?;
        Ok(usize::try_from(count.max(0)).unwrap_or(0))
    }

    /// List explicitly tracked unembedded rows `(record_type, record_id, model, attempts)`
    /// ordered by fewest attempts first so recovery diagnostics can inspect pending backfill work.
    pub fn list_pending_embeddings(
        &self,
        model: Option<&str>,
        limit: usize,
    ) -> Result<Vec<(String, i64, String, i64)>> {
        let _ = self.prune_stale_pending_embeddings();
        let model_filter = model.map(str::trim).filter(|s| !s.is_empty());
        let cap = i64::try_from(limit.clamp(1, 10_000)).unwrap_or(100);
        let mut stmt = self.conn.prepare(
            "SELECT record_type, record_id, model, attempts
             FROM pending_embeddings
             WHERE (?1 IS NULL OR model = ?1)
             ORDER BY attempts ASC, record_id ASC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![model_filter, cap], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn embed_missing(&self, embedder: &Embedder, model: &str) -> Result<usize> {
        let model_trimmed = model.trim();
        if !embedder.has_endpoints() || model_trimmed.is_empty() {
            return Ok(0);
        }
        let _ = self.prune_stale_pending_embeddings();
        let mut expected_dim = self.model_dimension(model_trimmed);
        let mut embedded = 0usize;

        let missing_episodes: Vec<(i64, String, String)> = {
            let mut stmt = self.conn.prepare(
                "SELECT e.id, e.title, e.content
                 FROM episodes e
                 LEFT JOIN memory_vectors mv
                   ON mv.record_type = 'episode' AND mv.record_id = e.id
                 LEFT JOIN pending_embeddings pe
                   ON pe.record_type = 'episode' AND pe.record_id = e.id AND pe.model = ?1
                 WHERE mv.record_id IS NULL
                   AND NOT EXISTS (SELECT 1 FROM v06_sources s WHERE s.episode_id = e.id AND s.withdrawn = 1)
                 ORDER BY COALESCE(pe.attempts, 0) ASC, e.id ASC
                 LIMIT ?2",
            )?;
            stmt.query_map(params![model_trimmed, EMBED_BATCH_LIMIT], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        if !missing_episodes.is_empty() {
            let ep_count = missing_episodes.len();
            let ep_texts: Vec<String> = missing_episodes
                .iter()
                .map(|(_, title, content)| format!("{title}\n{content}"))
                .collect();
            let ep_refs: Vec<&str> = ep_texts.iter().map(String::as_str).collect();
            let (ep_vecs, _) = embedder.embed_batch_with_retry(&ep_refs, expected_dim);
            let mut stored_eps: Vec<(i64, Vec<f32>)> = Vec::with_capacity(ep_count);
            let mut failed_eps: Vec<(&str, i64)> = Vec::new();
            for ((id, _, _), maybe_vec) in missing_episodes.into_iter().zip(ep_vecs) {
                if let Some(vec) = maybe_vec {
                    expected_dim = Some(vec.len());
                    stored_eps.push((id, vec));
                } else {
                    failed_eps.push(("episode", id));
                }
            }
            if !failed_eps.is_empty() {
                let _ = self.record_pending_embeddings_batch(
                    &failed_eps,
                    model_trimmed,
                    "backfill_episode_none",
                );
            }
            if !stored_eps.is_empty() {
                let batch_refs: Vec<(&str, i64, &str, &[f32])> = stored_eps
                    .iter()
                    .map(|(id, v)| ("episode", *id, model_trimmed, v.as_slice()))
                    .collect();
                embedded += self.set_vectors_batch(&batch_refs)?;
            } else if ep_count >= 2 {
                // Entire multi-item episode batch returned None after liveness probe: sidecar offline.
                return Ok(embedded);
            }
        }

        let remaining_budget = (EMBED_BATCH_LIMIT as usize).saturating_sub(embedded);
        if remaining_budget == 0 {
            return Ok(embedded);
        }

        let missing_facts: Vec<(i64, String)> = {
            let mut stmt = self.conn.prepare(
                "SELECT f.id, f.statement
                 FROM facts f
                 LEFT JOIN memory_vectors mv
                   ON mv.record_type = 'fact' AND mv.record_id = f.id
                 LEFT JOIN pending_embeddings pe
                   ON pe.record_type = 'fact' AND pe.record_id = f.id AND pe.model = ?1
                 WHERE mv.record_id IS NULL
                   AND f.status = 'active'
                   AND NOT EXISTS (SELECT 1 FROM v06_sources s WHERE s.episode_id = f.episode_id AND s.withdrawn = 1)
                 ORDER BY COALESCE(pe.attempts, 0) ASC, f.id ASC
                 LIMIT ?2",
            )?;
            stmt.query_map(params![model_trimmed, remaining_budget as i64], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        if !missing_facts.is_empty() {
            let fact_count = missing_facts.len();
            let fact_refs: Vec<&str> = missing_facts.iter().map(|(_, s)| s.as_str()).collect();
            let (fact_vecs, _) = embedder.embed_batch_with_retry(&fact_refs, expected_dim);
            let mut stored_facts: Vec<(i64, Vec<f32>)> = Vec::with_capacity(fact_count);
            let mut failed_facts: Vec<(&str, i64)> = Vec::new();
            for ((id, _), maybe_vec) in missing_facts.into_iter().zip(fact_vecs) {
                if let Some(vec) = maybe_vec {
                    expected_dim = Some(vec.len());
                    stored_facts.push((id, vec));
                } else {
                    failed_facts.push(("fact", id));
                }
            }
            if !failed_facts.is_empty() {
                let _ = self.record_pending_embeddings_batch(
                    &failed_facts,
                    model_trimmed,
                    "backfill_fact_none",
                );
            }
            if !stored_facts.is_empty() {
                let batch_refs: Vec<(&str, i64, &str, &[f32])> = stored_facts
                    .iter()
                    .map(|(id, v)| ("fact", *id, model_trimmed, v.as_slice()))
                    .collect();
                embedded += self.set_vectors_batch(&batch_refs)?;
            } else if fact_count >= 2 && embedded == 0 {
                return Ok(embedded);
            }
        }

        let entity_budget = (EMBED_BATCH_LIMIT as usize)
            .saturating_sub(embedded)
            .min(250);
        if entity_budget > 0 {
            embedded +=
                self.embed_missing_entities(embedder, model_trimmed, entity_budget, expected_dim)?;
        }

        Ok(embedded)
    }

    pub fn set_entity_vector(&self, entity_id: i64, model: &str, vec: &[f32]) -> Result<()> {
        let model_trimmed = model.trim();
        ensure!(!model_trimmed.is_empty(), "model must not be empty");
        ensure!(
            !vec.is_empty() && vec.iter().all(|x| x.is_finite()),
            "vector must be non-empty and finite"
        );
        let blob = encode_vector(vec);
        self.conn.execute(
            "INSERT OR REPLACE INTO entity_vectors(entity_id, model, dim, vector)
             VALUES (?1, ?2, ?3, ?4)",
            params![entity_id, model_trimmed, vec.len() as i64, blob],
        )?;
        let _ = self.conn.execute(
            "DELETE FROM pending_embeddings WHERE record_type = 'entity' AND record_id = ?1 AND model = ?2",
            params![entity_id, model_trimmed],
        );
        Ok(())
    }

    fn embed_missing_entities(
        &self,
        embedder: &Embedder,
        model: &str,
        budget: usize,
        mut expected_dim: Option<usize>,
    ) -> Result<usize> {
        let model_trimmed = model.trim();
        if !embedder.has_endpoints() || model_trimmed.is_empty() || budget == 0 {
            return Ok(0);
        }
        if expected_dim.is_none() {
            expected_dim = self
                .conn
                .query_row(
                    "SELECT dim FROM entity_vectors WHERE model = ?1 LIMIT 1",
                    params![model_trimmed],
                    |r| r.get::<_, i64>(0),
                )
                .optional()
                .ok()
                .flatten()
                .and_then(|d| usize::try_from(d).ok())
                .filter(|&d| d > 0)
                .or_else(|| self.model_dimension(model_trimmed));
        }

        let missing_entities: Vec<(i64, String, String)> = {
            let mut stmt = self.conn.prepare(
                "SELECT e.id, e.display_name, e.canonical_name
                 FROM entities e
                 LEFT JOIN entity_vectors ev
                   ON ev.entity_id = e.id AND ev.model = ?1
                 LEFT JOIN pending_embeddings pe
                   ON pe.record_type = 'entity' AND pe.record_id = e.id AND pe.model = ?1
                 WHERE ev.entity_id IS NULL
                 ORDER BY COALESCE(pe.attempts, 0) ASC, e.id ASC
                 LIMIT ?2",
            )?;
            stmt.query_map(params![model_trimmed, budget as i64], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        if missing_entities.is_empty() {
            return Ok(0);
        }
        let labels: Vec<&str> = missing_entities
            .iter()
            .map(|(_, display_name, canonical_name)| {
                if display_name.trim().is_empty() {
                    canonical_name.as_str()
                } else {
                    display_name.as_str()
                }
            })
            .collect();
        let (vectors, _) = embedder.embed_batch_with_retry(&labels, expected_dim);
        let mut pairs: Vec<(i64, Vec<f32>)> = Vec::new();
        let mut failed_entities: Vec<(&str, i64)> = Vec::new();
        for ((eid, _, _), maybe_vec) in missing_entities.into_iter().zip(vectors) {
            if let Some(vec) = maybe_vec {
                pairs.push((eid, vec));
            } else {
                failed_entities.push(("entity", eid));
            }
        }
        if !failed_entities.is_empty() {
            let _ = self.record_pending_embeddings_batch(
                &failed_entities,
                model_trimmed,
                "backfill_entity_none",
            );
        }
        if pairs.is_empty() {
            return Ok(0);
        }
        let tx = self.begin_immediate_tx()?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO entity_vectors(entity_id, model, dim, vector)
                 VALUES (?1, ?2, ?3, ?4)",
            )?;
            let mut clear_stmt = tx.prepare(
                "DELETE FROM pending_embeddings WHERE record_type = 'entity' AND record_id = ?1 AND model = ?2",
            )?;
            for (eid, vec) in &pairs {
                let blob = encode_vector(vec);
                stmt.execute(params![eid, model_trimmed, vec.len() as i64, blob])?;
                let _ = clear_stmt.execute(params![eid, model_trimmed]);
            }
        }
        tx.commit()?;
        Ok(pairs.len())
    }

    fn embed_fact_entities(&self, fact_id: i64, embedder: &Embedder, model: &str) {
        let model_trimmed = model.trim();
        if !embedder.has_endpoints() || model_trimmed.is_empty() {
            return;
        }
        let expected_dim = self.model_dimension(model_trimmed);
        let entities: Vec<(i64, String, String)> = match self.conn.prepare(
            "SELECT DISTINCT e.id, e.display_name, e.canonical_name
             FROM fact_entities fe
             JOIN entities e ON e.id = fe.entity_id
             LEFT JOIN entity_vectors ev
               ON ev.entity_id = e.id AND ev.model = ?1
             WHERE fe.fact_id = ?2 AND ev.entity_id IS NULL
             ORDER BY e.id ASC
             LIMIT 16",
        ) {
            Ok(mut stmt) => stmt
                .query_map(params![model_trimmed, fact_id], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                })
                .ok()
                .map(|rows| rows.filter_map(std::result::Result::ok).collect())
                .unwrap_or_default(),
            Err(_) => Vec::new(),
        };

        if entities.is_empty() {
            return;
        }
        let labels: Vec<&str> = entities
            .iter()
            .map(|(_, display_name, canonical_name)| {
                if display_name.trim().is_empty() {
                    canonical_name.as_str()
                } else {
                    display_name.as_str()
                }
            })
            .collect();
        let (vecs, _) = embedder.embed_batch_with_retry(&labels, expected_dim);
        let mut pairs: Vec<(i64, Vec<f32>)> = Vec::new();
        let mut failed_entities: Vec<(&str, i64)> = Vec::new();
        for ((eid, _, _), mv) in entities.into_iter().zip(vecs) {
            if let Some(v) = mv {
                pairs.push((eid, v));
            } else {
                failed_entities.push(("entity", eid));
            }
        }
        if !failed_entities.is_empty() {
            let _ = self.record_pending_embeddings_batch(
                &failed_entities,
                model_trimmed,
                "fact_entity_none",
            );
        }
        if pairs.is_empty() {
            return;
        }
        if let Ok(tx) = self.begin_immediate_tx() {
            let ok = (|| -> rusqlite::Result<()> {
                let mut stmt = tx.prepare(
                    "INSERT OR REPLACE INTO entity_vectors(entity_id, model, dim, vector)
                     VALUES (?1, ?2, ?3, ?4)",
                )?;
                let mut clear_stmt = tx.prepare(
                    "DELETE FROM pending_embeddings WHERE record_type = 'entity' AND record_id = ?1 AND model = ?2",
                )?;
                for (eid, vec) in &pairs {
                    let blob = encode_vector(vec);
                    stmt.execute(params![eid, model_trimmed, vec.len() as i64, blob])?;
                    let _ = clear_stmt.execute(params![eid, model_trimmed]);
                }
                Ok(())
            })();
            if ok.is_ok() {
                let _ = tx.commit();
            }
        }
    }

    /// Build HippoRAG-2 symmetric entity synonymy edges from pairwise entity vector cosine
    /// similarity (`>= min_similarity`) and deterministic normalized stem/alias/acronym
    /// overlap when embeddings are absent or offline.
    pub fn link_entity_synonyms(&self, min_similarity: f64, max_edges: usize) -> Result<usize> {
        ensure!(
            min_similarity.is_finite() && (0.0..=1.0).contains(&min_similarity),
            "min_similarity must be between 0.0 and 1.0"
        );
        let capped_max = max_edges.min(10_000);
        if capped_max == 0 {
            return Ok(0);
        }

        let mut best_pairs: HashMap<(i64, i64), (f64, &'static str)> = HashMap::new();

        // 1. Dense vector cosine similarity across entity_vectors grouped by (model, dim).
        const MAX_ENTITY_SCAN: i64 = 2_000;
        let vec_rows: Vec<(i64, String, i64, Vec<u8>)> = {
            let mut stmt = self.conn.prepare(
                "SELECT entity_id, model, dim, vector
                 FROM entity_vectors
                 ORDER BY entity_id ASC
                 LIMIT ?1",
            )?;
            stmt.query_map(params![MAX_ENTITY_SCAN], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        type EntityVecGroup = Vec<(i64, Vec<u8>)>;
        let mut by_model_dim: HashMap<(String, i64), EntityVecGroup> = HashMap::new();
        for (eid, model, dim, blob) in vec_rows {
            by_model_dim.entry((model, dim)).or_default().push((eid, blob));
        }

        for group in by_model_dim.values() {
            for i in 0..group.len() {
                for j in (i + 1)..group.len() {
                    let (ea, ref ba) = group[i];
                    let (eb, ref bb) = group[j];
                    if let Some(sim) = cosine_similarity_le_blobs(ba, bb)
                        && sim >= min_similarity
                    {
                        let key = (ea.min(eb), ea.max(eb));
                        let entry = best_pairs.entry(key).or_insert((sim, "vector"));
                        if sim >= entry.0 {
                            *entry = (sim, "vector");
                        }
                    }
                }
            }
        }

        // 2. Deterministic normalized stem/alias/acronym synonymy for zero-LLM / offline mode.
        let entities: Vec<(i64, String)> = {
            let mut stmt = self.conn.prepare(
                "SELECT id, canonical_name FROM entities ORDER BY id ASC LIMIT ?1",
            )?;
            stmt.query_map(params![MAX_ENTITY_SCAN], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut alias_map: HashMap<i64, Vec<String>> = HashMap::new();
        {
            let mut stmt = self.conn.prepare(
                "SELECT entity_id, alias FROM entity_aliases ORDER BY entity_id ASC LIMIT 10000",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let eid: i64 = row.get(0)?;
                let alias: String = row.get(1)?;
                alias_map.entry(eid).or_default().push(alias);
            }
        }

        for i in 0..entities.len() {
            let (ea, ref ca) = entities[i];
            let aliases_a = alias_map.get(&ea).map(Vec::as_slice).unwrap_or(&[]);
            for &(eb, ref cb) in entities.iter().skip(i + 1) {
                let aliases_b = alias_map.get(&eb).map(Vec::as_slice).unwrap_or(&[]);
                if let Some((sim, source)) =
                    lexical_entity_synonym_similarity(ca, aliases_a, cb, aliases_b)
                    && sim >= min_similarity
                {
                    let key = (ea.min(eb), ea.max(eb));
                    let entry = best_pairs.entry(key).or_insert((sim, source));
                    if sim > entry.0 {
                        *entry = (sim, source);
                    }
                }
            }
        }

        let mut ranked: Vec<((i64, i64), f64, &'static str)> = best_pairs
            .into_iter()
            .map(|(k, (sim, src))| (k, sim, src))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(capped_max);

        if ranked.is_empty() {
            return Ok(0);
        }

        let tx = self.begin_immediate_tx()?;
        for &((a, b), sim, src) in &ranked {
            tx.execute(
                "INSERT INTO entity_synonym_edges(entity_a, entity_b, similarity, source)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(entity_a, entity_b) DO UPDATE SET
                   similarity = MAX(entity_synonym_edges.similarity, excluded.similarity),
                   source = CASE WHEN excluded.similarity >= entity_synonym_edges.similarity
                                 THEN excluded.source
                                 ELSE entity_synonym_edges.source END",
                params![a, b, sim, src],
            )?;
            tx.execute(
                "INSERT INTO entity_synonym_edges(entity_a, entity_b, similarity, source)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(entity_a, entity_b) DO UPDATE SET
                   similarity = MAX(entity_synonym_edges.similarity, excluded.similarity),
                   source = CASE WHEN excluded.similarity >= entity_synonym_edges.similarity
                                 THEN excluded.source
                                 ELSE entity_synonym_edges.source END",
                params![b, a, sim, src],
            )?;
        }
        tx.commit()?;
        Ok(ranked.len())
    }

    pub fn add_episode(&self, req: &NewEpisode) -> Result<Episode> {
        validate_label(&req.layer, "layer")?;
        validate_label(&req.corpus, "corpus")?;
        ensure!(
            !req.title.trim().is_empty() && req.title.chars().count() <= 256,
            "title must be 1..=256 chars"
        );
        ensure!(
            !req.content.trim().is_empty() && req.content.chars().count() <= MAX_CONTENT_CHARS,
            "content must be 1..={MAX_CONTENT_CHARS} chars"
        );
        ensure!(
            req.source.chars().count() <= MAX_LABEL_CHARS,
            "source must be <= {MAX_LABEL_CHARS} chars"
        );

        if let Err(blocked) = redaction::check_secrets(&req.layer)
            .and_then(|()| redaction::check_secrets(&req.corpus))
            .and_then(|()| redaction::check_secrets(&req.title))
            .and_then(|()| redaction::check_secrets(&req.content))
            .and_then(|()| redaction::check_secrets(&req.source))
        {
            let safe_layer = if redaction::check_secrets(&req.layer).is_err() {
                "[REDACTED]"
            } else {
                req.layer.as_str()
            };
            let safe_corpus = if redaction::check_secrets(&req.corpus).is_err() {
                "[REDACTED]"
            } else {
                req.corpus.as_str()
            };
            let _ = self.record_audit(
                "redaction_blocked",
                safe_layer,
                safe_corpus,
                "episode:blocked",
                &format!("Blocked episode write by rule {}", blocked.rule),
            );
            return Err(blocked.into());
        }

        let tx = self.begin_immediate_tx()?;
        let source = if req.source.trim().is_empty() { "api" } else { req.source.trim() };
        ensure!(
            !Self::source_withdrawn(&tx, source, &req.layer, &req.corpus)?,
            "source_ref_tombstoned: cannot resurrect withdrawn source_ref '{source}'"
        );
        let episode = Self::insert_episode_on(&tx, req, source)?;
        tx.commit()?;
        Ok(episode)
    }

    fn source_withdrawn(conn: &Connection, source: &str, layer: &str, corpus: &str) -> Result<bool> {
        Ok(conn.query_row(
            "SELECT EXISTS(
                 SELECT 1 FROM source_ref_tombstones
                 WHERE source_ref = ?1
                   AND (scope_layer = '' OR scope_layer = ?2)
                   AND (scope_corpus = '' OR scope_corpus = ?3)
             )",
            params![source, layer, corpus],
            |r| r.get(0),
        )?)
    }

    fn insert_episode_on(tx: &Connection, req: &NewEpisode, source: &str) -> Result<Episode> {
        let now = canonical_utc_rfc3339(Utc::now());
        let title = req.title.trim();
        let content = req.content.trim();
        tx.execute(
            "INSERT OR IGNORE INTO layers(name, created_at) VALUES (?1, ?2)",
            params![req.layer, now],
        )?;
        tx.execute(
            "INSERT INTO episodes(layer, corpus, title, content, source, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![req.layer, req.corpus, title, content, source, now],
        )?;
        let id = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO episodes_fts(rowid, title, content) VALUES (?1, ?2, ?3)",
            params![id, title, content],
        )?;
        Self::record_audit_on(
            tx,
            "episode_write",
            &req.layer,
            &req.corpus,
            &format!("episode:{id}"),
            &format!("Recorded episode '{title}'"),
        )?;
        Ok(Episode {
            id,
            layer: req.layer.clone(),
            corpus: req.corpus.clone(),
            title: title.to_string(),
            content: content.to_string(),
            source: source.to_string(),
            created_at: now,
        })
    }

    pub fn set_episode_event_meta(
        &self,
        episode_id: i64,
        event_time: Option<&str>,
        event_order: Option<i64>,
        source_time_basis: Option<&str>,
    ) -> Result<()> {
        let et = event_time
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|ts| validate_timestamp(ts, "event_time"))
            .transpose()?;
        let basis = source_time_basis
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if et.is_some() || event_order.is_some() || basis.is_some() {
            self.conn.execute(
                "UPDATE episodes SET event_time = COALESCE(?2, event_time),
                 event_order = COALESCE(?3, event_order),
                 source_time_basis = COALESCE(?4, source_time_basis) WHERE id = ?1",
                params![episode_id, et, event_order, basis],
            )?;
        }
        Ok(())
    }

    pub fn add_episode_with_embedder(
        &self,
        req: &NewEpisode,
        embedder: Option<&Embedder>,
        model: &str,
    ) -> Result<Episode> {
        let ep = self.add_episode(req)?;
        if let Some(emb) = embedder
            && emb.has_endpoints()
            && !model.trim().is_empty()
        {
            let expected_dim = self.model_dimension(model);
            let text = format!("{}\n{}", ep.title, ep.content);
            let (mut vecs, _) = emb.embed_batch_with_retry(&[text.as_str()], expected_dim);
            if let Some(Some(vec)) = vecs.pop() {
                if self.set_vector("episode", ep.id, model, &vec).is_err() {
                    let _ = self.record_pending_embeddings_batch(
                        &[("episode", ep.id)],
                        model,
                        "episode_store_failed",
                    );
                }
            } else {
                let _ = self.record_pending_embeddings_batch(
                    &[("episode", ep.id)],
                    model,
                    "episode_embed_none",
                );
            }
        }
        Ok(ep)
    }

    pub fn list_episodes(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Episode>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, layer, corpus, title, content, source, created_at
             FROM episodes
             WHERE (?1 IS NULL OR layer = ?1)
               AND (?2 IS NULL OR corpus = ?2)
               AND NOT EXISTS(SELECT 1 FROM v06_sources WHERE episode_id=episodes.id)
             ORDER BY id DESC
             LIMIT ?3",
        )?;
        let rows = stmt
            .query_map(params![layer, corpus, limit.min(200) as i64], |r| {
                Ok(Episode {
                    id: r.get(0)?,
                    layer: r.get(1)?,
                    corpus: r.get(2)?,
                    title: r.get(3)?,
                    content: r.get(4)?,
                    source: r.get(5)?,
                    created_at: r.get(6)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn count_active_episodes(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<usize> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*)
             FROM episodes
             WHERE (?1 IS NULL OR layer = ?1)
               AND (?2 IS NULL OR corpus = ?2)
               AND NOT EXISTS(SELECT 1 FROM v06_sources WHERE episode_id = episodes.id AND withdrawn = 1)",
            params![layer, corpus],
            |r| r.get(0),
        )?;
        Ok(usize::try_from(count).unwrap_or(0))
    }

    fn canonical_blob_source_ref(source_ref: &str) -> Result<Option<String>> {
        if source_ref.len() >= payload_store::PREFIX.len()
            && source_ref[..payload_store::PREFIX.len()].eq_ignore_ascii_case(payload_store::PREFIX)
        {
            let sha = payload_store::parse_sha(&format!(
                "{}{}",
                payload_store::PREFIX,
                &source_ref[payload_store::PREFIX.len()..]
            ))?;
            return Ok(Some(format!("{}{sha}", payload_store::PREFIX)));
        }
        Ok(None)
    }

    fn resolve_payload_expand_source(
        &self,
        source_ref: &str,
        layer: &Option<String>,
        corpus: &Option<String>,
    ) -> Result<Option<String>> {
        if let Some(canonical) = Self::canonical_blob_source_ref(source_ref)? {
            return Ok(Some(canonical));
        }
        let layer = layer.as_deref().unwrap_or("agent_memory");
        let corpus = corpus.as_deref().unwrap_or("default");
        validate_label(layer, "layer")?;
        validate_label(corpus, "corpus")?;
        self.conn
            .query_row(
                "SELECT source_ref FROM payload_blobs WHERE source_ref=?1 AND layer=?2 AND corpus=?3",
                params![source_ref, layer, corpus],
                |r| r.get(0),
            )
            .optional()
            .map_err(Into::into)
    }

    fn expand_payload_span(
        &self,
        req: &ExpandSpanRequest,
        canonical_source: &str,
        start: i64,
        end: i64,
    ) -> Result<ExpandSpanResult> {
        let layer = req.layer.as_deref().unwrap_or("agent_memory");
        let corpus = req.corpus.as_deref().unwrap_or("default");
        validate_label(layer, "layer")?;
        validate_label(corpus, "corpus")?;
        let read = ReadPayloadSpanRequest {
            source_ref: canonical_source.to_string(),
            layer: layer.into(),
            corpus: corpus.into(),
            chunk_start: usize::try_from(start).context("invalid chunk_start")?,
            chunk_end: Some(usize::try_from(end).context("invalid chunk_end")?),
            verify_sha256: req.verify_sha256.unwrap_or(true),
        };
        let payload = self.read_payload_span(&read)?;
        if payload.withdrawn || payload.chunks.is_empty() && payload.status != "ok" {
            return Ok(ExpandSpanResult {
                source_ref: canonical_source.to_owned(),
                withdrawn: payload.withdrawn,
                completeness_status: payload.completeness_status,
                chunks: vec![],
                max_chunk_pos: None,
                total_lines: None,
                range_hint: None,
                chunk_line_map: None,
                ..Default::default()
            });
        }
        let meta = self
            .conn
            .query_row(
                "SELECT pointer_episode_id, title FROM payload_blobs
                 WHERE source_ref=?1 AND layer=?2 AND corpus=?3",
                params![canonical_source, layer, corpus],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)),
            )
            .optional()?;
        let (pointer_episode_id, title) = meta.unwrap_or((0, String::new()));
        let window = end - start + 1;
        let mut known = vec![false; usize::try_from(window).unwrap_or(0)];
        let mut chunks = Vec::with_capacity(payload.chunks.len());
        for chunk in payload.chunks {
            let pos = i64::try_from(chunk.chunk_pos).context("invalid chunk position")?;
            if (start..=end).contains(&pos) {
                let idx = usize::try_from(pos - start).unwrap_or(0);
                if idx < known.len() {
                    known[idx] = true;
                }
            }
            chunks.push(ExpandedChunk {
                episode_id: pointer_episode_id,
                chunk_pos: pos,
                title: title.clone(),
                content: chunk.content,
                content_sha256: chunk.chunk_sha256,
                event_time: None,
                source_time_basis: None,
                role: None,
                revision: None,
            });
        }
        let mut result = ExpandSpanResult {
            source_ref: canonical_source.to_owned(),
            chunks,
            missing_chunk_positions: (start..=end.min(
                payload.total_chunks.saturating_sub(1) as i64,
            ))
                .filter(|pos| {
                    usize::try_from(pos - start)
                        .ok()
                        .is_some_and(|idx| idx < known.len() && !known[idx])
                })
                .collect(),
            total_known_chunks: payload.total_chunks,
            has_more_before: payload.has_more_before,
            has_more_after: payload.has_more_after,
            completeness_status: payload.completeness_status,
            ..Default::default()
        };
        if let Ok(index) = self.payload_chunk_index(canonical_source, layer, corpus) {
            Self::apply_cold_blob_expand_metadata(
                &mut result,
                &index,
                payload.line_count,
                start,
                end,
            );
        }
        Ok(result)
    }

    fn payload_chunk_index(
        &self,
        source_ref: &str,
        layer: &str,
        corpus: &str,
    ) -> Result<Vec<payload_store::Offset>> {
        let json: String = self.conn.query_row(
            "SELECT chunk_index_json FROM payload_blobs
             WHERE source_ref=?1 AND layer=?2 AND corpus=?3 AND withdrawn=0",
            params![source_ref, layer, corpus],
            |r| r.get(0),
        )?;
        let index: Vec<payload_store::Offset> = serde_json::from_str(&json)?;
        Ok(index)
    }

    fn apply_cold_blob_expand_metadata(
        result: &mut ExpandSpanResult,
        index: &[payload_store::Offset],
        line_count: usize,
        chunk_start: i64,
        chunk_end: i64,
    ) {
        let max_chunk_pos = i64::try_from(index.len().saturating_sub(1)).unwrap_or(0);
        result.max_chunk_pos = Some(max_chunk_pos);
        result.total_lines = Some(line_count);
        result.chunk_line_map = Some(payload_store::chunk_line_map(
            index,
            payload_store::CHUNK_LINE_MAP_CAP,
        ));
        result.range_hint = Some(payload_store::expand_span_range_hint(
            index,
            line_count,
            chunk_start,
            chunk_end,
        ));
    }

    /// Read tombstones, coordinates and bodies from one SQLite snapshot. Only
    /// fetch bodies by ID after checking visibility and the first withdrawal.
    pub fn expand_span(&self, req: &ExpandSpanRequest) -> Result<ExpandSpanResult> {
        let (start, end) = req.bounds()?;
        let source_ref = req.source_ref.trim();
        if let Some(canonical) = self.resolve_payload_expand_source(source_ref, &req.layer, &req.corpus)? {
            return self.expand_payload_span(req, &canonical, start, end);
        }
        let (store_gen, tombstone_count) = lifecycle::hot_span_snapshot_for_request(
            self,
            req.layer.as_deref(),
            req.corpus.as_deref(),
        )?;
        if self.hot_span_cache_enabled()
            && let Some(cached) = try_hot_span_cache_hit(
                self,
                req,
                start,
                end,
                store_gen,
                tombstone_count,
            )?
        {
            return Ok(cached);
        }
        let tx = self.conn.unchecked_transaction()?;
        let scope = params![source_ref, req.layer, req.corpus];
        let withdrawn: bool = tx.query_row(
            "SELECT EXISTS(
                 SELECT 1 FROM source_ref_tombstones
                 WHERE source_ref = ?1
                   AND (?2 IS NULL OR scope_layer = '' OR scope_layer = ?2)
                   AND (?3 IS NULL OR scope_corpus = '' OR scope_corpus = ?3)
             )",
            scope,
            |row| row.get(0),
        )?;
        let mut result = ExpandSpanResult {
            source_ref: source_ref.to_owned(),
            withdrawn,
            completeness_status: if withdrawn { "withdrawn" } else { "not_found" }.into(),
            ..Default::default()
        };
        if withdrawn {
            lifecycle::hot_span_remove_for_request(self, req, start, end);
            return Ok(result);
        }

        let mut coordinates = tx.prepare(
            "SELECT e.id, COALESCE(e.chunk_pos, 0) AS pos, e.layer, e.corpus,
                    EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = e.id AND s.withdrawn = 1)
                    OR EXISTS(SELECT 1 FROM event_tombstones t
                              WHERE t.producer_id = e.producer_id AND t.event_id = e.event_id)
                    OR EXISTS(SELECT 1 FROM facts f WHERE f.episode_id = e.id AND f.status = 'retracted')
             FROM episodes e
             WHERE COALESCE(e.source_ref, e.source) = ?1
               AND (?2 IS NULL OR e.layer = ?2)
               AND (?3 IS NULL OR e.corpus = ?3)
             ORDER BY pos ASC, e.id ASC",
        )?;
        let mut rows = coordinates.query(scope)?;
        let mut known = [false; MAX_SPAN_CHUNKS];
        let mut candidates = Vec::new();
        let mut resolved_scope = None;
        let mut max_pos = None;
        while let Some(row) = rows.next()? {
            let row_scope = (row.get::<_, String>(2)?, row.get::<_, String>(3)?);
            ensure!(
                resolved_scope.as_ref().is_none_or(|s| s == &row_scope),
                "ambiguous source_ref: layer and corpus required"
            );
            resolved_scope = Some(row_scope);
            let pos: i64 = row.get(1)?;
            max_pos = Some(pos);
            let in_window = (start..=end).contains(&pos);
            if in_window {
                known[(pos - start) as usize] = true;
            }
            if row.get::<_, bool>(4)? {
                if in_window && result.withdrawn_chunk_positions.last() != Some(&pos) {
                    result.withdrawn_chunk_positions.push(pos);
                }
                continue;
            }
            result.total_known_chunks += 1;
            if pos < start {
                result.has_more_before = true;
            } else if pos > end {
                result.has_more_after = true;
                result.truncated |= req.chunk_end.is_none();
            } else if candidates.len() == MAX_SPAN_CHUNKS {
                // Multiple episode IDs can share one position.
                result.truncated = true;
            } else {
                candidates.push((pos, row.get::<_, i64>(0)?));
            }
        }
        let Some(max_pos) = max_pos else {
            return Ok(result);
        };
        result.missing_chunk_positions = (start..=end.min(max_pos))
            .filter(|pos| !known[(pos - start) as usize])
            .collect();
        result.truncated |= req.chunk_end.is_some_and(|requested| requested > end);

        // Schema 8's event_identities.payload_digest covers the entire ingest
        // payload including facts. Only a content digest can verify this body.
        let has_hash = req.verify_sha256.unwrap_or(true)
            && tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM pragma_table_info('episodes') WHERE name = 'content_sha256')",
                [],
                |row| row.get::<_, bool>(0),
            )?;
        let hash_column = if has_hash { "content_sha256" } else { "NULL" };
        let mut body = tx.prepare(&format!(
            "SELECT title, content, event_time, source_time_basis, role, revision, {hash_column}
             FROM episodes WHERE id = ?1"
        ))?;
        let mut remaining = MAX_SPAN_CHARS;
        for (chunk_pos, episode_id) in candidates {
            // Never join across a withdrawn position, even if another revision
            // occupies the same coordinate. A later window may resume beyond it.
            if result.withdrawn_chunk_positions.first().is_some_and(|&gap| chunk_pos >= gap) {
                result.has_more_after = true;
                break;
            }
            let mut bodies = body.query([episode_id])?;
            let row = bodies.next()?.context("missing span episode")?;
            let content: String = row.get(1)?;
            let Some(left) = remaining.checked_sub(content.chars().count()) else {
                result.truncated = true;
                break;
            };
            remaining = left;
            let content_sha256 = format!("{:x}", Sha256::digest(content.as_bytes()));
            if let Some(stored) = row.get::<_, Option<String>>(6)? {
                ensure!(stored.eq_ignore_ascii_case(&content_sha256), "content SHA-256 mismatch");
            }
            result.chunks.push(ExpandedChunk {
                episode_id,
                chunk_pos,
                title: row.get(0)?,
                content,
                content_sha256,
                event_time: row.get(2)?,
                source_time_basis: row.get(3)?,
                role: row.get(4)?,
                revision: row.get(5)?,
            });
        }
        result.has_more_after |= result.truncated;
        result.completeness_status = if result.truncated
            || !result.missing_chunk_positions.is_empty()
            || !result.withdrawn_chunk_positions.is_empty()
            || (req.chunk_end.is_none() && result.has_more_after)
        {
            "partial"
        } else if result.chunks.is_empty() {
            "not_found"
        } else {
            "complete"
        }.into();
        result.max_chunk_pos = Some(max_pos);
        if result.chunks.is_empty()
            && !result.withdrawn
            && result.total_known_chunks > 0
            && (start > max_pos || end > max_pos)
        {
            result.range_hint = Some(format!(
                "Valid chunk_pos range is 0..={max_pos}."
            ));
        }
        if self.hot_span_cache_enabled() {
            store_hot_span_cache(self, req, start, end, store_gen, tombstone_count, &result);
        }
        Ok(result)
    }

    pub fn episode_status_by_prefix(
        &self,
        title_prefix: &str,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<Value> {
        let prefix = title_prefix.trim();
        ensure!(!prefix.is_empty(), "title_prefix must not be empty");
        if let Some(l) = layer {
            validate_label(l, "layer")?;
        }
        if let Some(c) = corpus {
            validate_label(c, "corpus")?;
        }
        let part_lo = format!("{prefix}-part");
        let part_hi = format!("{prefix}-paru");
        let mut stmt = self.conn.prepare(
            "SELECT e.id, e.title,
                    CASE
                      WHEN EXISTS (SELECT 1 FROM v06_sources s WHERE s.episode_id = e.id AND s.withdrawn = 1) THEN 1
                      WHEN e.producer_id IS NOT NULL AND e.event_id IS NOT NULL
                           AND EXISTS (SELECT 1 FROM event_tombstones t WHERE t.producer_id = e.producer_id AND t.event_id = e.event_id) THEN 1
                      WHEN EXISTS (
                           SELECT 1 FROM source_ref_tombstones st
                           WHERE st.source_ref = COALESCE(e.source_ref, e.source)
                             AND (st.scope_layer = '' OR st.scope_layer = e.layer)
                             AND (st.scope_corpus = '' OR st.scope_corpus = e.corpus)
                      ) THEN 1
                      ELSE 0
                    END AS is_withdrawn
             FROM episodes e
             WHERE (?1 IS NULL OR e.layer = ?1)
               AND (?2 IS NULL OR e.corpus = ?2)
               AND (e.title = ?3 OR (e.title >= ?4 AND e.title < ?5))
             ORDER BY e.id ASC
             LIMIT 1000",
        )?;
        let rows: Vec<(i64, String, i64)> = stmt
            .query_map(params![layer, corpus, prefix, part_lo, part_hi], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut active_count = 0usize;
        let mut withdrawn_count = 0usize;
        for (_, _, w) in &rows {
            if *w != 0 {
                withdrawn_count += 1;
            } else {
                active_count += 1;
            }
        }
        let status = if active_count > 0 {
            "active"
        } else if withdrawn_count > 0 {
            "withdrawn"
        } else {
            "missing"
        };
        Ok(json!({
            "title_prefix": prefix,
            "status": status,
            "active_count": active_count,
            "withdrawn_count": withdrawn_count,
            "matched_count": rows.len(),
        }))
    }

    fn alias_exists_on(conn: &Connection, alias: &str) -> bool {
        conn.query_row(
            "SELECT 1 FROM entity_aliases WHERE alias = ?1 LIMIT 1",
            params![alias],
            |_| Ok(()),
        )
        .optional()
        .ok()
        .flatten()
        .is_some()
    }

    fn resolve_or_create_entity_on(
        conn: &Connection,
        raw_name: &str,
        extra_aliases: &[String],
    ) -> Result<Option<(i64, String)>> {
        let raw_norm = basic_normalize_entity(raw_name);
        let canon = canonicalize_entity_name(raw_name);
        if canon.is_empty() {
            return Ok(None);
        }

        // Check existing alias mapping first (raw_norm -> canon -> extra_aliases).
        let mut entity_id: Option<i64> = conn
            .query_row(
                "SELECT entity_id FROM entity_aliases WHERE alias = ?1",
                params![raw_norm],
                |r| r.get(0),
            )
            .optional()?;
        if entity_id.is_none() && canon != raw_norm {
            entity_id = conn
                .query_row(
                    "SELECT entity_id FROM entity_aliases WHERE alias = ?1",
                    params![canon],
                    |r| r.get(0),
                )
                .optional()?;
        }
        if entity_id.is_none() {
            entity_id = conn
                .query_row(
                    "SELECT id FROM entities WHERE canonical_name = ?1",
                    params![canon],
                    |r| r.get(0),
                )
                .optional()?;
        }
        if entity_id.is_none() {
            for alias in extra_aliases {
                let norm_alias = basic_normalize_entity(alias);
                if norm_alias.is_empty() {
                    continue;
                }
                if let Some(eid) = conn
                    .query_row(
                        "SELECT entity_id FROM entity_aliases WHERE alias = ?1",
                        params![norm_alias],
                        |r| r.get(0),
                    )
                    .optional()?
                {
                    entity_id = Some(eid);
                    break;
                }
            }
        }

        let (eid, resolved_canon) = if let Some(eid) = entity_id {
            let existing_canon: String = conn.query_row(
                "SELECT canonical_name FROM entities WHERE id = ?1",
                params![eid],
                |r| r.get(0),
            )?;
            (eid, existing_canon)
        } else {
            let now = canonical_utc_rfc3339(Utc::now());
            let display = strip_punctuation(raw_name).trim();
            let display_name = if display.is_empty() { &canon } else { display };
            conn.execute(
                "INSERT INTO entities(canonical_name, display_name, created_at) VALUES (?1, ?2, ?3)",
                params![canon, display_name, now],
            )?;
            (conn.last_insert_rowid(), canon.clone())
        };

        conn.execute(
            "INSERT OR IGNORE INTO entity_aliases(alias, entity_id) VALUES (?1, ?2)",
            params![resolved_canon, eid],
        )?;
        if !raw_norm.is_empty() {
            conn.execute(
                "INSERT OR IGNORE INTO entity_aliases(alias, entity_id) VALUES (?1, ?2)",
                params![raw_norm, eid],
            )?;
        }
        if canon != resolved_canon && !canon.is_empty() {
            conn.execute(
                "INSERT OR IGNORE INTO entity_aliases(alias, entity_id) VALUES (?1, ?2)",
                params![canon, eid],
            )?;
        }
        for alias in extra_aliases {
            let norm_alias = basic_normalize_entity(alias);
            if !norm_alias.is_empty() {
                conn.execute(
                    "INSERT OR IGNORE INTO entity_aliases(alias, entity_id) VALUES (?1, ?2)",
                    params![norm_alias, eid],
                )?;
            }
            let canon_alias = canonicalize_entity_name(alias);
            if !canon_alias.is_empty() && canon_alias != norm_alias {
                conn.execute(
                    "INSERT OR IGNORE INTO entity_aliases(alias, entity_id) VALUES (?1, ?2)",
                    params![canon_alias, eid],
                )?;
            }
        }
        Ok(Some((eid, resolved_canon)))
    }

    fn link_known_mentions_on(conn: &Connection, fact_id: i64, statement: &str) -> Result<()> {
        let words: Vec<String> = statement
            .split_whitespace()
            .take(40)
            .map(|w| strip_punctuation(w).to_ascii_lowercase())
            .filter(|w| !w.is_empty())
            .collect();
        if words.is_empty() {
            return Ok(());
        }
        let mut linked = HashSet::new();
        for start in 0..words.len() {
            let max_end = (start + 3).min(words.len());
            for end in (start + 1)..=max_end {
                let phrase = words[start..end].join(" ");
                if phrase.len() < 2 {
                    continue;
                }
                if let Some(eid) = conn
                    .query_row(
                        "SELECT entity_id FROM entity_aliases WHERE alias = ?1",
                        params![phrase],
                        |r| r.get::<_, i64>(0),
                    )
                    .optional()?
                    && linked.insert(eid)
                {
                    conn.execute(
                        "INSERT OR IGNORE INTO fact_entities(fact_id, entity_id, role) VALUES (?1, ?2, 'mention')",
                        params![fact_id, eid],
                    )?;
                }
            }
        }
        Ok(())
    }

    fn index_fact_entities_and_triple_on(
        conn: &Connection,
        fact_id: i64,
        statement: &str,
        explicit_subject: Option<&str>,
        explicit_predicate: Option<&str>,
        explicit_object: Option<&str>,
        aliases: &[String],
    ) -> Result<Option<(i64, String, String, String)>> {
        let extracted = if explicit_subject.is_some()
            && explicit_predicate.is_some()
            && explicit_object.is_some()
        {
            None
        } else {
            extract_triple_deterministic(statement, &|alias| Self::alias_exists_on(conn, alias))
        };

        let (ext_subj, ext_pred, ext_obj) = match extracted {
            Some((s, p, o)) => (Some(s), Some(p), Some(o)),
            None => (None, None, None),
        };

        let subject_raw = explicit_subject
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or(ext_subj);
        let predicate_norm = explicit_predicate
            .map(normalize_predicate)
            .filter(|s| !s.is_empty())
            .or(ext_pred);
        let object_val = explicit_object
            .map(normalize_object_display)
            .filter(|s| !s.is_empty())
            .or(ext_obj);

        let mut triple_info = None;

        if let Some(subj_raw) = subject_raw
            && let Some((subj_id, subj_canon)) =
                Self::resolve_or_create_entity_on(conn, &subj_raw, aliases)?
        {
            conn.execute(
                "INSERT OR IGNORE INTO fact_entities(fact_id, entity_id, role) VALUES (?1, ?2, 'subject')",
                params![fact_id, subj_id],
            )?;

            if let (Some(pred), Some(obj)) = (predicate_norm, object_val) {
                conn.execute(
                    "INSERT OR REPLACE INTO fact_triples(fact_id, subject_entity_id, predicate, object_value)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![fact_id, subj_id, pred, obj],
                )?;
                if is_entity_like_object(&obj)
                    && let Some((obj_id, _)) = Self::resolve_or_create_entity_on(conn, &obj, &[])?
                {
                    conn.execute(
                        "INSERT OR IGNORE INTO fact_entities(fact_id, entity_id, role) VALUES (?1, ?2, 'object')",
                        params![fact_id, obj_id],
                    )?;
                }
                triple_info = Some((subj_id, subj_canon, pred, obj));
            }
        }

        // Link any other known entities mentioned in the statement.
        Self::link_known_mentions_on(conn, fact_id, statement)?;
        Ok(triple_info)
    }

    /// Unified interval-closing decision used by all 7 close paths (single add,
    /// batch add, auto-supersede, consolidate, sleep dedup, and sleep semantic).
    fn close_fact_interval_on(
        tx: &Connection,
        old_id: i64,
        layer: &str,
        corpus: &str,
        replacement_start: &str,
        mode: CloseMode,
    ) -> Result<CloseOutcome> {
        // Changing status now would remove the current assertion before the
        // successor becomes eligible. This schema has no scheduled transition.
        if replacement_start > canonical_utc_rfc3339(Utc::now()).as_str() {
            ensure!(mode != CloseMode::ExplicitSupersede, "scheduled supersession is unsupported");
            return Ok(CloseOutcome::SkippedAmbiguousOrFuture);
        }
        let row: Option<(String, String, Option<String>)> = tx
            .query_row(
                "SELECT status, valid_from, valid_until
                 FROM facts
                 WHERE id = ?1 AND layer = ?2 AND corpus = ?3",
                params![old_id, layer, corpus],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;

        let Some((status, old_vf, old_vu)) = row else {
            return match mode {
                CloseMode::ExplicitSupersede => anyhow::bail!(
                    "supersedes_fact_id {old_id} not found in layer '{layer}' corpus '{corpus}'"
                ),
                CloseMode::AutoOrConsolidate => Ok(CloseOutcome::SkippedNotActive),
            };
        };

        if status != "active" {
            return match mode {
                CloseMode::ExplicitSupersede => anyhow::bail!(
                    "conflict: supersedes_fact_id {old_id} is no longer active (status='{status}'); cannot supersede non-current predecessor"
                ),
                CloseMode::AutoOrConsolidate => Ok(CloseOutcome::SkippedNotActive),
            };
        }

        if mode == CloseMode::ExplicitSupersede {
            let existing_successor: Option<i64> = tx
                .query_row(
                    "SELECT id FROM facts
                     WHERE supersedes_fact_id = ?1 AND layer = ?2 AND corpus = ?3 AND status = 'active'
                     LIMIT 1",
                    params![old_id, layer, corpus],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(succ_id) = existing_successor {
                anyhow::bail!(
                    "conflict: supersedes_fact_id {old_id} is already superseded by active fact:{succ_id}"
                );
            }
        }

        let closed_valid_until = match mode {
            CloseMode::ExplicitSupersede => {
                compute_closed_valid_until(&old_vf, old_vu.as_deref(), replacement_start, true)?
            }
            CloseMode::AutoOrConsolidate => {
                if compare_timestamps(replacement_start, &old_vf) != std::cmp::Ordering::Greater {
                    return Ok(CloseOutcome::SkippedAmbiguousOrFuture);
                }
                compute_closed_valid_until(&old_vf, old_vu.as_deref(), replacement_start, false)?
            }
        };

        let updated = tx.execute(
            "UPDATE facts
             SET status = 'superseded', valid_until = ?1
             WHERE id = ?2 AND layer = ?3 AND corpus = ?4 AND status = 'active'",
            params![closed_valid_until, old_id, layer, corpus],
        )?;
        if updated != 1 {
            return match mode {
                CloseMode::ExplicitSupersede => anyhow::bail!(
                    "conflict: supersedes_fact_id {old_id} could not be closed atomically"
                ),
                CloseMode::AutoOrConsolidate => Ok(CloseOutcome::SkippedNotActive),
            };
        }

        Ok(CloseOutcome::Closed { closed_valid_until })
    }

    /// Unified automatic contradiction resolution used by both single `add_fact`
    /// and batch `insert_fact_on`. Preserves later independent updates and bounds
    /// late corrections against their next valid lineage neighbor.
    #[allow(clippy::too_many_arguments)]
    fn auto_supersede_fact_on(
        tx: &Connection,
        new_id: i64,
        layer: &str,
        corpus: &str,
        statement: &str,
        valid_from: &str,
        valid_until: Option<&str>,
        triple_info: Option<(i64, String, String, String)>,
        initial_supersedes: Option<i64>,
    ) -> Result<(Option<i64>, String, Option<String>)> {
        let mut final_supersedes = initial_supersedes;
        let mut final_status = "active".to_string();
        let mut final_valid_until = valid_until.map(str::to_string);

        let Some((subj_id, subj_canon, pred, new_obj)) = triple_info else {
            return Ok((final_supersedes, final_status, final_valid_until));
        };
        let Some((key, new_obj_cmp)) = supersession_key(subj_id, &pred, &new_obj, statement) else {
            return Ok((final_supersedes, final_status, final_valid_until));
        };

        let new_role: Option<String> = tx.query_row(
            "SELECT e.role FROM facts f JOIN episodes e ON e.id = f.episode_id WHERE f.id = ?1",
            params![new_id],
            |r| r.get(0),
        )?;
        // Older copula triples may have different subject/predicate splits.
        let is_copula = matches!(&key, SupersessionKey::Copula { .. });
        let candidates = {
            let mut stmt = tx.prepare(
                "WITH candidates AS (
                     SELECT fact_id FROM fact_triples
                     WHERE NOT ?6 AND subject_entity_id = ?1 AND predicate = ?2
                     UNION ALL
                     SELECT id FROM facts
                     WHERE ?6 AND layer = ?3 AND corpus = ?4 AND status = 'active'
                 )
                 SELECT f.id, f.valid_from, t.subject_entity_id, t.predicate,
                        t.object_value, f.statement, e.role
                 FROM candidates c
                 JOIN facts f ON f.id = c.fact_id
                 JOIN fact_triples t ON t.fact_id = f.id
                 JOIN episodes e ON e.id = f.episode_id
                 WHERE f.layer = ?3
                   AND f.corpus = ?4
                   AND f.status = 'active'
                   AND f.id != ?5
                   AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = e.id AND s.withdrawn = 1)
                 ORDER BY f.valid_from DESC, f.id DESC",
            )?;
            stmt.query_map(params![subj_id, pred, layer, corpus, new_id, is_copula], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, Option<String>>(6)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut newest_superseded: Option<i64> = None;
        let mut earliest_later_neighbor: Option<(i64, String)> = None;

        for (old_id, old_valid_from, old_subj, old_pred, old_obj, old_stmt, old_role) in candidates {
            let Some((old_key, old_obj_cmp)) = supersession_key(old_subj, &old_pred, &old_obj, &old_stmt)
            else {
                continue;
            };
            if old_key != key || old_obj_cmp == new_obj_cmp {
                continue;
            }
            match compare_timestamps(&old_valid_from, valid_from) {
                std::cmp::Ordering::Greater => {
                    if !supersession_roles_allow(new_role.as_deref(), old_role.as_deref()) {
                        continue;
                    }
                    // Later independent update exists: never overwrite it; track earliest later neighbor.
                    match &earliest_later_neighbor {
                        None => earliest_later_neighbor = Some((old_id, old_valid_from)),
                        Some((_, cur_vf))
                            if compare_timestamps(&old_valid_from, cur_vf)
                                == std::cmp::Ordering::Less =>
                        {
                            earliest_later_neighbor = Some((old_id, old_valid_from));
                        }
                        _ => {}
                    }
                    continue;
                }
                std::cmp::Ordering::Equal => {
                    // Ambiguous same-start without explicit revision precedence: do not auto-retire.
                    continue;
                }
                std::cmp::Ordering::Less => {}
            }
            if !supersession_roles_allow(old_role.as_deref(), new_role.as_deref()) {
                continue;
            }

            if let CloseOutcome::Closed { .. } = Self::close_fact_interval_on(
                tx,
                old_id,
                layer,
                corpus,
                valid_from,
                CloseMode::AutoOrConsolidate,
            )? {
                if newest_superseded.is_none() {
                    newest_superseded = Some(old_id);
                }
                Self::record_audit_on(
                    tx,
                    "consolidation_supersede",
                    layer,
                    corpus,
                    &format!("fact:{new_id}"),
                    &format!(
                        "Auto-superseded conflicting fact:{old_id} on ({subj_canon} {pred}: '{old_obj}' -> '{new_obj}')"
                    ),
                )?;
            }
        }

        if final_supersedes.is_none()
            && let Some(old_id) = newest_superseded
        {
            tx.execute(
                "UPDATE facts SET supersedes_fact_id = ?1 WHERE id = ?2",
                params![old_id, new_id],
            )?;
            final_supersedes = Some(old_id);
        }

        // If a later independent active update already exists in this lineage, bound this
        // late correction at min(valid_until, later_neighbor.valid_from) and mark it superseded
        // so it never overlaps or overwrites the later update.
        if let Some((later_id, later_vf)) = earliest_later_neighbor
            && let CloseOutcome::Closed { closed_valid_until } = Self::close_fact_interval_on(
                tx,
                new_id,
                layer,
                corpus,
                &later_vf,
                CloseMode::AutoOrConsolidate,
            )?
        {
            final_status = "superseded".to_string();
            final_valid_until = Some(closed_valid_until);
            tx.execute(
                "UPDATE facts SET supersedes_fact_id = COALESCE(supersedes_fact_id, ?1) WHERE id = ?2",
                params![new_id, later_id],
            )?;
            Self::record_audit_on(
                tx,
                "consolidation_supersede",
                layer,
                corpus,
                &format!("fact:{later_id}"),
                &format!(
                    "Bounded late correction fact:{new_id} before later active fact:{later_id} on ({subj_canon} {pred})"
                ),
            )?;
        }

        Ok((final_supersedes, final_status, final_valid_until))
    }

    pub fn add_fact(&self, req: &NewFact) -> Result<Fact> {
        ensure!(
            !req.statement.trim().is_empty() && req.statement.chars().count() <= 4096,
            "statement must be 1..=4096 chars"
        );
        ensure!(
            req.confidence.is_finite() && (0.0..=1.0).contains(&req.confidence),
            "confidence must be between 0.0 and 1.0"
        );
        ensure!(
            matches!(req.status.as_str(), "active" | "superseded" | "draft" | "retired" | "retracted"),
            "status must be active, superseded, draft, retired, or retracted"
        );
        if let Some(ref s) = req.subject {
            ensure!(s.chars().count() <= 256, "subject must be <= 256 chars");
        }
        if let Some(ref p) = req.predicate {
            ensure!(p.chars().count() <= 128, "predicate must be <= 128 chars");
        }
        if let Some(ref o) = req.object {
            ensure!(o.chars().count() <= 1024, "object must be <= 1024 chars");
        }
        ensure!(req.aliases.len() <= 32, "aliases must have <= 32 entries");
        for alias in &req.aliases {
            ensure!(alias.chars().count() <= 256, "alias must be <= 256 chars");
        }

        let (layer, corpus): (String, String) = self
            .conn
            .query_row(
                "SELECT layer, corpus FROM episodes WHERE id = ?1",
                params![req.episode_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .with_context(|| format!("episode {} not found", req.episode_id))?;

        let mut redaction_check = redaction::check_secrets(&req.statement);
        if redaction_check.is_ok()
            && let Some(ref s) = req.subject
        {
            redaction_check = redaction::check_secrets(s);
        }
        if redaction_check.is_ok()
            && let Some(ref p) = req.predicate
        {
            redaction_check = redaction::check_secrets(p);
        }
        if redaction_check.is_ok()
            && let Some(ref o) = req.object
        {
            redaction_check = redaction::check_secrets(o);
        }
        if redaction_check.is_ok() {
            for alias in &req.aliases {
                redaction_check = redaction::check_secrets(alias);
                if redaction_check.is_err() {
                    break;
                }
            }
        }
        if let Err(blocked) = redaction_check {
            let _ = self.record_audit(
                "redaction_blocked",
                &layer,
                &corpus,
                &format!("episode:{}", req.episode_id),
                &format!("Blocked fact write by rule {}", blocked.rule),
            );
            return Err(blocked.into());
        }

        let now = canonical_utc_rfc3339(Utc::now());
        let valid_from = match req.valid_from.as_deref() {
            Some(ts) => validate_timestamp(ts, "valid_from")?,
            None => now.clone(),
        };
        let valid_until = match req.valid_until.as_deref() {
            Some(ts) => Some(validate_timestamp(ts, "valid_until")?),
            None => None,
        };
        validate_fact_interval(&valid_from, valid_until.as_deref())?;
        let statement = req.statement.trim();

        let tx = self.begin_immediate_tx()?;

        // Explicit bi-temporal supersession scoped strictly to the same (layer, corpus).
        if let Some(old_id) = req.supersedes_fact_id {
            ensure!(req.status == "active", "only active facts may supersede");
            Self::ensure_supersede_role_allowed_on(&tx, req.episode_id, old_id)?;
            Self::close_fact_interval_on(
                &tx,
                old_id,
                &layer,
                &corpus,
                &valid_from,
                CloseMode::ExplicitSupersede,
            )?;
        }

        tx.execute(
            "INSERT INTO facts(episode_id, layer, corpus, statement, confidence, status, valid_from, valid_until, ingested_at, supersedes_fact_id, access_count, last_accessed_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, ?9)",
            params![
                req.episode_id,
                layer,
                corpus,
                statement,
                req.confidence,
                req.status,
                valid_from,
                valid_until,
                now,
                req.supersedes_fact_id
            ],
        )?;
        let id = tx.last_insert_rowid();
        let (ep_event_time, ep_time_basis) = self
            .episode_provenance(req.episode_id)?
            .map(|(_, et, basis, _)| (et, basis))
            .unwrap_or((None, None));
        let fts_text = crate::cognitive::fts_date_enrichment_for_fact(
            statement,
            &valid_from,
            &now,
            ep_event_time.as_deref(),
            ep_time_basis.as_deref(),
        );
        tx.execute(
            "INSERT INTO facts_fts(rowid, statement) VALUES (?1, ?2)",
            params![id, fts_text],
        )?;

        let triple_info = Self::index_fact_entities_and_triple_on(
            &tx,
            id,
            statement,
            req.subject.as_deref(),
            req.predicate.as_deref(),
            req.object.as_deref(),
            &req.aliases,
        )?;

        let mut final_supersedes = req.supersedes_fact_id;
        let mut final_status = req.status.clone();
        let mut final_valid_until = valid_until;

        // Automated contradiction detection & supersession on write when requested.
        if req.auto_supersede && req.status == "active" {
            let (sup, st, vu) = Self::auto_supersede_fact_on(
                &tx,
                id,
                &layer,
                &corpus,
                statement,
                &valid_from,
                final_valid_until.as_deref(),
                triple_info,
                final_supersedes,
            )?;
            final_supersedes = sup;
            final_status = st;
            final_valid_until = vu;
        }

        Self::record_audit_on(
            &tx,
            "fact_write",
            &layer,
            &corpus,
            &format!("fact:{id}"),
            &format!("Linked bi-temporal fact to episode:{}", req.episode_id),
        )?;
        tx.commit()?;
        let retention = ebbinghaus_retention(&now, 0, &layer);
        Ok(Fact {
            id,
            episode_id: req.episode_id,
            layer,
            corpus,
            statement: statement.to_string(),
            confidence: req.confidence,
            status: final_status,
            citation: format!("episode:{}#fact:{}", req.episode_id, id),
            valid_from,
            valid_until: final_valid_until,
            ingested_at: now.clone(),
            supersedes_fact_id: final_supersedes,
            access_count: 0,
            last_accessed_at: now,
            retention,
        })
    }

    pub fn add_fact_with_embedder(
        &self,
        req: &NewFact,
        embedder: Option<&Embedder>,
        model: &str,
    ) -> Result<Fact> {
        let fact = self.add_fact(req)?;
        if let Some(emb) = embedder
            && emb.has_endpoints()
            && !model.trim().is_empty()
        {
            let expected_dim = self.model_dimension(model);
            let (mut vecs, _) =
                emb.embed_batch_with_retry(&[fact.statement.as_str()], expected_dim);
            if let Some(Some(vec)) = vecs.pop() {
                if self.set_vector("fact", fact.id, model, &vec).is_err() {
                    let _ = self.record_pending_embeddings_batch(
                        &[("fact", fact.id)],
                        model,
                        "fact_store_failed",
                    );
                }
            } else {
                let _ = self.record_pending_embeddings_batch(
                    &[("fact", fact.id)],
                    model,
                    "fact_embed_none",
                );
            }
            self.embed_fact_entities(fact.id, emb, model);
        }
        Ok(fact)
    }

    /// Detect conflicting scalar triples and copula state assignments in the same `(layer, corpus)`.
    /// When `apply` is true, supersedes older conflicting active facts
    /// non-destructively (preserving `as_of` history), links
    /// `supersedes_fact_id`, and writes `consolidation_supersede` audit entries.
    pub fn consolidate(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        apply: bool,
    ) -> Result<Value> {
        if let Some(l) = layer {
            validate_label(l, "layer")?;
        }
        if let Some(c) = corpus {
            validate_label(c, "corpus")?;
        }

        struct TripleRow {
            id: i64,
            layer: String,
            corpus: String,
            valid_from: String,
            supersedes_fact_id: Option<i64>,
            subject_entity_id: i64,
            subject_canon: String,
            predicate: String,
            object_value: String,
            statement: String,
            role: Option<String>,
        }

        let tx = if apply {
            Some(self.begin_immediate_tx()?)
        } else {
            None
        };
        let rows: Vec<TripleRow> = {
            let mut stmt = tx.as_deref().unwrap_or(&self.conn).prepare(
                "SELECT f.id, f.layer, f.corpus, f.valid_from, f.supersedes_fact_id,
                        t.subject_entity_id, e.canonical_name, t.predicate, t.object_value,
                        f.statement, ep.role
                 FROM facts f
                 JOIN fact_triples t ON t.fact_id = f.id
                 JOIN entities e ON e.id = t.subject_entity_id
                 JOIN episodes ep ON ep.id = f.episode_id
                 WHERE f.status = 'active'
                   AND (?1 IS NULL OR f.layer = ?1)
                   AND (?2 IS NULL OR f.corpus = ?2)
                   AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = ep.id AND s.withdrawn = 1)
                 ORDER BY f.valid_from ASC, f.id ASC
                 LIMIT ?3",
            )?;
            stmt.query_map(params![layer, corpus, CONSOLIDATE_ROW_LIMIT], |r| {
                Ok(TripleRow {
                    id: r.get(0)?,
                    layer: r.get(1)?,
                    corpus: r.get(2)?,
                    valid_from: r.get(3)?,
                    supersedes_fact_id: r.get(4)?,
                    subject_entity_id: r.get(5)?,
                    subject_canon: r.get(6)?,
                    predicate: r.get(7)?,
                    object_value: r.get(8)?,
                    statement: r.get(9)?,
                    role: r.get(10)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for row in rows {
            let Some((key, object_cmp)) = supersession_key(
                row.subject_entity_id,
                &row.predicate,
                &row.object_value,
                &row.statement,
            ) else {
                continue;
            };
            groups
                .entry((row.layer.clone(), row.corpus.clone(), key))
                .or_default()
                .push((row, object_cmp));
        }

        let mut conflicts = Vec::new();
        let mut applied_supersessions = Vec::new();

        // Collect chronological pairwise transitions so 3+ horizon chains (T1 -> T2 -> T3)
        // close each older fact at the next conflicting fact's valid_from.
        for ((_, _, key), group) in &groups {
            if group.len() < 2 {
                continue;
            }
            let mut linked_supersedes: HashSet<i64> = HashSet::new();

            for i in 0..(group.len() - 1) {
                let (older, older_obj_cmp) = &group[i];
                let Some((newer, _)) = group[i + 1..].iter().find(|(cand, cand_obj_cmp)| {
                    cand_obj_cmp != older_obj_cmp
                        && compare_timestamps(&cand.valid_from, &older.valid_from)
                            == std::cmp::Ordering::Greater
                        && supersession_roles_allow(older.role.as_deref(), cand.role.as_deref())
                }) else {
                    continue;
                };

                let (subject, predicate) = match key {
                    SupersessionKey::Triple(..) => {
                        (newer.subject_canon.as_str(), newer.predicate.as_str())
                    }
                    SupersessionKey::Copula { subject, verb, .. } => (subject.as_str(), *verb),
                };
                let conflict = json!({
                    "layer": newer.layer,
                    "corpus": newer.corpus,
                    "subject": subject,
                    "subject_entity_id": newer.subject_entity_id,
                    "predicate": predicate,
                    "older_fact_id": older.id,
                    "older_object": older.object_value,
                    "older_valid_from": older.valid_from,
                    "newer_fact_id": newer.id,
                    "newer_object": newer.object_value,
                    "newer_valid_from": newer.valid_from
                });
                conflicts.push(conflict.clone());

                if let Some(ref tx) = tx
                    && let CloseOutcome::Closed { .. } = Self::close_fact_interval_on(
                        tx,
                        older.id,
                        &newer.layer,
                        &newer.corpus,
                        &newer.valid_from,
                        CloseMode::AutoOrConsolidate,
                    )?
                {
                    if newer.supersedes_fact_id.is_none() && linked_supersedes.insert(newer.id) {
                        tx.execute(
                            "UPDATE facts SET supersedes_fact_id = ?1 WHERE id = ?2",
                            params![older.id, newer.id],
                        )?;
                    }
                    Self::record_audit_on(
                        tx,
                        "consolidation_supersede",
                        &newer.layer,
                        &newer.corpus,
                        &format!("fact:{}", newer.id),
                        &format!(
                            "Consolidated conflicting fact:{} on ({subject} {predicate}: '{}' -> '{}')",
                            older.id,
                            older.object_value,
                            newer.object_value
                        ),
                    )?;
                    applied_supersessions.push(conflict);
                }
            }
        }

        if let Some(tx) = tx {
            tx.commit()?;
        }

        Ok(json!({
            "applied": apply,
            "layer": layer,
            "corpus": corpus,
            "conflicts_detected": conflicts.len(),
            "supersessions_applied": applied_supersessions.len(),
            "conflicts": conflicts,
            "applied_supersessions": applied_supersessions
        }))
    }

    pub fn list_facts(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        episode_id: Option<i64>,
        as_of: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Fact>> {
        self.list_facts_with_options(layer, corpus, episode_id, as_of, false, limit)
    }

    pub fn list_facts_with_options(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        episode_id: Option<i64>,
        as_of: Option<&str>,
        include_historical: bool,
        limit: usize,
    ) -> Result<Vec<Fact>> {
        let as_of_canon = as_of
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let as_of = as_of_canon.as_deref();
        let now_utc = canonical_utc_rfc3339(Utc::now());
        let current_only: i64 = if as_of.is_none() && !include_historical { 1 } else { 0 };
        let mut stmt = self.conn.prepare(
            "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                    valid_from, valid_until, ingested_at, supersedes_fact_id,
                    access_count, last_accessed_at
             FROM facts
             WHERE (?1 IS NULL OR layer = ?1)
               AND (?2 IS NULL OR corpus = ?2)
               AND (?3 IS NULL OR episode_id = ?3)
               AND status != 'retracted'
               AND (?4 = 0 OR (status = 'active' AND (valid_until IS NULL OR valid_until > ?6)))
               AND (?5 IS NULL OR (valid_from <= ?5 AND (valid_until IS NULL OR valid_until > ?5)))
             ORDER BY id DESC
             LIMIT ?7",
        )?;
        let rows = stmt
            .query_map(
                params![layer, corpus, episode_id, current_only, as_of, now_utc, limit.min(200) as i64],
                |r| {
                    let id: i64 = r.get(0)?;
                    let ep_id: i64 = r.get(1)?;
                    let lay: String = r.get(2)?;
                    let acc: i64 = r.get(11)?;
                    let last_acc: String = r.get(12)?;
                    let retention = ebbinghaus_retention(&last_acc, acc, &lay);
                    Ok(Fact {
                        id,
                        episode_id: ep_id,
                        layer: lay,
                        corpus: r.get(3)?,
                        statement: r.get(4)?,
                        confidence: r.get(5)?,
                        status: r.get(6)?,
                        citation: format!("episode:{ep_id}#fact:{id}"),
                        valid_from: r.get(7)?,
                        valid_until: r.get(8)?,
                        ingested_at: r.get(9)?,
                        supersedes_fact_id: r.get(10)?,
                        access_count: acc,
                        last_accessed_at: last_acc,
                        retention,
                    })
                },
            )?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// List active authorized facts in scope ordered by `id ASC` (capped at 2000)
    /// so chunked histories remain in natural order for structured aggregation.
    pub fn list_active_facts_in_scope(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        episode_id: Option<i64>,
        as_of: Option<&str>,
        strict_valid_time: bool,
        limit: usize,
    ) -> Result<Vec<Fact>> {
        let as_of_canon = as_of
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let now_utc = canonical_utc_rfc3339(Utc::now());
        let current_only: i64 = if as_of_canon.is_none() && !strict_valid_time {
            1
        } else {
            0
        };
        let ref_time: Option<&str> = if as_of_canon.is_some() || strict_valid_time {
            Some(as_of_canon.as_deref().unwrap_or(now_utc.as_str()))
        } else {
            None
        };
        let strict_flag: i64 = if strict_valid_time { 1 } else { 0 };
        let cap = limit.min(2000) as i64;
        let mut stmt = self.conn.prepare(
            "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                    valid_from, valid_until, ingested_at, supersedes_fact_id,
                    access_count, last_accessed_at
             FROM facts
             WHERE (?1 IS NULL OR layer = ?1)
               AND (?2 IS NULL OR corpus = ?2)
               AND (?3 IS NULL OR episode_id = ?3)
               AND status != 'retracted'
               AND (?4 = 0 OR (status = 'active' AND (valid_until IS NULL OR valid_until > ?6)))
               AND (?5 IS NULL OR (valid_from <= ?5 AND (valid_until IS NULL OR valid_until > ?5)))
               AND (?7 = 0 OR (valid_from != ingested_at
                   AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=facts.episode_id AND src.event_time > ?5)))
             ORDER BY id ASC
             LIMIT ?8",
        )?;
        let rows = stmt
            .query_map(
                params![layer, corpus, episode_id, current_only, ref_time, now_utc, strict_flag, cap],
                Self::row_to_fact,
            )?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Keyset-page active authorized facts in scope ordered by `id ASC` inside a
    /// single consistent SQLite read snapshot. Stops and sets `truncated = true`
    /// if another matching row exists beyond `max_facts` or if adding the next
    /// matching fact would exceed `max_bytes` of statement text.
    #[allow(clippy::too_many_arguments)]
    pub fn list_active_facts_in_scope_paged(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        episode_id: Option<i64>,
        as_of: Option<&str>,
        strict_valid_time: bool,
        page_size: usize,
        max_facts: usize,
        max_bytes: usize,
    ) -> Result<PagedFacts> {
        let ep_slice = episode_id.as_ref().map(std::slice::from_ref);
        self.list_active_facts_paged_inner(
            layer,
            corpus,
            ep_slice,
            as_of,
            strict_valid_time,
            page_size,
            max_facts,
            max_bytes,
        )
    }

    /// Keyset-page active authorized facts across an explicit set of episode IDs
    /// inside one consistent SQLite read snapshot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn list_active_facts_in_scope_episodes_paged(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        episode_ids: &[i64],
        as_of: Option<&str>,
        strict_valid_time: bool,
        page_size: usize,
        max_facts: usize,
        max_bytes: usize,
    ) -> Result<PagedFacts> {
        self.list_active_facts_paged_inner(
            layer,
            corpus,
            Some(episode_ids),
            as_of,
            strict_valid_time,
            page_size,
            max_facts,
            max_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn list_active_facts_paged_inner(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        episode_ids: Option<&[i64]>,
        as_of: Option<&str>,
        strict_valid_time: bool,
        page_size: usize,
        max_facts: usize,
        max_bytes: usize,
    ) -> Result<PagedFacts> {
        let dedup_eps: Option<Vec<i64>> = episode_ids.map(|ids| {
            let set: std::collections::BTreeSet<i64> = ids.iter().copied().collect();
            set.into_iter().collect()
        });
        if let Some(ref eps) = dedup_eps
            && eps.is_empty() {
                return Ok(PagedFacts {
                    facts: Vec::new(),
                    truncated: false,
                    total_scanned: 0,
                });
            }

        let as_of_canon = as_of
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let now_utc = canonical_utc_rfc3339(Utc::now());
        let current_only: i64 = if as_of_canon.is_none() && !strict_valid_time {
            1
        } else {
            0
        };
        let ref_time: Option<&str> = if as_of_canon.is_some() || strict_valid_time {
            Some(as_of_canon.as_deref().unwrap_or(now_utc.as_str()))
        } else {
            None
        };
        let strict_flag: i64 = if strict_valid_time { 1 } else { 0 };
        let page_cap = page_size.clamp(1, 2000);

        // Hold a single consistent SQLite read snapshot across all keyset pages.
        let _tx = if self.conn.is_autocommit() {
            Some(self.conn.unchecked_transaction()?)
        } else {
            None
        };

        let mut facts: Vec<Fact> = Vec::new();
        let mut total_bytes: usize = 0;
        let mut total_scanned: usize = 0;
        let mut truncated = false;

        const MAX_EP_IN_CHUNK: usize = 900;
        let ep_chunks: Vec<Option<&[i64]>> = match dedup_eps.as_deref() {
            None => vec![None],
            Some(eps) => eps.chunks(MAX_EP_IN_CHUNK).map(Some).collect(),
        };

        for ep_chunk in ep_chunks {
            let ep_clause = match ep_chunk {
                None => String::new(),
                Some([_]) => "AND episode_id = ?9".to_string(),
                Some(ids) => {
                    let placeholders: Vec<String> = (0..ids.len())
                        .map(|idx| format!("?{}", 9 + idx))
                        .collect();
                    format!("AND episode_id IN ({})", placeholders.join(", "))
                }
            };
            let sql = format!(
                "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                        valid_from, valid_until, ingested_at, supersedes_fact_id,
                        access_count, last_accessed_at
                 FROM facts
                 WHERE (?1 IS NULL OR layer = ?1)
                   AND (?2 IS NULL OR corpus = ?2)
                   {ep_clause}
                   AND status != 'retracted'
                   AND (?3 = 0 OR (status = 'active' AND (valid_until IS NULL OR valid_until > ?5)))
                   AND (?4 IS NULL OR (valid_from <= ?4 AND (valid_until IS NULL OR valid_until > ?4)))
                   AND (?6 = 0 OR (valid_from != ingested_at
                       AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=facts.episode_id AND src.event_time > ?4)))
                   AND id > ?7
                 ORDER BY id ASC
                 LIMIT ?8"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let mut bind_vals: Vec<SqlValue> =
                Vec::with_capacity(8 + ep_chunk.map_or(0, |c| c.len()));
            bind_vals.push(
                layer
                    .map(|s| SqlValue::Text(s.to_string()))
                    .unwrap_or(SqlValue::Null),
            );
            bind_vals.push(
                corpus
                    .map(|s| SqlValue::Text(s.to_string()))
                    .unwrap_or(SqlValue::Null),
            );
            bind_vals.push(SqlValue::Integer(current_only));
            bind_vals.push(
                ref_time
                    .map(|s| SqlValue::Text(s.to_string()))
                    .unwrap_or(SqlValue::Null),
            );
            bind_vals.push(SqlValue::Text(now_utc.clone()));
            bind_vals.push(SqlValue::Integer(strict_flag));
            bind_vals.push(SqlValue::Integer(i64::MIN));
            bind_vals.push(SqlValue::Integer(0));
            if let Some(ids) = ep_chunk {
                for &eid in ids {
                    bind_vals.push(SqlValue::Integer(eid));
                }
            }

            let mut after_id: i64 = i64::MIN;
            loop {
                let remaining_facts = max_facts.saturating_sub(facts.len());
                let batch_cap = remaining_facts.min(page_cap);
                let fetch_limit = batch_cap.saturating_add(1) as i64;
                bind_vals[6] = SqlValue::Integer(after_id);
                bind_vals[7] = SqlValue::Integer(fetch_limit);

                let rows = stmt
                    .query_map(params_from_iter(bind_vals.iter()), Self::row_to_fact)?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let got = rows.len();
                if got == 0 {
                    break;
                }
                if batch_cap == 0 {
                    truncated = true;
                    break;
                }
                for fact in rows.into_iter().take(batch_cap) {
                    let stmt_bytes = fact.statement.len();
                    if total_bytes.saturating_add(stmt_bytes) > max_bytes {
                        truncated = true;
                        break;
                    }
                    total_bytes += stmt_bytes;
                    after_id = fact.id;
                    total_scanned += 1;
                    facts.push(fact);
                }
                if truncated {
                    break;
                }
                if got < fetch_limit as usize {
                    break;
                }
                if remaining_facts <= batch_cap {
                    truncated = true;
                    break;
                }
            }
            if truncated {
                break;
            }
        }

        if dedup_eps.as_ref().is_some_and(|e| e.len() > MAX_EP_IN_CHUNK) {
            facts.sort_by_key(|f| f.id);
        }

        Ok(PagedFacts {
            facts,
            truncated,
            total_scanned,
        })
    }

    #[allow(dead_code)]
    fn get_fact_filtered(
        &self,
        id: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Option<Fact>> {
        let now_str = canonical_utc_rfc3339(Utc::now());
        let ref_time = as_of.unwrap_or(now_str.as_str());
        let historical: i64 = if as_of.is_some() { 1 } else { 0 };
        self.get_fact_filtered_at(id, layer, corpus, ref_time, historical, false)
    }

    fn get_fact_filtered_fast(
        &self,
        id: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<Option<Fact>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                    valid_from, valid_until, ingested_at, supersedes_fact_id,
                    access_count, last_accessed_at
             FROM facts
             WHERE id = ?1
               AND (?2 IS NULL OR layer = ?2)
               AND (?3 IS NULL OR corpus = ?3)",
        )?;
        stmt.query_row(params![id, layer, corpus], Self::row_to_fact)
            .optional()
            .map_err(Into::into)
    }

    fn get_fact_filtered_at(
        &self,
        id: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
        ref_time: &str,
        historical: i64,
        strict_valid_time: bool,
    ) -> Result<Option<Fact>> {
        let strict_flag: i64 = if strict_valid_time { 1 } else { 0 };
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                    valid_from, valid_until, ingested_at, supersedes_fact_id,
                    access_count, last_accessed_at
             FROM facts
             WHERE id = ?1
               AND (?2 IS NULL OR layer = ?2)
               AND (?3 IS NULL OR corpus = ?3)
               AND ((?5 = 0 AND status = 'active') OR (?5 = 1 AND status IN ('active', 'superseded')))
               AND valid_from <= ?4
               AND (valid_until IS NULL OR valid_until > ?4)
               AND (?6 = 0 OR valid_from != ingested_at)
               AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=facts.episode_id AND src.event_time > ?4)",
        )?;
        stmt.query_row(
            params![id, layer, corpus, ref_time, historical, strict_flag],
                |r| {
                    let fid: i64 = r.get(0)?;
                    let ep_id: i64 = r.get(1)?;
                    let lay: String = r.get(2)?;
                    let acc: i64 = r.get(11)?;
                    let last_acc: String = r.get(12)?;
                    let retention = ebbinghaus_retention(&last_acc, acc, &lay);
                    Ok(Fact {
                        id: fid,
                        episode_id: ep_id,
                        layer: lay,
                        corpus: r.get(3)?,
                        statement: r.get(4)?,
                        confidence: r.get(5)?,
                        status: r.get(6)?,
                        citation: format!("episode:{ep_id}#fact:{fid}"),
                        valid_from: r.get(7)?,
                        valid_until: r.get(8)?,
                        ingested_at: r.get(9)?,
                        supersedes_fact_id: r.get(10)?,
                        access_count: acc,
                        last_accessed_at: last_acc,
                        retention,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    fn row_to_fact(r: &rusqlite::Row<'_>) -> rusqlite::Result<Fact> {
        let fid: i64 = r.get(0)?;
        let ep_id: i64 = r.get(1)?;
        let lay: String = r.get(2)?;
        let acc: i64 = r.get(11)?;
        let last_acc: String = r.get(12)?;
        let retention = ebbinghaus_retention(&last_acc, acc, &lay);
        Ok(Fact {
            id: fid,
            episode_id: ep_id,
            layer: lay,
            corpus: r.get(3)?,
            statement: r.get(4)?,
            confidence: r.get(5)?,
            status: r.get(6)?,
            citation: format!("episode:{ep_id}#fact:{fid}"),
            valid_from: r.get(7)?,
            valid_until: r.get(8)?,
            ingested_at: r.get(9)?,
            supersedes_fact_id: r.get(10)?,
            access_count: acc,
            last_accessed_at: last_acc,
            retention,
        })
    }

    /// Fetch the immediate preceding and following facts in the same episode,
    /// strictly enforcing layer, corpus, active-status (unless `as_of` is set),
    /// and bi-temporal `as_of` validity bounds.
    pub fn episode_neighbor_facts(
        &self,
        episode_id: i64,
        fact_id: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<(Option<Fact>, Option<Fact>)> {
        self.episode_neighbor_facts_with_strict(episode_id, fact_id, layer, corpus, as_of, false)
    }

    pub fn episode_neighbor_facts_with_strict(
        &self,
        episode_id: i64,
        fact_id: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        strict_valid_time: bool,
    ) -> Result<(Option<Fact>, Option<Fact>)> {
        let as_of_canon = as_of
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let as_of = as_of_canon.as_deref();
        let now_str = canonical_utc_rfc3339(Utc::now());
        let ref_time = as_of.unwrap_or(now_str.as_str());
        let historical: i64 = if as_of.is_some() { 1 } else { 0 };
        let strict_flag: i64 = if strict_valid_time { 1 } else { 0 };

        let fast_all_eligible = historical == 0
            && !strict_valid_time
            && self.all_facts_currently_eligible(layer, corpus, ref_time);
        let (prev, next) = if fast_all_eligible {
            let mut prev_stmt = self.conn.prepare_cached(
                "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                        valid_from, valid_until, ingested_at, supersedes_fact_id,
                        access_count, last_accessed_at
                 FROM facts
                 WHERE episode_id = ?1
                   AND id < ?2
                   AND (?3 IS NULL OR layer = ?3)
                   AND (?4 IS NULL OR corpus = ?4)
                 ORDER BY id DESC
                 LIMIT 1",
            )?;
            let prev = prev_stmt
                .query_row(params![episode_id, fact_id, layer, corpus], Self::row_to_fact)
                .optional()?;
            let mut next_stmt = self.conn.prepare_cached(
                "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                        valid_from, valid_until, ingested_at, supersedes_fact_id,
                        access_count, last_accessed_at
                 FROM facts
                 WHERE episode_id = ?1
                   AND id > ?2
                   AND (?3 IS NULL OR layer = ?3)
                   AND (?4 IS NULL OR corpus = ?4)
                 ORDER BY id ASC
                 LIMIT 1",
            )?;
            let next = next_stmt
                .query_row(params![episode_id, fact_id, layer, corpus], Self::row_to_fact)
                .optional()?;
            (prev, next)
        } else {
            let mut prev_stmt = self.conn.prepare_cached(
                "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                        valid_from, valid_until, ingested_at, supersedes_fact_id,
                        access_count, last_accessed_at
                 FROM facts
                 WHERE episode_id = ?1
                   AND id < ?2
                   AND (?3 IS NULL OR layer = ?3)
                   AND (?4 IS NULL OR corpus = ?4)
                   AND ((?5 = 0 AND status = 'active') OR (?5 = 1 AND status IN ('active', 'superseded')))
                   AND valid_from <= ?6
                   AND (valid_until IS NULL OR valid_until > ?6)
                   AND (?7 = 0 OR valid_from != ingested_at)
                   AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=facts.episode_id AND src.event_time > ?6)
                 ORDER BY id DESC
                 LIMIT 1",
            )?;
            let prev = prev_stmt
                .query_row(
                    params![episode_id, fact_id, layer, corpus, historical, ref_time, strict_flag],
                    Self::row_to_fact,
                )
                .optional()?;
            let mut next_stmt = self.conn.prepare_cached(
                "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                        valid_from, valid_until, ingested_at, supersedes_fact_id,
                        access_count, last_accessed_at
                 FROM facts
                 WHERE episode_id = ?1
                   AND id > ?2
                   AND (?3 IS NULL OR layer = ?3)
                   AND (?4 IS NULL OR corpus = ?4)
                   AND ((?5 = 0 AND status = 'active') OR (?5 = 1 AND status IN ('active', 'superseded')))
                   AND valid_from <= ?6
                   AND (valid_until IS NULL OR valid_until > ?6)
                   AND (?7 = 0 OR valid_from != ingested_at)
                   AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=facts.episode_id AND src.event_time > ?6)
                 ORDER BY id ASC
                 LIMIT 1",
            )?;
            let next = next_stmt
                .query_row(
                    params![episode_id, fact_id, layer, corpus, historical, ref_time, strict_flag],
                    Self::row_to_fact,
                )
                .optional()?;
            (prev, next)
        };

        Ok((prev, next))
    }

    /// Extract a compact enclosing session/date/section header from line 1 of a multi-line
    /// episode (e.g. `[Session 5 | 2023-01-08]`, `[Note 3]`, `## Section`, `Session 5:`),
    /// returning None for single-line or non-header episodes.
    pub fn episode_enclosing_header(&self, episode_id: i64) -> Result<Option<String>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT content FROM episodes WHERE id = ?1")?;
        let content: Option<String> = stmt
            .query_row(params![episode_id], |r| r.get(0))
            .optional()?;
        let Some(content) = content else {
            return Ok(None);
        };
        if !content.contains('\n') {
            return Ok(None);
        }
        let first_line = content.lines().next().unwrap_or("").trim();
        if first_line.is_empty() || first_line.len() > 120 {
            return Ok(None);
        }
        let lower = first_line.to_ascii_lowercase();
        let is_header = (first_line.starts_with('[') && first_line.ends_with(']'))
            || first_line.starts_with('#')
            || lower.starts_with("session ")
            || lower.starts_with("date:")
            || lower.starts_with("note ")
            || (first_line.ends_with(':') && first_line.len() <= 64);
        if is_header {
            Ok(Some(first_line.to_string()))
        } else {
            Ok(None)
        }
    }

    pub fn episode_has_retired_or_superseded_facts(&self, episode_id: i64) -> Result<bool> {
        let exists: i64 = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM facts WHERE episode_id = ?1 AND status IN ('superseded', 'retired', 'retracted'))",
            params![episode_id],
            |r| r.get(0),
        )?;
        Ok(exists != 0)
    }

    /// D2: Deterministic positional occurrence lookup with strict_valid_time fail-closed guard.
    pub fn find_positional_occurrence(
        &self,
        predicate: &str,
        nth: usize,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        strict_valid_time: bool,
    ) -> Result<Option<Episode>> {
        if nth == 0 {
            return Ok(None);
        }
        let pred_lc = predicate.trim().to_ascii_lowercase();
        if pred_lc.is_empty() {
            return Ok(None);
        }
        let as_of_canon = as_of
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let as_of_ref = as_of_canon.as_deref();
        let now_str = canonical_utc_rfc3339(Utc::now());
        let ref_time = as_of_ref.unwrap_or(now_str.as_str());
        let strict_flag: i64 = if strict_valid_time { 1 } else { 0 };

        let mut stmt = self.conn.prepare(
            "SELECT e.id, e.layer, e.corpus, e.title, e.content, e.source, e.created_at
             FROM v06_parents e
             WHERE (?1 IS NULL OR e.layer = ?1)
               AND (?2 IS NULL OR e.corpus = ?2)
               AND (e.event_time IS NULL OR e.event_time <= ?4)
               AND NOT EXISTS(SELECT 1 FROM facts c WHERE c.episode_id=e.id
                       AND (c.valid_from > ?4 OR c.valid_until <= ?4 OR (?3=1 AND c.valid_from=c.ingested_at)))
               AND (
                    (?3 = 1 AND e.event_time IS NOT NULL AND TRIM(e.event_time) != '' AND e.event_time <= ?4)
                    OR (?3 = 0 AND (?5 IS NULL OR COALESCE(NULLIF(TRIM(e.event_time), ''), e.created_at) <= ?5))
               )
               AND NOT EXISTS (
                    SELECT 1 FROM event_tombstones t
                    WHERE e.producer_id IS NOT NULL AND e.event_id IS NOT NULL
                      AND t.producer_id = e.producer_id AND t.event_id = e.event_id
               )
             ORDER BY COALESCE(e.event_order, 9223372036854775807) ASC,
                      COALESCE(NULLIF(TRIM(e.event_time), ''), e.created_at) ASC,
                      e.id ASC",
        )?;

        let tokens: Vec<&str> = pred_lc
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.len() >= 2)
            .collect();
        let mut matched = 0usize;
        let rows = stmt.query_map(params![layer, corpus, strict_flag, ref_time, as_of_ref], |r| {
            Ok(Episode {
                id: r.get(0)?,
                layer: r.get(1)?,
                corpus: r.get(2)?,
                title: r.get(3)?,
                content: r.get(4)?,
                source: r.get(5)?,
                created_at: r.get(6)?,
            })
        })?;
        for row in rows {
            let ep = row?;
            let hay = format!("{} {}", ep.title, ep.content).to_ascii_lowercase();
            let is_match = if hay.contains(&pred_lc) {
                true
            } else if !tokens.is_empty() {
                tokens.iter().all(|tok| hay.contains(tok))
            } else {
                false
            };
            if is_match {
                matched += 1;
                if matched == nth {
                    return Ok(Some(ep));
                }
            }
        }
        Ok(None)
    }

    /// D7: Earliest upcoming activation (valid_from > ref_time) or expiration (valid_until > ref_time)
    /// across active facts in scope, generation-cached by (db_path, store_gen, layer, corpus) so
    /// 25K compile misses avoid repeated full-table scans while remaining 100% exact across transitions.
    pub fn next_temporal_horizon(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        ref_time: &str,
    ) -> Result<Option<String>> {
        #[allow(clippy::type_complexity)]
        static HORIZON_CACHE: std::sync::OnceLock<
            std::sync::Mutex<
                HashMap<
                    (PathBuf, DbFileIdentity, i64, Option<String>, Option<String>),
                    (String, Option<String>),
                >,
            >,
        > = std::sync::OnceLock::new();
        let sgen = self.store_gen()?;
        let cache_key = (
            self.db_path.clone(),
            self.db_identity,
            sgen,
            layer.map(str::to_string),
            corpus.map(str::to_string),
        );
        {
            let guard = HORIZON_CACHE
                .get_or_init(|| std::sync::Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((cached_ref, cached_horizon)) = guard.get(&cache_key)
                && ref_time >= cached_ref.as_str()
                && cached_horizon.as_deref().is_none_or(|ts| ref_time < ts)
            {
                return Ok(cached_horizon.clone());
            }
        }
        let horizon: Option<String> = self.conn.query_row(
            "SELECT MIN(ts) FROM (
                 SELECT MIN(valid_from) AS ts FROM facts
                  WHERE status = 'active'
                    AND (?1 IS NULL OR layer = ?1)
                    AND (?2 IS NULL OR corpus = ?2)
                    AND valid_from > ?3
                 UNION ALL
                 SELECT MIN(valid_until) AS ts FROM facts
                  WHERE status = 'active'
                    AND (?1 IS NULL OR layer = ?1)
                    AND (?2 IS NULL OR corpus = ?2)
                    AND valid_until IS NOT NULL AND valid_until > ?3
                 UNION ALL
                 SELECT MIN(event_time) AS ts FROM episodes
                  WHERE event_time > ?3
                    AND (?1 IS NULL OR layer = ?1)
                    AND (?2 IS NULL OR corpus = ?2)
             ) WHERE ts IS NOT NULL",
            params![layer, corpus, ref_time],
            |r| r.get(0),
        )?;
        {
            let mut guard = HORIZON_CACHE
                .get_or_init(|| std::sync::Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.len() >= 512 {
                guard.clear();
            }
            guard.insert(cache_key, (ref_time.to_string(), horizon.clone()));
        }
        Ok(horizon)
    }

    /// Generation- and horizon-cached exact check: returns true iff EVERY fact in
    /// `(layer, corpus)` is currently `status = 'active'` with `valid_from <= ref_time`
    /// and `(valid_until IS NULL OR valid_until > ref_time)`. When true (and `!historical && !strict_valid_time`),
    /// FTS5 lexical search can safely omit per-row status/timestamp column decoding with 100% identical results.
    fn all_facts_currently_eligible(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        ref_time: &str,
    ) -> bool {
        #[allow(clippy::type_complexity)]
        static ELIG_CACHE: std::sync::OnceLock<
            std::sync::Mutex<
                HashMap<
                    (PathBuf, DbFileIdentity, i64, Option<String>, Option<String>),
                    (String, Option<String>, bool),
                >,
            >,
        > = std::sync::OnceLock::new();
        let Ok(sgen) = self.store_gen() else { return false; };
        let cache_key = (
            self.db_path.clone(),
            self.db_identity,
            sgen,
            layer.map(str::to_string),
            corpus.map(str::to_string),
        );
        {
            let guard = ELIG_CACHE
                .get_or_init(|| std::sync::Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((cached_ref, cached_horizon, all_elig)) = guard.get(&cache_key)
                && ref_time >= cached_ref.as_str()
                && cached_horizon.as_deref().is_none_or(|ts| ref_time < ts)
            {
                return *all_elig;
            }
        }
        let has_ineligible: i64 = self
            .conn
            .query_row(
                "SELECT EXISTS(
                     SELECT 1 FROM facts
                     WHERE (?1 IS NULL OR layer = ?1)
                       AND (?2 IS NULL OR corpus = ?2)
                       AND (status != 'active' OR valid_from > ?3 OR (valid_until IS NOT NULL AND valid_until <= ?3))
                 ) OR EXISTS(SELECT 1 FROM episodes WHERE event_time > ?3)",
                params![layer, corpus, ref_time],
                |r| r.get(0),
            )
            .unwrap_or(1);
        let all_elig = has_ineligible == 0;
        let Ok(horizon) = self.next_temporal_horizon(layer, corpus, ref_time) else { return false; };
        {
            let mut guard = ELIG_CACHE
                .get_or_init(|| std::sync::Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.len() >= 512 {
                guard.clear();
            }
            guard.insert(cache_key, (ref_time.to_string(), horizon, all_elig));
        }
        all_elig
    }

    pub(crate) fn compile_parent(&self, id:i64, layer:Option<&str>, corpus:Option<&str>,
        as_of:Option<&str>, now:&str, strict:bool) -> Result<Option<String>> {
        if as_of.is_none() && !strict && self.all_facts_currently_eligible(layer,corpus,now) {
            return Ok(self.conn.prepare_cached(
                "SELECT content FROM episodes e WHERE e.id=?1 AND (e.event_time IS NULL OR e.event_time<=?2)
                 AND (?3 IS NULL OR e.layer=?3) AND (?4 IS NULL OR e.corpus=?4)
                 AND NOT EXISTS(SELECT 1 FROM v06_sources WHERE episode_id=e.id)"
            )?.query_row(params![id,now,layer,corpus], |r| r.get(0)).optional()?);
        }
        Ok(self.get_episode_filtered(id,layer,corpus,as_of.unwrap_or(now),strict)?.map(|ep| ep.content))
    }

    /// Returns active+superseded non-withdrawn facts participating in explicit `supersedes_fact_id` chains
    /// inside `(layer, corpus)`. Empty vector when no confirmed links exist (zero cost on unlinked corpora).
    pub(crate) fn confirmed_chain_facts(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<Vec<Fact>> {
        // Fast covering-index exit via idx_facts_supersedes when no explicit links exist.
        let has_any_link: bool = self
            .conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM facts WHERE supersedes_fact_id IS NOT NULL LIMIT 1)",
                [],
                |r| r.get(0),
            )
            .unwrap_or(true);
        if !has_any_link {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare(
            "WITH linked_children(id, lay, corp, sup) AS (
                 SELECT c.id, c.layer, c.corpus, c.supersedes_fact_id
                 FROM facts c
                 WHERE c.supersedes_fact_id > 0
                   AND (?1 IS NULL OR c.layer = ?1)
                   AND (?2 IS NULL OR c.corpus = ?2)
                   AND c.status IN ('active', 'superseded')
                   AND NOT EXISTS(SELECT 1 FROM v06_sources s2 WHERE s2.episode_id = c.episode_id)
             ),
             linked(id) AS (
                 SELECT id FROM linked_children
                 UNION
                 SELECT lc.sup FROM linked_children lc
                 JOIN facts p ON p.id = lc.sup AND p.layer = lc.lay AND p.corpus = lc.corp
             )
             SELECT f.id, f.episode_id, f.layer, f.corpus, f.statement, f.confidence, f.status,
                    f.valid_from, f.valid_until, f.ingested_at, f.supersedes_fact_id,
                    f.access_count, f.last_accessed_at
             FROM linked
             JOIN facts f ON f.id = linked.id
             WHERE (?1 IS NULL OR f.layer = ?1)
               AND (?2 IS NULL OR f.corpus = ?2)
               AND f.status IN ('active', 'superseded')
               AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = f.episode_id)
             ORDER BY f.valid_from ASC, f.id ASC",
        )?;
        let rows = stmt
            .query_map(params![layer, corpus], |r| {
                let fid: i64 = r.get(0)?;
                let ep_id: i64 = r.get(1)?;
                let lay: String = r.get(2)?;
                let acc: i64 = r.get(11)?;
                let last_acc: String = r.get(12)?;
                let retention = ebbinghaus_retention(&last_acc, acc, &lay);
                Ok(Fact {
                    id: fid,
                    episode_id: ep_id,
                    layer: lay,
                    corpus: r.get(3)?,
                    statement: r.get(4)?,
                    confidence: r.get(5)?,
                    status: r.get(6)?,
                    citation: format!("episode:{ep_id}#fact:{fid}"),
                    valid_from: r.get(7)?,
                    valid_until: r.get(8)?,
                    ingested_at: r.get(9)?,
                    supersedes_fact_id: r.get(10)?,
                    access_count: acc,
                    last_accessed_at: last_acc,
                    retention,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    #[cfg(test)]
    pub(crate) fn set_episode_role_for_test(&self, id: i64, role: &str) -> Result<()> {
        self.conn
            .execute("UPDATE episodes SET role = ?1 WHERE id = ?2", params![role, id])?;
        Ok(())
    }

    /// Trusted episode provenance for non-withdrawn episodes (preserves superseded parents).
    fn ensure_supersede_role_allowed_on(
        tx: &rusqlite::Connection,
        new_episode_id: i64,
        old_fact_id: i64,
    ) -> Result<()> {
        let new_role: Option<String> = tx
            .query_row(
                "SELECT role FROM episodes WHERE id = ?1",
                params![new_episode_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        let old_role: Option<String> = tx
            .query_row(
                "SELECT e.role FROM facts f JOIN episodes e ON e.id = f.episode_id WHERE f.id = ?1",
                params![old_fact_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        ensure!(
            supersession_roles_allow(old_role.as_deref(), new_role.as_deref()),
            "assistant episode cannot supersede user fact {old_fact_id}"
        );
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn episode_temporal_fields(
        &self,
        episode_id: i64,
        cache: &mut std::collections::HashMap<i64, (Option<String>, Option<String>)>,
    ) -> Result<(Option<String>, Option<String>)> {
        if let Some(hit) = cache.get(&episode_id) {
            return Ok(hit.clone());
        }
        let fields = self
            .episode_provenance(episode_id)?
            .map(|(_, event_time, source_time_basis, _)| (event_time, source_time_basis))
            .unwrap_or((None, None));
        cache.insert(episode_id, fields.clone());
        Ok(fields)
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn episode_provenance(
        &self,
        id: i64,
    ) -> Result<Option<(Option<String>, Option<String>, Option<String>, Option<i64>)>> {
        self.conn
            .query_row(
                "SELECT role, event_time, source_time_basis, event_order
                 FROM episodes e
                 WHERE e.id = ?1
                   AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = e.id)",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()
            .map_err(Into::into)
    }

    pub(crate) fn get_episode_filtered(
        &self,
        id: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
        ref_time: &str,
        strict_valid_time: bool,
    ) -> Result<Option<Episode>> {
        let strict_flag: i64 = if strict_valid_time { 1 } else { 0 };
        self.conn
            .query_row(
                "SELECT id, layer, corpus, title, content, source, created_at
                 FROM v06_parents e
                 WHERE id = ?1
                   AND (?2 IS NULL OR layer = ?2)
                   AND (?3 IS NULL OR corpus = ?3)
                   AND (?4 = 0 OR (e.event_time IS NOT NULL AND TRIM(e.event_time) != '' AND e.event_time <= ?5))
                   AND (e.event_time IS NULL OR e.event_time <= ?5)
                   AND NOT EXISTS(SELECT 1 FROM facts c WHERE c.episode_id=e.id
                       AND (c.valid_from > ?5 OR c.valid_until <= ?5 OR (?4=1 AND c.valid_from=c.ingested_at)))",
                params![id, layer, corpus, strict_flag, ref_time],
                |r| {
                    Ok(Episode {
                        id: r.get(0)?,
                        layer: r.get(1)?,
                        corpus: r.get(2)?,
                        title: r.get(3)?,
                        content: r.get(4)?,
                        source: r.get(5)?,
                        created_at: r.get(6)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn touch_facts(&self, ids: &[i64]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let now = canonical_utc_rfc3339(Utc::now());
        if ids.len() == 1 {
            let mut stmt = self.conn.prepare_cached(
                "UPDATE facts SET access_count = access_count + 1, last_accessed_at = ?1 WHERE id = ?2",
            )?;
            stmt.execute(params![now, ids[0]])?;
            return Ok(());
        }
        const CHUNK: usize = 500;
        if ids.len() <= CHUNK {
            let mut sql = String::from(
                "UPDATE facts SET access_count = access_count + 1, last_accessed_at = ?1 WHERE id IN (",
            );
            for idx in 0..ids.len() {
                if idx > 0 {
                    sql.push(',');
                }
                sql.push('?');
            }
            sql.push(')');
            let mut bound: Vec<rusqlite::types::Value> = Vec::with_capacity(ids.len() + 1);
            bound.push(rusqlite::types::Value::Text(now));
            for &id in ids {
                bound.push(rusqlite::types::Value::Integer(id));
            }
            self.conn
                .execute(&sql, rusqlite::params_from_iter(bound))?;
            return Ok(());
        }
        let tx = self.begin_immediate_tx()?;
        for chunk in ids.chunks(CHUNK) {
            let mut sql = String::from(
                "UPDATE facts SET access_count = access_count + 1, last_accessed_at = ?1 WHERE id IN (",
            );
            for idx in 0..chunk.len() {
                if idx > 0 {
                    sql.push(',');
                }
                sql.push('?');
            }
            sql.push(')');
            let mut bound: Vec<rusqlite::types::Value> = Vec::with_capacity(chunk.len() + 1);
            bound.push(rusqlite::types::Value::Text(now.clone()));
            for &id in chunk {
                bound.push(rusqlite::types::Value::Integer(id));
            }
            tx.execute(&sql, rusqlite::params_from_iter(bound))?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn folio_entries(&self, limit: usize) -> Result<Vec<FolioEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, ts, action, layer, corpus, entity_id, summary, prev_hash, entry_hash
             FROM folio_audit
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit.min(500) as i64], |r| {
                Ok(FolioEntry {
                    id: r.get(0)?,
                    ts: r.get(1)?,
                    action: r.get(2)?,
                    layer: r.get(3)?,
                    corpus: r.get(4)?,
                    entity_id: r.get(5)?,
                    summary: r.get(6)?,
                    prev_hash: r.get(7)?,
                    entry_hash: r.get(8)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Backward-compatible lexical recall over Episodes and Facts with FTS5 BM25
    /// and Memory Graph PPR expansion (no 200-record cap).
    pub fn search_records(
        &self,
        query: &str,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Value>> {
        self.search_records_hybrid(query, None, layer, corpus, as_of, limit)
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_memory_graph_ppr(
        &self,
        stage1_seeds: &[(RecordKey, f64)],
        existing_fact_ids: &HashSet<i64>,
        layer: Option<&str>,
        corpus: Option<&str>,
        ref_time: &str,
        historical: i64,
        strict_valid_time: bool,
        max_expanded: usize,
    ) -> Result<Vec<(Fact, f64, usize)>> {
        if stage1_seeds.is_empty() || max_expanded == 0 {
            return Ok(Vec::new());
        }
        let strict_flag: i64 = if strict_valid_time { 1 } else { 0 };

        let mut seeds: HashMap<String, f64> = HashMap::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();
        let mut visited: HashSet<String> = HashSet::new();

        for (key, score) in stage1_seeds.iter().take(15) {
            let node = match key {
                RecordKey::Fact(id) => format!("fact:{id}"),
                RecordKey::Episode(id) => format!("episode:{id}"),
            };
            *seeds.entry(node.clone()).or_insert(0.0) += score.max(0.001);
            if visited.insert(node.clone()) {
                queue.push_back((node, 0));
            }
        }

        const MAX_DEPTH: usize = 4;
        const MAX_EDGES: usize = 512;
        const MAX_VISITED_NODES: usize = 256;
        const PER_NODE_LIMIT: i64 = 32;

        struct LocalSubgraph {
            edges: Vec<(String, String)>,
            seen_edges: HashSet<(String, String)>,
            adj: HashMap<String, Vec<String>>,
        }
        impl LocalSubgraph {
            fn is_full(&self) -> bool {
                self.edges.len() >= MAX_EDGES
            }
            fn add_edge(&mut self, u: String, v: String) {
                if self.is_full() {
                    return;
                }
                let pair = if u <= v {
                    (u.clone(), v.clone())
                } else {
                    (v.clone(), u.clone())
                };
                if self.seen_edges.insert(pair) {
                    self.adj.entry(u.clone()).or_default().push(v.clone());
                    self.adj.entry(v.clone()).or_default().push(u.clone());
                    self.edges.push((u, v));
                }
            }
        }

        let mut graph = LocalSubgraph {
            edges: Vec::new(),
            seen_edges: HashSet::new(),
            adj: HashMap::new(),
        };

        while let Some((node, depth)) = queue.pop_front() {
            if depth >= MAX_DEPTH || graph.is_full() {
                continue;
            }
            if let Some(fid_str) = node.strip_prefix("fact:")
                && let Ok(fid) = fid_str.parse::<i64>()
            {
                // fact <-> episode and scoped fact <-> supersedes_fact_id
                if let Some((ep_id, sup_id)) = self
                    .conn
                    .query_row(
                        "SELECT episode_id, supersedes_fact_id FROM facts WHERE id = ?1",
                        params![fid],
                        |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<i64>>(1)?)),
                    )
                    .optional()?
                {
                    let ep_node = format!("episode:{ep_id}");
                    graph.add_edge(node.clone(), ep_node.clone());
                    if depth + 1 < MAX_DEPTH
                        && visited.len() < MAX_VISITED_NODES
                        && visited.insert(ep_node.clone())
                    {
                        queue.push_back((ep_node, depth + 1));
                    }
                    if let Some(old_id) = sup_id
                        && self.get_fact_filtered_at(old_id, layer, corpus, ref_time, historical, strict_valid_time)?.is_some()
                    {
                        let old_node = format!("fact:{old_id}");
                        graph.add_edge(node.clone(), old_node.clone());
                        if depth + 1 < MAX_DEPTH
                            && visited.len() < MAX_VISITED_NODES
                            && visited.insert(old_node.clone())
                        {
                            queue.push_back((old_node, depth + 1));
                        }
                    }
                }
                // Scoped reverse supersedes edges (newer facts superseding fid)
                let mut rev_stmt = self.conn.prepare_cached(
                    "SELECT id FROM facts
                     WHERE supersedes_fact_id = ?1
                       AND (?2 IS NULL OR layer = ?2)
                       AND (?3 IS NULL OR corpus = ?3)
                       AND ((?5 = 0 AND status = 'active') OR (?5 = 1 AND status IN ('active', 'superseded')))
                       AND valid_from <= ?4
                       AND (valid_until IS NULL OR valid_until > ?4)
                       AND (?6 = 0 OR valid_from != ingested_at)
                   AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=facts.episode_id AND src.event_time > ?4)
                     LIMIT ?7",
                )?;
                let rev_ids: Vec<i64> = rev_stmt
                    .query_map(params![fid, layer, corpus, ref_time, historical, strict_flag, PER_NODE_LIMIT], |r| {
                        r.get(0)
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                drop(rev_stmt);
                for newer_id in rev_ids {
                    if graph.is_full() {
                        break;
                    }
                    let newer_node = format!("fact:{newer_id}");
                    graph.add_edge(node.clone(), newer_node.clone());
                    if depth + 1 < MAX_DEPTH
                        && visited.len() < MAX_VISITED_NODES
                        && visited.insert(newer_node.clone())
                    {
                        queue.push_back((newer_node, depth + 1));
                    }
                }
                // fact <-> entity
                let mut ent_stmt = self.conn.prepare_cached(
                    "SELECT DISTINCT entity_id FROM fact_entities WHERE fact_id = ?1 LIMIT ?2",
                )?;
                let ent_ids: Vec<i64> = ent_stmt
                    .query_map(params![fid, PER_NODE_LIMIT], |r| r.get(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                drop(ent_stmt);
                for eid in ent_ids {
                    if graph.is_full() {
                        break;
                    }
                    let ent_node = format!("entity:{eid}");
                    graph.add_edge(node.clone(), ent_node.clone());
                    if depth + 1 < MAX_DEPTH
                        && visited.len() < MAX_VISITED_NODES
                        && visited.insert(ent_node.clone())
                    {
                        queue.push_back((ent_node, depth + 1));
                    }
                }
            } else if let Some(ep_str) = node.strip_prefix("episode:")
                && let Ok(ep_id) = ep_str.parse::<i64>()
            {
                let mut f_stmt = self.conn.prepare_cached(
                    "SELECT id FROM facts
                     WHERE episode_id = ?1
                       AND (?2 IS NULL OR layer = ?2)
                       AND (?3 IS NULL OR corpus = ?3)
                       AND ((?5 = 0 AND status = 'active') OR (?5 = 1 AND status IN ('active', 'superseded')))
                       AND valid_from <= ?4
                       AND (valid_until IS NULL OR valid_until > ?4)
                       AND (?6 = 0 OR valid_from != ingested_at)
                   AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=facts.episode_id AND src.event_time > ?4)
                     ORDER BY id DESC
                     LIMIT ?7",
                )?;
                let fids: Vec<i64> = f_stmt
                    .query_map(params![ep_id, layer, corpus, ref_time, historical, strict_flag, PER_NODE_LIMIT], |r| {
                        r.get(0)
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                drop(f_stmt);
                for fid in fids {
                    if graph.is_full() {
                        break;
                    }
                    let f_node = format!("fact:{fid}");
                    graph.add_edge(node.clone(), f_node.clone());
                    if depth + 1 < MAX_DEPTH
                        && visited.len() < MAX_VISITED_NODES
                        && visited.insert(f_node.clone())
                    {
                        queue.push_back((f_node, depth + 1));
                    }
                }
            } else if let Some(ent_str) = node.strip_prefix("entity:")
                && let Ok(ent_id) = ent_str.parse::<i64>()
            {
                let mut f_stmt = self.conn.prepare_cached(
                    "SELECT DISTINCT fe.fact_id
                     FROM fact_entities fe
                     JOIN facts f ON f.id = fe.fact_id
                     WHERE fe.entity_id = ?1
                       AND (?2 IS NULL OR f.layer = ?2)
                       AND (?3 IS NULL OR f.corpus = ?3)
                       AND ((?5 = 0 AND f.status = 'active') OR (?5 = 1 AND f.status IN ('active', 'superseded')))
                       AND f.valid_from <= ?4
                       AND (f.valid_until IS NULL OR f.valid_until > ?4)
                       AND (?6 = 0 OR f.valid_from != f.ingested_at)
                   AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=f.episode_id AND src.event_time > ?4)
                     ORDER BY fe.fact_id DESC
                     LIMIT ?7",
                )?;
                let fids: Vec<i64> = f_stmt
                    .query_map(params![ent_id, layer, corpus, ref_time, historical, strict_flag, PER_NODE_LIMIT], |r| {
                        r.get(0)
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                drop(f_stmt);
                for fid in fids {
                    if graph.is_full() {
                        break;
                    }
                    let f_node = format!("fact:{fid}");
                    graph.add_edge(node.clone(), f_node.clone());
                    if depth + 1 < MAX_DEPTH
                        && visited.len() < MAX_VISITED_NODES
                        && visited.insert(f_node.clone())
                    {
                        queue.push_back((f_node, depth + 1));
                    }
                }

                // HippoRAG-2 dense/lexical entity synonymy traversal (bounded).
                let mut syn_stmt = self.conn.prepare_cached(
                    "SELECT entity_b
                     FROM entity_synonym_edges
                     WHERE entity_a = ?1
                     ORDER BY similarity DESC, entity_b ASC
                     LIMIT ?2",
                )?;
                let syn_ids: Vec<i64> = syn_stmt
                    .query_map(params![ent_id, PER_NODE_LIMIT.min(16)], |r| r.get(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                drop(syn_stmt);
                for syn_id in syn_ids {
                    if graph.is_full() {
                        break;
                    }
                    let syn_node = format!("entity:{syn_id}");
                    graph.add_edge(node.clone(), syn_node.clone());
                    if depth + 1 < MAX_DEPTH
                        && visited.len() < MAX_VISITED_NODES
                        && visited.insert(syn_node.clone())
                    {
                        queue.push_back((syn_node, depth + 1));
                    }
                }
            }
        }

        let LocalSubgraph { edges, adj, .. } = graph;
        if edges.is_empty() {
            return Ok(Vec::new());
        }

        // Exact shortest-path hop distances from the Stage-1 seed set over the Memory Graph.
        let mut hop_distances: HashMap<String, usize> = HashMap::new();
        let mut bfs: VecDeque<String> = VecDeque::new();
        for seed in seeds.keys() {
            hop_distances.insert(seed.clone(), 0);
            bfs.push_back(seed.clone());
        }
        while let Some(curr) = bfs.pop_front() {
            let d = hop_distances[&curr];
            if let Some(nbrs) = adj.get(&curr) {
                for nxt in nbrs {
                    if !hop_distances.contains_key(nxt) {
                        hop_distances.insert(nxt.clone(), d + 1);
                        bfs.push_back(nxt.clone());
                    }
                }
            }
        }

        let ppr_scores = personalized_pagerank(&edges, &seeds, 0.85, 15);
        let mut ranked_nodes: Vec<(i64, f64, usize)> = ppr_scores
            .into_iter()
            .filter_map(|(node, ppr_score)| {
                if ppr_score <= 0.0 {
                    return None;
                }
                let fid = node.strip_prefix("fact:")?.parse::<i64>().ok()?;
                if existing_fact_ids.contains(&fid) {
                    return None;
                }
                let dist = hop_distances.get(&node).copied().unwrap_or(1).max(1);
                Some((fid, ppr_score, dist))
            })
            .collect();

        ranked_nodes.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.2.cmp(&b.2)).then(a.0.cmp(&b.0)));

        let mut expanded = Vec::new();
        for (fid, ppr_score, dist) in ranked_nodes {
            if expanded.len() >= max_expanded {
                break;
            }
            if let Some(fact) = self.get_fact_filtered_at(fid, layer, corpus, ref_time, historical, strict_valid_time)? {
                expanded.push((fact, ppr_score, dist));
            }
        }
        Ok(expanded)
    }

    /// Exact f32 SQLite cosine rescoring for a batch of candidate keys under the
    /// active `(layer, corpus, as_of)` metadata filters. Used by both the DiskANN
    /// and in-RAM ANN paths to rescore candidates and lexical hits without duplicating SQL.
    #[allow(clippy::too_many_arguments)]
    fn rescore_record_keys_exact<F>(
        &self,
        keys: impl IntoIterator<Item = RecordKey>,
        qvec: &[f32],
        model: &str,
        dim: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
        ref_time: &str,
        historical: i64,
        strict_valid_time: bool,
        on_score: &mut F,
    ) -> Result<usize>
    where
        F: FnMut(RecordKey, f64),
    {
        let strict_flag: i64 = if strict_valid_time { 1 } else { 0 };
        let mut fact_rescore = self.conn.prepare_cached(
            "SELECT mv.vector
             FROM memory_vectors mv
             JOIN facts f ON f.id = mv.record_id
             WHERE mv.record_type = 'fact'
               AND mv.record_id = ?1
               AND mv.model = ?2
               AND mv.dim = ?3
               AND (?4 IS NULL OR f.layer = ?4)
               AND (?5 IS NULL OR f.corpus = ?5)
               AND ((?7 = 0 AND f.status = 'active') OR (?7 = 1 AND f.status IN ('active', 'superseded')))
               AND f.valid_from <= ?6
               AND (f.valid_until IS NULL OR f.valid_until > ?6)
               AND (?8 = 0 OR f.valid_from != f.ingested_at)
                   AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=f.episode_id AND src.event_time > ?6)",
        )?;
        let mut ep_rescore = self.conn.prepare_cached(
            "SELECT mv.vector
             FROM memory_vectors mv
             JOIN v06_parents e ON e.id = mv.record_id
             WHERE mv.record_type = 'episode'
               AND mv.record_id = ?1
               AND mv.model = ?2
               AND mv.dim = ?3
               AND (?4 IS NULL OR e.layer = ?4)
               AND (?5 IS NULL OR e.corpus = ?5)
               AND (?6 = 0 OR (e.event_time IS NOT NULL AND TRIM(e.event_time) != '' AND e.event_time <= ?7))
                   AND (e.event_time IS NULL OR e.event_time <= ?7)
                   AND NOT EXISTS(SELECT 1 FROM facts c WHERE c.episode_id=e.id
                       AND (c.valid_from > ?7 OR c.valid_until <= ?7 OR (?6=1 AND c.valid_from=c.ingested_at)))",
        )?;
        let mut matched = 0usize;
        for key in keys {
            match key {
                RecordKey::Fact(fid) => {
                    let mut rows =
                        fact_rescore.query(params![fid, model, dim, layer, corpus, ref_time, historical, strict_flag])?;
                    if let Some(row) = rows.next()? {
                        let blob = row.get_ref(0)?.as_blob()?;
                        if let Some(sim) = cosine_similarity_le_bytes(qvec, blob) {
                            on_score(RecordKey::Fact(fid), sim);
                            matched += 1;
                        }
                    }
                }
                RecordKey::Episode(eid) => {
                    let mut rows = ep_rescore.query(params![eid, model, dim, layer, corpus, strict_flag, ref_time])?;
                    if let Some(row) = rows.next()? {
                        let blob = row.get_ref(0)?.as_blob()?;
                        if let Some(sim) = cosine_similarity_le_bytes(qvec, blob) {
                            on_score(RecordKey::Episode(eid), sim);
                            matched += 1;
                        }
                    }
                }
            }
        }
        Ok(matched)
    }

    /// Resolve a verifiable `(model, dim)` vector space for hybrid search.
    /// Never guesses across competing same-dimension models: returns explicit
    /// lexical fallback reason if no single compatible space can be verified.
    fn resolve_query_vector_space(
        &self,
        query_model: Option<&str>,
        dim: usize,
    ) -> Result<std::result::Result<String, String>> {
        if dim == 0 {
            return Ok(Err("empty_query_vector".to_string()));
        }
        if let Some(m) = query_model.map(str::trim).filter(|s| !s.is_empty()) {
            let has_space: bool = self.conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM memory_vectors WHERE model = ?1 AND dim = ?2 LIMIT 1)",
                params![m, dim as i64],
                |r| r.get(0),
            )?;
            if has_space {
                return Ok(Ok(m.to_string()));
            }
            return Ok(Err(format!("no_compatible_vectors_for_model:{m}:dim:{dim}")));
        }

        // Legacy model-less interface: allow vector search ONLY when there is a single
        // demonstrably compatible model space for this dimension.
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT model FROM memory_vectors WHERE dim = ?1 LIMIT 2",
        )?;
        let models: Vec<String> = stmt
            .query_map(params![dim as i64], |r| r.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        match models.as_slice() {
            [] => Ok(Err(format!("no_vectors_for_dimension:{dim}"))),
            [only] if !only.trim().is_empty() => Ok(Ok(only.trim().to_string())),
            _ => Ok(Err(format!(
                "ambiguous_unverified_query_model_multiple_spaces:dim:{dim}"
            ))),
        }
    }

    /// Keep one scope per pooled connection. FTS5's Okapi BM25 (k1=1.2, b=0.75)
    /// uses index-wide phrase counts and lengths, even with a filtered JOIN.
    /// Copy only in-scope postings, using the original indexed text (including
    /// date enrichment). Contentless indexes need no second copy of the bodies.
    /// The caller holds a snapshot through both ranked queries.
    fn prepare_scoped_fts(&self, corpus: &str, layer: Option<&str>) -> Result<()> {
        self.conn.execute_batch(
            "CREATE TEMP TABLE IF NOT EXISTS lexical_scope(
                 corpus TEXT NOT NULL, layer TEXT, store_gen INTEGER NOT NULL
             );",
        )?;
        let generation = self.store_gen()?;
        let current: bool = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM temp.lexical_scope
                           WHERE corpus = ?1 AND layer IS ?2 AND store_gen = ?3)",
            params![corpus, layer, generation],
            |r| r.get(0),
        )?;
        if current {
            return Ok(());
        }
        self.conn.execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS temp.local_facts USING fts5(statement, content='');
             CREATE VIRTUAL TABLE IF NOT EXISTS temp.local_episodes USING fts5(title, content, content='');
             INSERT INTO temp.local_facts(local_facts) VALUES('delete-all');
             INSERT INTO temp.local_episodes(local_episodes) VALUES('delete-all');
             DELETE FROM temp.lexical_scope;",
        )?;
        // Drive rowid lookups from metadata so foreign bodies are never tokenized.
        let layer_filter = if layer.is_some() { "AND m.layer = ?1" } else { "" };
        self.conn.execute(
            &format!(
                "INSERT INTO temp.local_facts(rowid, statement)
                 SELECT m.id, ft.statement FROM facts m CROSS JOIN facts_fts ft
                 WHERE m.corpus = ?2 {layer_filter} AND ft.rowid = m.id"
            ),
            params![layer, corpus],
        )?;
        self.conn.execute(
            &format!(
                "INSERT INTO temp.local_episodes(rowid, title, content)
                 SELECT m.id, ft.title, ft.content FROM episodes m CROSS JOIN episodes_fts ft
                 WHERE m.corpus = ?2 {layer_filter} AND ft.rowid = m.id"
            ),
            params![layer, corpus],
        )?;
        self.conn.execute(
            "INSERT INTO temp.lexical_scope VALUES (?1, ?2, ?3)",
            params![corpus, layer, generation],
        )?;
        Ok(())
    }

    /// Unified Hybrid Memory Search:
    /// 1. Full-corpus FTS5 BM25 lexical recall (zero 200-record cap)
    /// 2. Matching-dimension f32 vector cosine scan (zero hard cosine cutoff)
    /// 3. Reciprocal Rank Fusion (k=60) modulated by confidence * retention * status_mult
    /// 4. Multi-hop Personalized PageRank over episode <-> fact <-> entity & supersedes edges
    pub fn search_records_hybrid(
        &self,
        query: &str,
        query_vector: Option<&[f32]>,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Value>> {
        self.search_records_hybrid_with_model(query, query_vector, None, layer, corpus, as_of, limit)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_records_hybrid_with_model(
        &self,
        query: &str,
        query_vector: Option<&[f32]>,
        query_model: Option<&str>,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Value>> {
        Ok(self
            .search_records_hybrid_detailed(
                query,
                query_vector,
                query_model,
                layer,
                corpus,
                as_of,
                limit,
            )?
            .hits)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_records_hybrid_detailed(
        &self,
        query: &str,
        query_vector: Option<&[f32]>,
        query_model: Option<&str>,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        limit: usize,
    ) -> Result<HybridSearchOutput> {
        self.search_records_hybrid_with_options(
            query,
            query_vector,
            layer,
            corpus,
            as_of,
            limit,
            HybridSearchOptions {
                query_model: query_model.map(str::to_string),
                touch_on_search: true,
                strict_valid_time: false,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_records_hybrid_with_options(
        &self,
        query: &str,
        query_vector: Option<&[f32]>,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        limit: usize,
        opts: HybridSearchOptions,
    ) -> Result<HybridSearchOutput> {
        search::validate_query(query)?;
        let query_model = opts.query_model.as_deref();
        let touch_on_search = opts.touch_on_search;
        let strict_valid_time = opts.strict_valid_time;
        let strict_flag: i64 = if strict_valid_time { 1 } else { 0 };
        let as_of_canon = as_of
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let as_of = as_of_canon.as_deref();
        let now_str = canonical_utc_rfc3339(Utc::now());
        let ref_time = as_of.unwrap_or(now_str.as_str());
        let historical: i64 = if as_of.is_some() { 1 } else { 0 };
        if limit == 0 {
            return Ok(HybridSearchOutput {
                hits: Vec::new(),
                vector_status: VectorSearchStatus::NotRequested,
                vector_model: None,
                vector_dim: None,
                fallback_reason: None,
                truncated_by_limit_count: 0,
            });
        }
        let capped_limit = limit.min(100);
        let pool_cap = (capped_limit.max(50) * 5).clamp(250, 1000);
        let pool_limit = pool_cap as i64;
        let fts_query = sanitize_fts5_query(query);
        let valid_qvec = query_vector.filter(|v| !v.is_empty() && v.iter().all(|x| x.is_finite()));

        if fts_query.is_none() && valid_qvec.is_none() {
            return Ok(HybridSearchOutput {
                hits: Vec::new(),
                vector_status: VectorSearchStatus::NotRequested,
                vector_model: None,
                vector_dim: None,
                fallback_reason: None,
                truncated_by_limit_count: 0,
            });
        }

        // 1. Lexical BM25 branch across the ENTIRE filtered corpus via FTS5.
        let mut lexical_scored: Vec<(RecordKey, f64)> = Vec::new();
        if let Some(ref fts_q) = fts_query {
            let snapshot = if corpus.is_some() && self.conn.is_autocommit() {
                Some(self.conn.unchecked_transaction()?)
            } else {
                None
            };
            let (fact_index, episode_index) = if let Some(scope) = corpus {
                self.prepare_scoped_fts(scope, layer)?;
                ("local_facts", "local_episodes")
            } else {
                ("facts_fts", "episodes_fts")
            };
            let fast_all_eligible = corpus.is_none()
                && historical == 0
                && !strict_valid_time
                && self.all_facts_currently_eligible(layer, corpus, ref_time);
            let fact_rows: Vec<(RecordKey, f64)> = if fast_all_eligible {
                // BM25 scores depend on the FTS corpus, not the joined metadata.
                // Avoid fetching wide fact rows for every match of common terms.
                // The prefix is usable only if *every* row passes the scope join.
                // A missing or out-of-scope row forces the complete filtered query
                // below, so a short prefix can never starve an eligible result.
                let mut ranked = self.conn.prepare_cached(
                    "WITH top AS MATERIALIZED (
                         SELECT rowid AS id, -bm25(facts_fts) AS score
                         FROM facts_fts WHERE facts_fts MATCH ?1
                         ORDER BY bm25(facts_fts), rowid LIMIT ?4
                     )
                     SELECT top.id, top.score, f.id IS NOT NULL FROM top
                     LEFT JOIN facts f ON f.id = top.id
                       AND (?2 IS NULL OR f.layer = ?2)
                       AND (?3 IS NULL OR f.corpus = ?3)
                     ORDER BY top.score DESC, top.id",
                )?;
                let mut rows = ranked.query(params![fts_q, layer, corpus, pool_limit])?;
                let mut prefix = Vec::new();
                let mut complete = true;
                while let Some(row) = rows.next()? {
                    if !row.get::<_, bool>(2)? {
                        complete = false;
                        break;
                    }
                    prefix.push((RecordKey::Fact(row.get(0)?), row.get::<_, f64>(1)?));
                }
                drop(rows);
                if complete {
                    prefix
                } else {
                    let mut fact_stmt = self.conn.prepare_cached(
                        "SELECT f.id, -bm25(facts_fts) AS bm25_score
                         FROM facts_fts
                         JOIN facts f ON f.id = facts_fts.rowid
                         WHERE facts_fts MATCH ?1
                           AND (?2 IS NULL OR f.layer = ?2)
                           AND (?3 IS NULL OR f.corpus = ?3)
                         ORDER BY bm25(facts_fts), f.id
                         LIMIT ?4",
                    )?;
                    fact_stmt
                        .query_map(params![fts_q, layer, corpus, pool_limit], |r| {
                            Ok((RecordKey::Fact(r.get(0)?), r.get::<_, f64>(1)?))
                        })?
                        .collect::<std::result::Result<Vec<_>, _>>()?
                }
            } else {
                let mut fact_stmt = self.conn.prepare_cached(&format!(
                    "SELECT f.id, -bm25({fact_index}) AS bm25_score
                     FROM {fact_index}
                     JOIN facts f ON f.id = {fact_index}.rowid
                     WHERE {fact_index} MATCH ?1
                       AND (?2 IS NULL OR f.layer = ?2)
                       AND (?3 IS NULL OR f.corpus = ?3)
                       AND ((?5 = 0 AND f.status = 'active') OR (?5 = 1 AND f.status IN ('active', 'superseded')))
                       AND f.valid_from <= ?4
                       AND (f.valid_until IS NULL OR f.valid_until > ?4)
                       AND (?6 = 0 OR f.valid_from != f.ingested_at)
                   AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=f.episode_id AND src.event_time > ?4)
                     ORDER BY bm25({fact_index}), f.id
                     LIMIT ?7",
                ))?;
                fact_stmt
                    .query_map(params![fts_q, layer, corpus, ref_time, historical, strict_flag, pool_limit], |r| {
                        Ok((RecordKey::Fact(r.get(0)?), r.get::<_, f64>(1)?))
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            };
            lexical_scored.extend(fact_rows);

            let ep_rows: Vec<(RecordKey, f64)> = if fast_all_eligible {
                let mut ep_stmt = self.conn.prepare_cached(concat!(
                    "SELECT e.id, -bm25(episodes_fts) AS bm25_score
                     FROM episodes_fts
                     JOIN episodes e ON e.id = episodes_fts.rowid
                     WHERE episodes_fts MATCH ?1
                       AND (?2 IS NULL OR e.layer = ?2)
                       AND (?3 IS NULL OR e.corpus = ?3)
                       AND (e.event_time IS NULL OR e.event_time <= ?4)",
                    episode_retrieval_filters!(),
                    "
                     ORDER BY bm25(episodes_fts), e.id
                     LIMIT ?5"
                ))?;
                ep_stmt
                    .query_map(params![fts_q, layer, corpus, ref_time, pool_limit], |r| {
                        Ok((RecordKey::Episode(r.get(0)?), r.get::<_, f64>(1)?))
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                let mut ep_stmt = self.conn.prepare_cached(&format!(concat!(
                    "SELECT e.id, -bm25({idx}) AS bm25_score
                     FROM {idx}
                     JOIN v06_parents e ON e.id = {idx}.rowid
                     WHERE {idx} MATCH ?1
                       AND (?2 IS NULL OR e.layer = ?2)
                       AND (?3 IS NULL OR e.corpus = ?3)
                       AND (?4 = 0 OR (e.event_time IS NOT NULL AND TRIM(e.event_time) != '' AND e.event_time <= ?5))
                       AND (e.event_time IS NULL OR e.event_time <= ?5)
                       AND NOT EXISTS(SELECT 1 FROM facts c WHERE c.episode_id=e.id
                           AND (c.valid_from > ?5 OR c.valid_until <= ?5 OR (?4=1 AND c.valid_from=c.ingested_at)))",
                    episode_retrieval_filters!(),
                    "
                     ORDER BY bm25({idx}), e.id
                     LIMIT ?6"
                ), idx = episode_index))?;
                ep_stmt
                    .query_map(params![fts_q, layer, corpus, strict_flag, ref_time, pool_limit], |r| {
                        Ok((RecordKey::Episode(r.get(0)?), r.get::<_, f64>(1)?))
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            };
            lexical_scored.extend(ep_rows);
            if let Some(tx) = snapshot {
                tx.commit()?;
            }
        }
        lexical_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        let mut lexical_ranks: HashMap<RecordKey, usize> = HashMap::new();
        for (idx, (key, _)) in lexical_scored.iter().enumerate() {
            lexical_ranks.entry(*key).or_insert(idx + 1);
        }

        // 2. Streaming O(K)-memory vector cosine scan (zero full-table BLOB collect, zero hard cosine cutoff).
        // Strictly isolated by verifiable `(model, dim)` space across DiskANN, RAM ANN, exact scan, and rescore.
        let mut top_heap: BinaryHeap<MinScored> = BinaryHeap::with_capacity(pool_cap + 1);
        let mut lexical_vec_scores: HashMap<RecordKey, f64> = HashMap::new();
        let mut vector_status = VectorSearchStatus::NotRequested;
        let mut resolved_vector_model: Option<String> = None;
        let mut resolved_vector_dim: Option<usize> = None;
        let mut fallback_reason: Option<String> = None;

        if let Some(qvec) = valid_qvec {
            resolved_vector_dim = Some(qvec.len());
            match self.resolve_query_vector_space(query_model, qvec.len())? {
                Err(reason) => {
                    vector_status = VectorSearchStatus::LexicalFallback;
                    fallback_reason = Some(reason);
                }
                Ok(active_model) => {
                    resolved_vector_model = Some(active_model.clone());
                    let dim = qvec.len() as i64;
                    let mut consider = |key: RecordKey, sim: f64| {
                        if lexical_ranks.contains_key(&key) {
                            lexical_vec_scores.insert(key, sim);
                        }
                        if sim > 0.0 {
                            let cand = MinScored { score: sim, key };
                            if top_heap.len() < pool_cap {
                                top_heap.push(cand);
                            } else if let Some(worst) = top_heap.peek()
                                && (cand.score.total_cmp(&worst.score).is_gt()
                                    || (cand.score.total_cmp(&worst.score).is_eq()
                                        && cand.key < worst.key))
                            {
                                top_heap.pop();
                                top_heap.push(cand);
                            }
                        }
                    };

                    const ANN_MIN_VECTORS: i64 = 512;
                    let fp = self
                        .vector_fingerprint_for_model(&active_model, dim)
                        .unwrap_or((0, 0, 0));
                    let has_filters = layer.is_some() || corpus.is_some() || as_of.is_some();
                    let mut used_ann = false;

                    // Prefer compiled disk-backed .tseg ANN segment + live delta overlay when present
                    // for the exact verified `(active_model, dim)` space.
                    if let Some((manifest, seg_path)) =
                        self.find_disk_ann_manifest_for_space(&active_model, qvec.len())
                        && let Ok(cached) = DiskAnnRegistry::get_or_open(
                            &self.db_path,
                            &manifest,
                            &seg_path,
                            DISK_ANN_CACHE_RAM_BYTES,
                        )
                        && self
                            .sync_disk_ann_delta(&cached, &active_model, manifest.dim)
                            .is_ok()
                    {
                        let disk_top_k = if has_filters {
                            (pool_cap * 4).clamp(256, 2048)
                        } else {
                            pool_cap.min(2048)
                        };
                        let search_outcome = {
                            let guard = cached
                                .read()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            let tel = guard.store.telemetry();
                            let total_indexed =
                                tel.total_vectors.saturating_add(tel.delta_vectors as u64);
                            guard
                                .store
                                .search_with_params_for_model(
                                    &active_model,
                                    qvec,
                                    disk_top_k,
                                    // Probe all coarse partitions on small compacted stores.
                                    // Exact rescoring remains capped. Delta inserts do not change the policy.
                                    crate::ann_disk::DiskSearchParams {
                                        nprobe: if tel.total_vectors <= 50_000 { usize::MAX } else { 0 },
                                        ..Default::default()
                                    },
                                )
                                .map(|hits| (total_indexed, hits))
                        };
                        if let Ok((total_indexed, disk_hits)) = search_outcome {
                            let mut fact_check = self.conn.prepare(
                                "SELECT 1
                                 FROM facts f
                                 JOIN memory_vectors mv
                                   ON mv.record_type = 'fact' AND mv.record_id = f.id
                                 WHERE f.id = ?1
                                   AND mv.model = ?2
                                   AND mv.dim = ?3
                                   AND (?4 IS NULL OR f.layer = ?4)
                                   AND (?5 IS NULL OR f.corpus = ?5)
                                   AND ((?7 = 0 AND f.status = 'active') OR (?7 = 1 AND f.status IN ('active', 'superseded')))
                                   AND f.valid_from <= ?6
                                   AND (f.valid_until IS NULL OR f.valid_until > ?6)
                                   AND (?8 = 0 OR f.valid_from != f.ingested_at)
                   AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=f.episode_id AND src.event_time > ?6)",
                            )?;
                            let mut ep_check = self.conn.prepare(concat!(
                                "SELECT 1
                                 FROM v06_parents e
                                 JOIN memory_vectors mv
                                   ON mv.record_type = 'episode' AND mv.record_id = e.id
                                 WHERE e.id = ?1
                                   AND mv.model = ?2
                                   AND mv.dim = ?3
                                   AND (?4 IS NULL OR e.layer = ?4)
                                   AND (?5 IS NULL OR e.corpus = ?5)
                                   AND (?6 = 0 OR (e.event_time IS NOT NULL AND TRIM(e.event_time) != '' AND e.event_time <= ?7))
                   AND (e.event_time IS NULL OR e.event_time <= ?7)
                   AND NOT EXISTS(SELECT 1 FROM facts c WHERE c.episode_id=e.id
                       AND (c.valid_from > ?7 OR c.valid_until <= ?7 OR (?6=1 AND c.valid_from=c.ingested_at)))",
                                episode_retrieval_filters!()
                            ))?;
                            let mut matched_filtered = 0usize;
                            let mut disk_scored_keys: HashSet<RecordKey> = HashSet::new();
                            for hit in disk_hits {
                                let Some(key) = unpack_disk_record_id(hit.record_id) else {
                                    continue;
                                };
                                let passes = match key {
                                    RecordKey::Fact(fid) => fact_check
                                        .query_row(
                                            params![fid, active_model, dim, layer, corpus, ref_time, historical, strict_flag],
                                            |_| Ok(()),
                                        )
                                        .optional()?
                                        .is_some(),
                                    RecordKey::Episode(eid) => ep_check
                                        .query_row(
                                            params![eid, active_model, dim, layer, corpus, strict_flag, ref_time],
                                            |_| Ok(()),
                                        )
                                        .optional()?
                                        .is_some(),
                                };
                                if passes {
                                    disk_scored_keys.insert(key);
                                    consider(key, f64::from(hit.score));
                                    matched_filtered += 1;
                                }
                            }

                            // Exact-rescore any lexical hits not already scored by disk ANN.
                            if !lexical_ranks.is_empty() {
                                let missing_lexical = lexical_ranks
                                    .keys()
                                    .copied()
                                    .filter(|k| !disk_scored_keys.contains(k));
                                self.rescore_record_keys_exact(
                                    missing_lexical,
                                    qvec,
                                    &active_model,
                                    dim,
                                    layer,
                                    corpus,
                                    ref_time,
                                    historical,
                                    strict_valid_time,
                                    &mut consider,
                                )?;
                            }

                            if total_indexed > 0
                                && (!has_filters || matched_filtered >= capped_limit)
                            {
                                used_ann = true;
                                vector_status = VectorSearchStatus::DiskAnn;
                            }
                        }
                    }

                    // Use in-RAM ANN whenever no disk segment is active and at least ANN_MIN_VECTORS exist
                    // for this `(active_model, dim)` space.
                    let likely_large = fp.0 >= ANN_MIN_VECTORS || fp.1 >= ANN_MIN_VECTORS;
                    if !used_ann
                        && likely_large
                        && let Ok(ann_arc) = crate::ann::AnnRegistry::get_or_load(
                            &self.db_path,
                            qvec.len(),
                            &active_model,
                            fp,
                            |ann| {
                                let cnt: i64 = self
                                    .conn
                                    .query_row(
                                        "SELECT COUNT(*) FROM memory_vectors WHERE model = ?1 AND dim = ?2",
                                        params![active_model, dim],
                                        |r| r.get(0),
                                    )
                                    .unwrap_or(0);
                                if cnt < 0 || cnt as usize > crate::ann::MAX_ANN_VECTORS {
                                    anyhow::bail!("memory_vectors count exceeds MAX_ANN_VECTORS");
                                }
                                ann.reserve(cnt as usize);
                                let mut load_stmt = self.conn.prepare(
                                    "SELECT record_type, record_id, vector
                                     FROM memory_vectors
                                     WHERE model = ?1 AND dim = ?2",
                                )?;
                                let mut rows = load_stmt.query(params![active_model, dim])?;
                                while let Some(row) = rows.next()? {
                                    let rtype: String = row.get(0)?;
                                    let rid: i64 = row.get(1)?;
                                    let blob = row.get_ref(2)?.as_blob()?;
                                    let ktype = if rtype == "episode" {
                                        crate::ann::RECORD_TYPE_EPISODE
                                    } else {
                                        crate::ann::RECORD_TYPE_FACT
                                    };
                                    if !ann.contains((ktype, rid))
                                        && ann.len() >= crate::ann::MAX_ANN_VECTORS
                                    {
                                        anyhow::bail!(
                                            "memory_vectors exceeded MAX_ANN_VECTORS during load"
                                        );
                                    }
                                    ann.upsert_le_bytes((ktype, rid), blob);
                                }
                                Ok(())
                            },
                        )
                    {
                        let oversample = if has_filters {
                            (pool_cap * 8).clamp(512, 2048)
                        } else {
                            (pool_cap * 2).clamp(256, 1024)
                        };
                        let ann_search = {
                            let guard = ann_arc
                                .read()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard
                                .search_candidates_for_space(&active_model, qvec, pool_cap, oversample)
                                .map(|cands| (guard.len(), cands))
                        };
                        if let Ok((ann_len, ann_cands)) = ann_search {
                            let ann_keys = ann_cands.into_iter().map(|((ktype, rid), _)| {
                                if ktype == crate::ann::RECORD_TYPE_FACT {
                                    RecordKey::Fact(rid)
                                } else {
                                    RecordKey::Episode(rid)
                                }
                            });
                            let mut ann_scored_keys: HashSet<RecordKey> = HashSet::new();
                            let matched_filtered = self.rescore_record_keys_exact(
                                ann_keys,
                                qvec,
                                &active_model,
                                dim,
                                layer,
                                corpus,
                                ref_time,
                                historical,
                                strict_valid_time,
                                &mut |k, sim| {
                                    ann_scored_keys.insert(k);
                                    consider(k, sim);
                                },
                            )?;
                            if !lexical_ranks.is_empty() {
                                let missing_lexical = lexical_ranks
                                    .keys()
                                    .copied()
                                    .filter(|k| !ann_scored_keys.contains(k));
                                self.rescore_record_keys_exact(
                                    missing_lexical,
                                    qvec,
                                    &active_model,
                                    dim,
                                    layer,
                                    corpus,
                                    ref_time,
                                    historical,
                                    strict_valid_time,
                                    &mut consider,
                                )?;
                            }
                            if ann_len > 0 && (!has_filters || matched_filtered >= capped_limit) {
                                used_ann = true;
                                vector_status = VectorSearchStatus::RamAnn;
                            }
                        }
                    }

                    if !used_ann {
                        vector_status = VectorSearchStatus::ExactScan;
                        {
                            let mut fvec_stmt = self.conn.prepare(
                                "SELECT mv.record_id, mv.vector
                                 FROM memory_vectors mv
                                 JOIN facts f ON f.id = mv.record_id
                                 WHERE mv.record_type = 'fact'
                                   AND mv.model = ?1
                                   AND mv.dim = ?2
                                   AND (?3 IS NULL OR f.layer = ?3)
                                   AND (?4 IS NULL OR f.corpus = ?4)
                                   AND ((?6 = 0 AND f.status = 'active') OR (?6 = 1 AND f.status IN ('active', 'superseded')))
                                   AND f.valid_from <= ?5
                                   AND (f.valid_until IS NULL OR f.valid_until > ?5)
                                   AND (?7 = 0 OR f.valid_from != f.ingested_at)
                   AND NOT EXISTS(SELECT 1 FROM episodes src WHERE src.id=f.episode_id AND src.event_time > ?5)",
                            )?;
                            let mut rows =
                                fvec_stmt.query(params![active_model, dim, layer, corpus, ref_time, historical, strict_flag])?;
                            while let Some(row) = rows.next()? {
                                let fid: i64 = row.get(0)?;
                                let blob = row.get_ref(1)?.as_blob()?;
                                if let Some(sim) = cosine_similarity_le_bytes(qvec, blob) {
                                    consider(RecordKey::Fact(fid), sim);
                                }
                            }
                        }

                        {
                            let mut evec_stmt = self.conn.prepare(
                                "SELECT mv.record_id, mv.vector
                                 FROM memory_vectors mv
                                 JOIN v06_parents e ON e.id = mv.record_id
                                 WHERE mv.record_type = 'episode'
                                   AND mv.model = ?1
                                   AND mv.dim = ?2
                                   AND (?3 IS NULL OR e.layer = ?3)
                                   AND (?4 IS NULL OR e.corpus = ?4)
                                   AND (?5 = 0 OR (e.event_time IS NOT NULL AND TRIM(e.event_time) != '' AND e.event_time <= ?6))
                   AND (e.event_time IS NULL OR e.event_time <= ?6)
                   AND NOT EXISTS(SELECT 1 FROM facts c WHERE c.episode_id=e.id
                       AND (c.valid_from > ?6 OR c.valid_until <= ?6 OR (?5=1 AND c.valid_from=c.ingested_at)))",
                            )?;
                            let mut rows = evec_stmt.query(params![active_model, dim, layer, corpus, strict_flag, ref_time])?;
                            while let Some(row) = rows.next()? {
                                let eid: i64 = row.get(0)?;
                                let blob = row.get_ref(1)?.as_blob()?;
                                if let Some(sim) = cosine_similarity_le_bytes(qvec, blob) {
                                    consider(RecordKey::Episode(eid), sim);
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut merged_vec: HashMap<RecordKey, f64> = lexical_vec_scores;
        for item in top_heap {
            merged_vec.entry(item.key).or_insert(item.score);
        }
        let mut vector_scored: Vec<(RecordKey, f64)> = merged_vec.into_iter().collect();
        vector_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        let has_vector_hits = !vector_scored.is_empty();
        let retrieval_mode = if valid_qvec.is_some() && has_vector_hits {
            "hybrid"
        } else {
            "lexical"
        };

        let mut vector_ranks: HashMap<RecordKey, usize> = HashMap::new();
        for (idx, (key, _)) in vector_scored.iter().take(pool_cap).enumerate() {
            vector_ranks.entry(*key).or_insert(idx + 1);
        }

        // 3. Reciprocal Rank Fusion (k=60) + bi-temporal/retention modulation.
        // Pre-rank candidate keys before SQLite row hydration so we only fetch
        // the top slice instead of hydrating 250-500 rows per query.
        let mut candidate_keys: HashSet<RecordKey> = HashSet::new();
        candidate_keys.extend(lexical_ranks.keys().copied());
        candidate_keys.extend(vector_ranks.keys().copied());

        let mut pre_scored: Vec<(RecordKey, f64)> = Vec::with_capacity(candidate_keys.len());
        for key in candidate_keys {
            let mut rrf = 0.0_f64;
            if let Some(&rank) = lexical_ranks.get(&key) {
                rrf += 1.0 / (RRF_K + rank as f64);
            }
            if let Some(&rank) = vector_ranks.get(&key) {
                rrf += 1.0 / (RRF_K + rank as f64);
            }
            if rrf > 0.0 {
                pre_scored.push((key, rrf));
            }
        }
        pre_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let hydrate_cap = (capped_limit.saturating_mul(3)).clamp(40, 120);

        let mut stage1_hits: Vec<(RecordKey, f64, Value)> =
            Vec::with_capacity(hydrate_cap.min(pre_scored.len()));
        let mut stage1_fact_ids: HashSet<i64> = HashSet::new();
        let mut episode_temporal_cache: std::collections::HashMap<i64, (Option<String>, Option<String>)> =
            std::collections::HashMap::new();

        let hyd_fast_all_eligible = historical == 0
            && !strict_valid_time
            && self.all_facts_currently_eligible(layer, corpus, ref_time);
        for (key, rrf) in pre_scored.into_iter().take(hydrate_cap) {
            match key {
                RecordKey::Fact(fid) => {
                    let fact_opt = if hyd_fast_all_eligible {
                        self.get_fact_filtered_fast(fid, layer, corpus)?
                    } else {
                        self.get_fact_filtered_at(fid, layer, corpus, ref_time, historical, strict_valid_time)?
                    };
                    if let Some(f) = fact_opt {
                        let status_mult = if f.status == "superseded" && as_of.is_none() {
                            0.25
                        } else {
                            1.0
                        };
                        let score = rrf * f.confidence * f.retention * status_mult;
                        stage1_fact_ids.insert(f.id);
                        let (ep_event_time, ep_time_basis) = self
                            .episode_temporal_fields(f.episode_id, &mut episode_temporal_cache)?;
                        let resolved_dates = crate::cognitive::resolve_relative_dates_for_fact(
                            &f.statement,
                            &f.valid_from,
                            &f.ingested_at,
                            ep_event_time.as_deref(),
                            ep_time_basis.as_deref(),
                        );
                        let resolved_note = crate::cognitive::format_resolved_dates(&resolved_dates);
                        let mut hit = json!({
                            "record_type": "fact",
                            "id": f.id,
                            "episode_id": f.episode_id,
                            "layer": f.layer,
                            "corpus": f.corpus,
                            "citation": f.citation,
                            "excerpt": f.statement,
                            "score": score,
                            "status": f.status,
                            "valid_from": f.valid_from,
                            "valid_until": f.valid_until,
                            "supersedes_fact_id": f.supersedes_fact_id,
                            "retention": f.retention,
                            "access_count": if touch_on_search { f.access_count + 1 } else { f.access_count },
                            "retrieval_mode": retrieval_mode,
                            "graph_expanded": false
                        });
                        if let Some(note) = resolved_note
                            && let Some(obj) = hit.as_object_mut()
                        {
                            obj.insert("resolved_dates".into(), json!(resolved_dates));
                            obj.insert("resolved_date_note".into(), json!(note));
                        }
                        stage1_hits.push((key, score, hit));
                    }
                }
                RecordKey::Episode(eid) => {
                    if let Some(ep) = self.get_episode_filtered(eid, layer, corpus, ref_time, strict_valid_time)? {
                        let score = rrf * 0.85;
                        stage1_hits.push((
                            key,
                            score,
                            json!({
                                "record_type": "episode",
                                "id": ep.id,
                                "layer": ep.layer,
                                "corpus": ep.corpus,
                                "citation": format!("episode:{}", ep.id),
                                "title": ep.title,
                                "excerpt": ep.content,
                                "score": score,
                                "retrieval_mode": retrieval_mode,
                                "graph_expanded": false
                            }),
                        ));
                    }
                }
            }
        }

        stage1_hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        // 4. Multi-hop Memory Graph PPR seeded by Stage-1 hybrid memory hits.
        let top_stage1_score = stage1_hits
            .first()
            .map(|(_, s, _)| *s)
            .unwrap_or(1.0 / (RRF_K + 1.0));
        let ppr_seeds: Vec<(RecordKey, f64)> = stage1_hits
            .iter()
            .take(15)
            .map(|(k, s, _)| (*k, *s))
            .collect();
        let expanded_facts = self.expand_memory_graph_ppr(
            &ppr_seeds,
            &stage1_fact_ids,
            layer,
            corpus,
            ref_time,
            historical,
            strict_valid_time,
            capped_limit,
        )?;

        let mut all_hits: Vec<(RecordKey, f64, Value)> = stage1_hits;
        for (f, ppr_score, hop_distance) in expanded_facts {
            let status_mult = if f.status == "superseded" && as_of.is_none() {
                0.25
            } else {
                1.0
            };
            let score = (ppr_score * 0.02 * f.confidence * f.retention * status_mult)
                .min(top_stage1_score * 0.85);
            let (ep_event_time, ep_time_basis) = self
                .episode_temporal_fields(f.episode_id, &mut episode_temporal_cache)?;
            let resolved_dates = crate::cognitive::resolve_relative_dates_for_fact(
                &f.statement,
                &f.valid_from,
                &f.ingested_at,
                ep_event_time.as_deref(),
                ep_time_basis.as_deref(),
            );
            let resolved_note = crate::cognitive::format_resolved_dates(&resolved_dates);
            let mut hit = json!({
                "record_type": "fact",
                "id": f.id,
                "episode_id": f.episode_id,
                "layer": f.layer,
                "corpus": f.corpus,
                "citation": f.citation,
                "excerpt": f.statement,
                "score": score,
                "status": f.status,
                "valid_from": f.valid_from,
                "valid_until": f.valid_until,
                "supersedes_fact_id": f.supersedes_fact_id,
                "retention": f.retention,
                "access_count": if touch_on_search { f.access_count + 1 } else { f.access_count },
                "retrieval_mode": retrieval_mode,
                "graph_expanded": true,
                "hop_distance": hop_distance
            });
            if let Some(note) = resolved_note
                && let Some(obj) = hit.as_object_mut()
            {
                obj.insert("resolved_dates".into(), json!(resolved_dates));
                obj.insert("resolved_date_note".into(), json!(note));
            }
            all_hits.push((RecordKey::Fact(f.id), score, hit));
        }

        all_hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let truncated_by_limit_count = all_hits.len().saturating_sub(capped_limit);
        let final_hits: Vec<(RecordKey, Value)> = all_hits
            .into_iter()
            .take(capped_limit)
            .map(|(k, _, v)| (k, v))
            .collect();

        if touch_on_search {
            let touched_ids: Vec<i64> = final_hits
                .iter()
                .filter_map(|(k, _)| match k {
                    RecordKey::Fact(id) => Some(*id),
                    RecordKey::Episode(_) => None,
                })
                .collect();
            if !touched_ids.is_empty() {
                let _ = self.touch_facts(&touched_ids);
            }
        }

        Ok(HybridSearchOutput {
            hits: final_hits.into_iter().map(|(_, v)| v).collect(),
            vector_status,
            vector_model: resolved_vector_model,
            vector_dim: resolved_vector_dim,
            fallback_reason,
            truncated_by_limit_count,
        })
    }

    /// Diagnose matching evidence in SQLite excluded by scope (`layer`/`corpus`), temporal
    /// window (`as_of` / `strict_valid_time`), durable source withdrawal (`v06_sources` /
    /// `retracted`), or non-withdrawn `superseded` status.
    ///
    /// Strictly read-only, bounded (`<= 256` rows), zero external egress, and returns counts
    /// only `(scope_excluded, temporal_excluded, withdrawn_excluded, superseded_in_store)`
    /// so zero withdrawn or cross-scope text, titles, or identifiers are ever leaked.
    pub(crate) fn diagnose_query_exclusions(
        &self,
        query: &str,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        strict_valid_time: bool,
        check_cross_scope: bool,
    ) -> Result<(usize, usize, usize, usize)> {
        let now_str = canonical_utc_rfc3339(Utc::now());
        let as_of_canon = as_of
            .filter(|s| !s.is_empty())
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let ref_time = as_of_canon.as_deref().unwrap_or(now_str.as_str());
        let historical = as_of_canon.is_some();

        let mut scope_excluded = 0usize;
        let mut temporal_excluded = 0usize;
        let mut withdrawn_excluded = 0usize;
        let mut superseded_in_store = 0usize;

        if let Some(fts_q) = sanitize_fts5_query(query) {
            // 1. Probe matching facts in facts_fts (bounded to 64 hits).
            let mut fstmt = self.conn.prepare(
                "SELECT f.layer, f.corpus, f.status, f.valid_from, f.valid_until, f.ingested_at,
                        COALESCE(s.withdrawn, 0), e.event_time
                 FROM facts_fts
                 JOIN facts f ON f.id = facts_fts.rowid
                 LEFT JOIN episodes e ON e.id = f.episode_id
                 LEFT JOIN v06_sources s ON s.episode_id = f.episode_id
                 WHERE facts_fts MATCH ?1
                 ORDER BY bm25(facts_fts), f.id
                 LIMIT 64",
            )?;
            let frows = fstmt.query_map(params![fts_q], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, Option<String>>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, i64>(6)?,
                    r.get::<_, Option<String>>(7)?,
                ))
            })?;
            for row in frows {
                let (flayer, fcorpus, fstatus, vfrom, vuntil, ingested, wd_flag, ep_etime) = row?;
                let in_scope = layer.is_none_or(|l| l == flayer)
                    && corpus.is_none_or(|c| c == fcorpus);
                let is_withdrawn = wd_flag != 0 || fstatus == "retracted";
                if is_withdrawn {
                    if in_scope || check_cross_scope {
                        withdrawn_excluded += 1;
                    }
                    continue;
                }
                if !in_scope {
                    if check_cross_scope {
                        scope_excluded += 1;
                    }
                    continue;
                }
                // In-scope and non-withdrawn: check temporal and lifecycle eligibility.
                if !historical && fstatus == "superseded" {
                    superseded_in_store += 1;
                    continue;
                }
                let status_ok = if historical {
                    fstatus == "active" || fstatus == "superseded"
                } else {
                    fstatus == "active"
                };
                let vf_ok = vfrom.as_str() <= ref_time;
                let vu_ok = vuntil.as_deref().is_none_or(|vu| vu > ref_time);
                let strict_ok = !strict_valid_time || vfrom != ingested;
                let ep_time_ok = ep_etime.as_deref().is_none_or(|et| et <= ref_time);
                if !(status_ok && vf_ok && vu_ok && strict_ok && ep_time_ok) {
                    temporal_excluded += 1;
                }
            }

            // 2. Probe matching non-withdrawn episodes in episodes_fts (bounded to 64 hits).
            let mut estmt = self.conn.prepare(concat!(
                "SELECT e.layer, e.corpus, e.event_time, COALESCE(s.withdrawn, 0)
                 FROM episodes_fts
                 JOIN episodes e ON e.id = episodes_fts.rowid
                 LEFT JOIN v06_sources s ON s.episode_id = e.id
                 WHERE episodes_fts MATCH ?1",
                episode_retrieval_filters!(),
                "
                 ORDER BY bm25(episodes_fts), e.id
                 LIMIT 64"
            ))?;
            let erows = estmt.query_map(params![fts_q], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })?;
            for row in erows {
                let (elayer, ecorpus, eetime, wd_flag) = row?;
                let in_scope = layer.is_none_or(|l| l == elayer)
                    && corpus.is_none_or(|c| c == ecorpus);
                if wd_flag != 0 {
                    if in_scope || check_cross_scope {
                        withdrawn_excluded += 1;
                    }
                    continue;
                }
                if !in_scope {
                    if check_cross_scope {
                        scope_excluded += 1;
                    }
                    continue;
                }
                let et_ok = eetime.as_deref().is_none_or(|et| et <= ref_time);
                let strict_et_ok = !strict_valid_time
                    || eetime.as_deref().is_some_and(|et| !et.trim().is_empty() && et <= ref_time);
                if !(et_ok && strict_et_ok) {
                    temporal_excluded += 1;
                }
            }
        }

        // 3. Episode-only withdrawals remove their episodes_fts row on withdraw_source_scoped.
        // Scan up to 256 withdrawn episodes in scope (or globally when check_cross_scope) using
        // tokenized non-stopword query terms so withdrawn episode-only sources are distinguished
        // from missing records without emitting any withdrawn text or IDs.
        let mut q_terms: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
            .filter(|t| t.len() >= 2)
            .map(|t| t.to_ascii_lowercase())
            .filter(|t| !is_fts5_stop_word(t))
            .collect();
        if q_terms.is_empty() {
            q_terms = query
                .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                .filter(|t| t.len() >= 2)
                .map(|t| t.to_ascii_lowercase())
                .collect();
        }
        if !q_terms.is_empty() {
            let mut wstmt = self.conn.prepare(
                "SELECT e.layer, e.corpus, e.title, e.content
                 FROM episodes e
                 JOIN v06_sources s ON s.episode_id = e.id
                 WHERE s.withdrawn = 1
                   AND (?1 = 1 OR ((?2 IS NULL OR e.layer = ?2) AND (?3 IS NULL OR e.corpus = ?3)))
                 ORDER BY e.id DESC
                 LIMIT 256",
            )?;
            let cross_flag: i64 = if check_cross_scope { 1 } else { 0 };
            let wrows = wstmt.query_map(params![cross_flag, layer, corpus], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })?;
            for row in wrows {
                let (elayer, ecorpus, etitle, econtent) = row?;
                let in_scope = layer.is_none_or(|l| l == elayer)
                    && corpus.is_none_or(|c| c == ecorpus);
                if !in_scope && !check_cross_scope {
                    continue;
                }
                let hay_tokens: HashSet<String> = etitle
                    .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                    .chain(econtent.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-'))
                    .filter(|t| t.len() >= 2)
                    .map(|t| t.to_ascii_lowercase())
                    .collect();
                if q_terms.iter().any(|qt| hay_tokens.contains(qt)) {
                    withdrawn_excluded += 1;
                }
            }
        }

        Ok((
            scope_excluded,
            temporal_excluded,
            withdrawn_excluded,
            superseded_in_store,
        ))
    }

    /// Read-only FTS probe for active, non-withdrawn matches outside an explicit `(layer, corpus)`
    /// filter. Returns scope buckets with counts only (no text, titles, or record IDs).
    pub(crate) fn diagnose_other_matching_scopes(
        &self,
        input: CrossScopeProbeInput<'_>,
    ) -> Result<(Vec<crate::completeness::MatchingScope>, usize)> {
        let CrossScopeProbeInput {
            query,
            layer,
            corpus,
            as_of,
            strict_valid_time,
            selected_texts,
            selected_empty,
        } = input;
        if layer.is_none() && corpus.is_none() {
            return Ok((Vec::new(), 0));
        }
        let Some(fts_q) = sanitize_fts5_query(query) else {
            return Ok((Vec::new(), 0));
        };
        let q_terms = crate::completeness::distinctive_query_terms(query);
        let best_in_scope = if q_terms.is_empty() || selected_empty {
            0
        } else {
            crate::completeness::best_distinctive_overlap(&q_terms, selected_texts.iter().copied())
        };
        let now_str = canonical_utc_rfc3339(Utc::now());
        let as_of_canon = as_of
            .filter(|s| !s.is_empty())
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let ref_time = as_of_canon.as_deref().unwrap_or(now_str.as_str());
        let historical = as_of_canon.is_some();

        let mut counts: BTreeMap<(String, String), usize> = BTreeMap::new();
        let mut best_other_overlap: BTreeMap<(String, String), usize> = BTreeMap::new();
        let mut total = 0usize;

        let mut fstmt = self.conn.prepare(
            "SELECT f.layer, f.corpus, f.status, f.valid_from, f.valid_until, f.ingested_at,
                    COALESCE(s.withdrawn, 0), e.event_time, f.statement
             FROM facts_fts
             JOIN facts f ON f.id = facts_fts.rowid
             LEFT JOIN episodes e ON e.id = f.episode_id
             LEFT JOIN v06_sources s ON s.episode_id = f.episode_id
             WHERE facts_fts MATCH ?1
             ORDER BY bm25(facts_fts), f.id
             LIMIT 128",
        )?;
        let frows = fstmt.query_map(params![fts_q], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, Option<String>>(7)?,
                r.get::<_, String>(8)?,
            ))
        })?;
        for row in frows {
            let (flayer, fcorpus, fstatus, vfrom, vuntil, ingested, wd_flag, ep_etime, fact_text) =
                row?;
            let in_scope = layer.is_none_or(|l| l == flayer)
                && corpus.is_none_or(|c| c == fcorpus);
            if in_scope {
                continue;
            }
            if wd_flag != 0 || fstatus == "retracted" {
                continue;
            }
            if !historical && fstatus == "superseded" {
                continue;
            }
            let status_ok = if historical {
                fstatus == "active" || fstatus == "superseded"
            } else {
                fstatus == "active"
            };
            let vf_ok = vfrom.as_str() <= ref_time;
            let vu_ok = vuntil.as_deref().is_none_or(|vu| vu > ref_time);
            let strict_ok = !strict_valid_time || vfrom != ingested;
            let ep_time_ok = ep_etime.as_deref().is_none_or(|et| et <= ref_time);
            if !(status_ok && vf_ok && vu_ok && strict_ok && ep_time_ok) {
                continue;
            }
            let ov = if q_terms.is_empty() {
                1usize
            } else {
                crate::completeness::count_distinctive_term_overlap(&q_terms, &fact_text)
            };
            let key = (fcorpus, flayer);
            *counts.entry(key.clone()).or_insert(0) += 1;
            let slot = best_other_overlap.entry(key).or_insert(0);
            *slot = (*slot).max(ov);
        }

        let mut estmt = self.conn.prepare(
            "SELECT e.layer, e.corpus, e.event_time, COALESCE(s.withdrawn, 0), e.title, e.content
             FROM episodes_fts
             JOIN episodes e ON e.id = episodes_fts.rowid
             LEFT JOIN v06_sources s ON s.episode_id = e.id
             WHERE episodes_fts MATCH ?1
             ORDER BY bm25(episodes_fts), e.id
             LIMIT 128",
        )?;
        let erows = estmt.query_map(params![fts_q], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
            ))
        })?;
        for row in erows {
            let (elayer, ecorpus, eetime, wd_flag, etitle, econtent) = row?;
            let in_scope = layer.is_none_or(|l| l == elayer)
                && corpus.is_none_or(|c| c == ecorpus);
            if in_scope || wd_flag != 0 {
                continue;
            }
            let et_ok = eetime.as_deref().is_none_or(|et| et <= ref_time);
            let strict_et_ok = !strict_valid_time
                || eetime.as_deref().is_some_and(|et| !et.trim().is_empty() && et <= ref_time);
            if !(et_ok && strict_et_ok) {
                continue;
            }
            let body = format!("{etitle}\n{econtent}");
            let ov = if q_terms.is_empty() {
                1usize
            } else {
                crate::completeness::count_distinctive_term_overlap(&q_terms, &body)
            };
            let key = (ecorpus, elayer);
            *counts.entry(key.clone()).or_insert(0) += 1;
            let slot = best_other_overlap.entry(key).or_insert(0);
            *slot = (*slot).max(ov);
        }

        let mut scopes: Vec<crate::completeness::MatchingScope> = counts
            .into_iter()
            .filter_map(|((corpus, layer), match_count)| {
                let other_best = *best_other_overlap.get(&(corpus.clone(), layer.clone())).unwrap_or(&0);
                if !crate::completeness::other_scope_beats_in_scope(
                    best_in_scope,
                    other_best,
                    selected_empty,
                ) {
                    return None;
                }
                total += match_count;
                Some(crate::completeness::MatchingScope {
                    corpus,
                    layer,
                    match_count,
                })
            })
            .collect();
        scopes.sort_by(|a, b| {
            b.match_count
                .cmp(&a.match_count)
                .then_with(|| a.corpus.cmp(&b.corpus))
                .then_with(|| a.layer.cmp(&b.layer))
        });
        scopes.truncate(5);
        Ok((scopes, total))
    }

    /// Detect partially retrieved multi-fact episodes and multi-episode chunked `source_ref`
    /// groups in authorized scope.
    pub(crate) fn diagnose_partial_containers(
        &self,
        covered_fact_ids_by_ep: &BTreeMap<i64, std::collections::BTreeSet<i64>>,
        whole_episodes_selected: &HashSet<i64>,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        strict_valid_time: bool,
    ) -> Result<crate::completeness::PartialDiagnostics> {
        let now_str = canonical_utc_rfc3339(Utc::now());
        let as_of_canon = as_of
            .filter(|s| !s.is_empty())
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let ref_time = as_of_canon.as_deref().unwrap_or(now_str.as_str());
        let historical: i64 = if as_of_canon.is_some() { 1 } else { 0 };
        let strict_flag: i64 = if strict_valid_time { 1 } else { 0 };

        let mut partials = crate::completeness::PartialDiagnostics::default();
        let mut all_ep_ids: std::collections::BTreeSet<i64> =
            covered_fact_ids_by_ep.keys().copied().collect();
        for &eid in whole_episodes_selected {
            all_ep_ids.insert(eid);
        }

        let mut checked_source_groups: HashSet<(String, String, String)> = HashSet::new();
        let mut checked_cold_payloads: HashSet<(String, String, String)> = HashSet::new();

        for &ep_id in &all_ep_ids {
            if !whole_episodes_selected.contains(&ep_id)
                && let Some(covered_set) = covered_fact_ids_by_ep.get(&ep_id)
            {
                let total_active: i64 = self.conn.query_row(
                    "SELECT COUNT(*)
                     FROM facts f
                     WHERE f.episode_id = ?1
                       AND (?2 IS NULL OR f.layer = ?2)
                       AND (?3 IS NULL OR f.corpus = ?3)
                       AND ((?5 = 0 AND f.status = 'active') OR (?5 = 1 AND f.status IN ('active', 'superseded')))
                       AND f.valid_from <= ?4
                       AND (f.valid_until IS NULL OR f.valid_until > ?4)
                       AND (?6 = 0 OR f.valid_from != f.ingested_at)
                       AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = f.episode_id AND s.withdrawn = 1)",
                    params![ep_id, layer, corpus, ref_time, historical, strict_flag],
                    |r| r.get(0),
                )?;
                let total = total_active.max(0) as usize;
                let covered = covered_set.len();
                if total > 1 && covered < total {
                    partials.spans.push(crate::completeness::PartialSourceSpan {
                        container_id: format!("episode:{ep_id}"),
                        container_kind: "episode".to_string(),
                        retrieved_spans: covered.max(1),
                        total_spans: total,
                        layer: None,
                        corpus: None,
                    });
                }
            }

            // Check multi-episode chunked source_ref groups (when chunk_pos is populated).
            let ep_meta: Option<(String, String, Option<String>, Option<i64>)> = self
                .conn
                .query_row(
                    "SELECT e.layer, e.corpus, e.source_ref, e.chunk_pos
                     FROM episodes e
                     WHERE e.id = ?1
                       AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = e.id AND s.withdrawn = 1)",
                    params![ep_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                )
                .optional()?;
            if let Some((elayer, ecorpus, Some(sref), Some(_cpos))) = ep_meta {
                let sref_trimmed = sref.trim();
                if !sref_trimmed.is_empty()
                    && checked_source_groups.insert((
                        elayer.clone(),
                        ecorpus.clone(),
                        sref_trimmed.to_string(),
                    ))
                {
                    let mut sib_stmt = self.conn.prepare(
                        "SELECT e.id, e.chunk_pos
                         FROM episodes e
                         WHERE e.layer = ?1
                           AND e.corpus = ?2
                           AND e.source_ref = ?3
                           AND e.chunk_pos IS NOT NULL
                           AND (e.event_time IS NULL OR e.event_time <= ?4)
                           AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = e.id AND s.withdrawn = 1)
                         ORDER BY e.chunk_pos ASC, e.id ASC
                         LIMIT 512",
                    )?;
                    let siblings: Vec<(i64, i64)> = sib_stmt
                        .query_map(params![elayer, ecorpus, sref_trimmed, ref_time], |r| Ok((r.get(0)?, r.get(1)?)))?
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    if siblings.len() > 1
                        && let Some(&(_, start)) = siblings.iter().find(|(id, _)| !all_ep_ids.contains(id))
                    {
                        let container_id = format!("source_episode_group:{}", siblings[0].0);
                        let last = siblings[siblings.len() - 1].1;
                        if let Some(call) = crate::completeness::span_call(
                            sref_trimmed, start, last, Some((&elayer, &ecorpus)),
                        ) {
                            partials.source_calls.insert(container_id.clone(), call);
                        }
                        let covered = siblings.iter().filter(|(id, _)| all_ep_ids.contains(id)).count();
                        partials.spans.push(crate::completeness::PartialSourceSpan {
                            container_id,
                            container_kind: "source_ref".to_string(),
                            retrieved_spans: covered.max(1),
                            total_spans: siblings.len(),
                            layer: None,
                            corpus: None,
                        });
                    }
                }
            }

            let cold_blob: Option<(String, String, String, i64, String)> = self
                .conn
                .query_row(
                    "SELECT pb.source_ref, pb.layer, pb.corpus, pb.chunk_count, pb.chunk_index_json
                     FROM payload_blobs pb
                     WHERE pb.pointer_episode_id = ?1
                       AND pb.withdrawn = 0
                       AND (?2 IS NULL OR pb.layer = ?2)
                       AND (?3 IS NULL OR pb.corpus = ?3)
                       AND NOT EXISTS(
                           SELECT 1 FROM v06_sources s
                           WHERE s.episode_id = pb.pointer_episode_id AND s.withdrawn = 1)",
                    params![ep_id, layer, corpus],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                )
                .optional()?;
            if let Some((sref, elayer, ecorpus, chunk_count, chunk_index_json)) = cold_blob {
                let mut total = usize::try_from(chunk_count.max(0))
                    .unwrap_or(usize::MAX)
                    .min(payload_store::max_payload_chunks(self.max_payload_bytes));
                if let Ok(index) =
                    serde_json::from_str::<Vec<payload_store::Offset>>(&chunk_index_json)
                {
                    total = total.min(index.len());
                }
                if total > 0
                    && !Self::source_withdrawn(&self.conn, &sref, &elayer, &ecorpus)?
                    && checked_cold_payloads.insert((elayer.clone(), ecorpus.clone(), sref.clone()))
                {
                    let call_key = crate::completeness::partial_source_call_key(
                        Some(elayer.as_str()),
                        Some(ecorpus.as_str()),
                        &sref,
                    );
                    if let Some(call) = crate::completeness::span_call(
                        &sref,
                        0,
                        0,
                        Some((&elayer, &ecorpus)),
                    ) {
                        partials.source_calls.insert(call_key, call);
                    }
                    partials.spans.push(crate::completeness::PartialSourceSpan {
                        container_id: sref,
                        container_kind: "source_ref".to_string(),
                        retrieved_spans: 0,
                        total_spans: total,
                        layer: Some(elayer),
                        corpus: Some(ecorpus),
                    });
                }
            }
        }

        Ok(partials)
    }

    /// Count distinct `(subject, predicate)` groups among `fact_ids` that carry two or more
    /// conflicting active object values in `fact_triples`.
    pub(crate) fn count_conflicting_candidate_triples(&self, fact_ids: &[i64]) -> Result<usize> {
        if fact_ids.len() < 2 {
            return Ok(0);
        }
        let mut groups: BTreeMap<(String, String), HashSet<String>> = BTreeMap::new();
        let mut stmt = self.conn.prepare(
            "SELECT e.canonical_name, t.predicate, t.object_value, f.statement
             FROM fact_triples t
             JOIN facts f ON f.id = t.fact_id
             JOIN entities e ON e.id = t.subject_entity_id
             WHERE f.id = ?1
               AND f.status = 'active'
               AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = f.episode_id AND s.withdrawn = 1)",
        )?;
        for &fid in fact_ids.iter().take(256) {
            let rows = stmt.query_map(params![fid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })?;
            for row in rows {
                let (subj, pred, obj, statement) = row?;
                if !is_conflict_diagnostic_predicate(&pred)
                    || is_passive_event_statement(&statement)
                {
                    continue;
                }
                let cmp = normalize_object_compare(&obj);
                if !cmp.is_empty() {
                    groups.entry((subj, pred)).or_default().insert(cmp);
                }
            }
        }
        Ok(groups.values().filter(|objs| objs.len() >= 2).count())
    }

    /// List clean explicit supersession links for facts present in a compile/search pack.
    pub(crate) fn list_resolved_supersessions_for_pack(
        &self,
        pack_fact_ids: &[i64],
    ) -> Result<Vec<crate::completeness::ResolvedSupersession>> {
        if pack_fact_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let mut stmt = self.conn.prepare(
            "SELECT cur.id, old.id,
                    printf('episode:%d#fact:%d', cur.episode_id, cur.id),
                    printf('episode:%d#fact:%d', old.episode_id, old.id)
             FROM facts cur
             JOIN facts old ON old.id = cur.supersedes_fact_id
             WHERE cur.id = ?1
               AND cur.status = 'active'
               AND old.status = 'superseded'
               AND cur.layer = old.layer
               AND cur.corpus = old.corpus
               AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = old.episode_id AND s.withdrawn = 1)",
        )?;
        let mut seen: HashSet<(i64, i64)> = HashSet::new();
        for &fid in pack_fact_ids.iter().take(256) {
            let row = stmt.query_row(params![fid], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                ))
            });
            if let Ok((active_id, pred_id, active_cite, pred_cite)) = row
                && seen.insert((active_id, pred_id))
            {
                out.push(crate::completeness::ResolvedSupersession {
                    active_fact_id: active_id,
                    superseded_fact_id: pred_id,
                    active_citation: active_cite,
                    superseded_citation: pred_cite,
                });
            }
        }
        out.sort_by(|a, b| {
            a.active_fact_id
                .cmp(&b.active_fact_id)
                .then(a.superseded_fact_id.cmp(&b.superseded_fact_id))
        });
        Ok(out)
    }

    /// Fetch a non-withdrawn superseded predecessor for history surfacing.
    pub(crate) fn get_history_superseded_predecessor(
        &self,
        pred_id: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<Option<Fact>> {
        let mut stmt = self.conn.prepare(
            "SELECT f.id, f.episode_id, f.layer, f.corpus, f.statement, f.confidence, f.status,
                    f.valid_from, f.valid_until, f.ingested_at, f.supersedes_fact_id,
                    f.access_count, f.last_accessed_at
             FROM facts f
             WHERE f.id = ?1
               AND f.status = 'superseded'
               AND (?2 IS NULL OR f.layer = ?2)
               AND (?3 IS NULL OR f.corpus = ?3)
               AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = f.episode_id AND s.withdrawn = 1)",
        )?;
        stmt.query_row(params![pred_id, layer, corpus], Self::row_to_fact)
            .optional()
            .map_err(Into::into)
    }

    /// Count active facts in `fact_ids` that supersede a non-withdrawn predecessor in SQLite.
    #[allow(dead_code)]
    pub(crate) fn count_non_withdrawn_superseding_facts(&self, fact_ids: &[i64]) -> Result<usize> {
        if fact_ids.is_empty() {
            return Ok(0);
        }
        let mut count = 0usize;
        let mut stmt = self.conn.prepare(
            "SELECT EXISTS(
                 SELECT 1
                 FROM facts cur
                 JOIN facts old ON old.id = cur.supersedes_fact_id
                 WHERE cur.id = ?1
                   AND old.status = 'superseded'
                   AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = old.episode_id AND s.withdrawn = 1)
             )",
        )?;
        for &fid in fact_ids.iter().take(256) {
            let has: bool = stmt.query_row(params![fid], |r| r.get(0))?;
            if has {
                count += 1;
            }
        }
        Ok(count)
    }

    pub fn graph_snapshot(&self, layer: Option<&str>, corpus: Option<&str>) -> Result<Value> {
        let layers = self.list_layers()?;
        let episodes = self.list_episodes(layer, corpus, 100)?;
        let facts = self.list_facts(layer, corpus, None, None, 200)?;
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        for l in &layers {
            if layer.is_some_and(|lf| lf != l.name) {
                continue;
            }
            nodes.push(json!({"id": format!("layer:{}", l.name), "kind": "layer", "label": l.name, "episodes": l.episodes, "facts": l.facts}));
        }
        for e in &episodes {
            let eid = format!("episode:{}", e.id);
            nodes.push(json!({"id": eid, "kind": "episode", "label": e.title, "layer": e.layer, "corpus": e.corpus, "created_at": e.created_at}));
            edges.push(json!({"source": format!("layer:{}", e.layer), "target": format!("episode:{}", e.id), "kind": "contains"}));
        }

        let mut seen_entities: HashSet<i64> = HashSet::new();
        let mut entity_edge_count = 0usize;
        const MAX_ENTITY_NODES: usize = 200;
        const MAX_ENTITY_EDGES: usize = 400;

        for f in &facts {
            let fid = format!("fact:{}", f.id);
            nodes.push(json!({"id": fid, "kind": "fact", "label": f.statement, "layer": f.layer, "corpus": f.corpus, "citation": f.citation, "confidence": f.confidence, "status": f.status, "retention": f.retention}));
            edges.push(json!({"source": format!("episode:{}", f.episode_id), "target": format!("fact:{}", f.id), "kind": "cites"}));
            if let Some(old_id) = f.supersedes_fact_id {
                edges.push(json!({"source": format!("fact:{}", f.id), "target": format!("fact:{old_id}"), "kind": "supersedes"}));
            }

            if entity_edge_count < MAX_ENTITY_EDGES {
                let mut ent_stmt = self.conn.prepare_cached(
                    "SELECT e.id, e.canonical_name, e.display_name, fe.role
                     FROM fact_entities fe
                     JOIN entities e ON e.id = fe.entity_id
                     WHERE fe.fact_id = ?1
                     ORDER BY e.id ASC",
                )?;
                let ent_rows: Vec<(i64, String, String, String)> = ent_stmt
                    .query_map(params![f.id], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                drop(ent_stmt);

                for (ent_id, canon, display, role) in ent_rows {
                    if entity_edge_count >= MAX_ENTITY_EDGES {
                        break;
                    }
                    if !seen_entities.contains(&ent_id) {
                        if seen_entities.len() >= MAX_ENTITY_NODES {
                            continue;
                        }
                        seen_entities.insert(ent_id);
                        nodes.push(json!({
                            "id": format!("entity:{ent_id}"),
                            "kind": "entity",
                            "label": display,
                            "canonical_name": canon
                        }));
                    }
                    edges.push(json!({
                        "source": format!("fact:{}", f.id),
                        "target": format!("entity:{ent_id}"),
                        "kind": "mentions",
                        "role": role
                    }));
                    entity_edge_count += 1;
                }
            }

            if entity_edge_count < MAX_ENTITY_EDGES
                && let Some((subj_id, canon, display, pred, obj)) = self
                    .conn
                    .query_row(
                        "SELECT t.subject_entity_id, e.canonical_name, e.display_name, t.predicate, t.object_value
                         FROM fact_triples t
                         JOIN entities e ON e.id = t.subject_entity_id
                         WHERE t.fact_id = ?1",
                        params![f.id],
                        |r| {
                            Ok((
                                r.get::<_, i64>(0)?,
                                r.get::<_, String>(1)?,
                                r.get::<_, String>(2)?,
                                r.get::<_, String>(3)?,
                                r.get::<_, String>(4)?,
                            ))
                        },
                    )
                    .optional()?
            {
                if !seen_entities.contains(&subj_id) && seen_entities.len() < MAX_ENTITY_NODES {
                    seen_entities.insert(subj_id);
                    nodes.push(json!({
                        "id": format!("entity:{subj_id}"),
                        "kind": "entity",
                        "label": display,
                        "canonical_name": canon
                    }));
                }
                if seen_entities.contains(&subj_id) {
                    edges.push(json!({
                        "source": format!("fact:{}", f.id),
                        "target": format!("entity:{subj_id}"),
                        "kind": "triple",
                        "predicate": pred,
                        "object": obj
                    }));
                    entity_edge_count += 1;
                }
            }
        }
        if !seen_entities.is_empty() && entity_edge_count < MAX_ENTITY_EDGES {
            let mut syn_stmt = self.conn.prepare(
                "SELECT entity_a, entity_b, similarity, source
                 FROM entity_synonym_edges
                 WHERE entity_a < entity_b
                 ORDER BY similarity DESC, entity_a ASC, entity_b ASC
                 LIMIT 200",
            )?;
            let syn_rows: Vec<(i64, i64, f64, String)> = syn_stmt
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            drop(syn_stmt);
            for (ea, eb, sim, src_kind) in syn_rows {
                if entity_edge_count >= MAX_ENTITY_EDGES {
                    break;
                }
                if seen_entities.contains(&ea) && seen_entities.contains(&eb) {
                    edges.push(json!({
                        "source": format!("entity:{ea}"),
                        "target": format!("entity:{eb}"),
                        "kind": "synonym",
                        "similarity": sim,
                        "edge_source": src_kind
                    }));
                    entity_edge_count += 1;
                }
            }
        }

        Ok(json!({
            "layers": layers,
            "nodes": nodes,
            "edges": edges
        }))
    }

    /// Sleep-time consolidation pipeline:
    /// 1. Deterministic chronological triple contradiction consolidation.
    /// 2. Backfill missing episode/fact/entity vectors (when embedder online) and link HippoRAG-2 synonyms.
    /// 3. Near-duplicate active fact detection (cosine >= 0.95 within same layer+corpus), superseding older duplicates when apply=true.
    /// 4. Optional LLM semantic contradiction detection & cited reflection synthesis (fail-open, redaction-guarded).
    pub fn sleep_consolidate_with_policy(
        &self,
        config: &Config,
        embedder: Option<&Embedder>,
        layer: Option<&str>,
        corpus: Option<&str>,
        apply: bool,
        policy: SleepPolicy,
    ) -> Result<Value> {
        let effective_apply = apply && !policy.preview_only;
        let mut out = self.sleep_consolidate(config, embedder, layer, corpus, effective_apply)?;
        if let Some(obj) = out.as_object_mut() {
            obj.insert("safe".into(), json!(policy.safe));
            obj.insert("preview_only".into(), json!(policy.preview_only));
            obj.insert("effective_apply".into(), json!(effective_apply));
        }
        Ok(out)
    }

    pub fn withdraw_source(
        &self,
        source_ref: Option<&str>,
        producer_id: Option<&str>,
        event_id: Option<&str>,
        reason: Option<&str>,
    ) -> Result<Value> {
        self.withdraw_source_scoped(source_ref, producer_id, event_id, reason, None, None)
    }

    pub fn withdraw_source_scoped(
        &self,
        source_ref: Option<&str>,
        producer_id: Option<&str>,
        event_id: Option<&str>,
        reason: Option<&str>,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<Value> {
        for field in [reason, source_ref, producer_id, event_id].into_iter().flatten() {
            if let Err(blocked) = redaction::check_secrets(field) {
                anyhow::bail!("redaction_blocked: {blocked}");
            }
        }
        let scope_layer = layer.map(str::trim).filter(|s| !s.is_empty());
        let scope_corpus = corpus.map(str::trim).filter(|s| !s.is_empty());
        if let Some(l) = scope_layer {
            validate_label(l, "layer")?;
        }
        if let Some(c) = scope_corpus {
            validate_label(c, "corpus")?;
        }

        let tx = self.begin_immediate_tx()?;
        let now = canonical_utc_rfc3339(Utc::now());
        let has = |v: Option<&str>| v.is_some_and(|s| !s.trim().is_empty());
        ensure!(has(producer_id) == has(event_id) && (has(source_ref) || has(event_id)),
                "provide a source reference or a complete event key");
        let mut withdrawn_episodes: Vec<i64> = Vec::new();
        let mut tombstoned = 0usize;
        let mut withdrawn_blob: Option<String> = None;

        if let (Some(pid), Some(eid)) = (
            producer_id.map(str::trim).filter(|s| !s.is_empty()),
            event_id.map(str::trim).filter(|s| !s.is_empty()),
        ) {
            let mut stmt = tx.prepare(
                "SELECT id FROM episodes
                 WHERE producer_id = ?1 AND event_id = ?2
                   AND (?3 IS NULL OR layer = ?3)
                   AND (?4 IS NULL OR corpus = ?4)",
            )?;
            let ids: Vec<i64> = stmt
                .query_map(params![pid, eid, scope_layer, scope_corpus], |r| r.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let should_tombstone = (scope_layer.is_none() && scope_corpus.is_none()) || !ids.is_empty();
            if should_tombstone {
                tx.execute(
                    "INSERT OR REPLACE INTO event_tombstones(producer_id, event_id, reason, withdrawn_at)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![pid, eid, reason, now],
                )?;
                tombstoned += 1;
            }
            withdrawn_episodes.extend(ids);
        }

        if let Some(raw) = source_ref.map(str::trim).filter(|s| !s.is_empty()) {
            let mut sref = raw.to_string();
            if sref.len() >= payload_store::PREFIX.len()
                && sref[..payload_store::PREFIX.len()].eq_ignore_ascii_case(payload_store::PREFIX)
            {
                let sha = payload_store::parse_sha(&format!(
                    "{}{}",
                    payload_store::PREFIX,
                    &sref[payload_store::PREFIX.len()..]
                ))?;
                sref = format!("{}{sha}", payload_store::PREFIX);
            }
            let sref = sref.as_str();
            let mut stmt = tx.prepare(
                "SELECT id, producer_id, event_id FROM episodes
                 WHERE (source_ref = ?1 OR (source_ref IS NULL AND source = ?1))
                   AND (?2 IS NULL OR layer = ?2)
                   AND (?3 IS NULL OR corpus = ?3)",
            )?;
            let rows: Vec<(i64, Option<String>, Option<String>)> = stmt
                .query_map(params![sref, scope_layer, scope_corpus], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if let Some(sha) = sref.strip_prefix(payload_store::PREFIX) {
                let matched = tx.execute(
                    "UPDATE payload_blobs SET withdrawn=1 WHERE source_ref=?1 AND sha256=?2
                     AND (?3 IS NULL OR layer=?3) AND (?4 IS NULL OR corpus=?4)",
                    params![sref, sha, scope_layer, scope_corpus],
                )?;
                if matched > 0 {
                    withdrawn_blob = Some(sha.to_string());
                }
            }
            let should_tombstone_sref = (scope_layer.is_none() && scope_corpus.is_none())
                || !rows.is_empty() || withdrawn_blob.is_some();
            let has_unkeyed_or_empty = rows.is_empty() || rows.iter().any(|(_, p, e)| p.is_none() || e.is_none());
            for (ep_id, pid_opt, eid_opt) in rows {
                if !withdrawn_episodes.contains(&ep_id) {
                    withdrawn_episodes.push(ep_id);
                }
                if let (Some(pid), Some(eid)) = (pid_opt, eid_opt) {
                    tx.execute(
                        "INSERT OR REPLACE INTO event_tombstones(producer_id, event_id, reason, withdrawn_at)
                         VALUES (?1, ?2, ?3, ?4)",
                        params![pid, eid, reason, now],
                    )?;
                    tombstoned += 1;
                }
            }
            if should_tombstone_sref {
                tx.execute(
                    "INSERT OR REPLACE INTO source_ref_tombstones(source_ref, scope_layer, scope_corpus, reason, withdrawn_at)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![sref, scope_layer.unwrap_or(""), scope_corpus.unwrap_or(""), reason, now],
                )?;
                if has_unkeyed_or_empty {
                    tombstoned += 1;
                }
            }
        }

        let mut related = tx.prepare(
            "SELECT e.id FROM episodes e
             WHERE (?1 IS NULL OR e.layer = ?1)
               AND (?2 IS NULL OR e.corpus = ?2)
               AND NOT EXISTS (SELECT 1 FROM v06_sources s WHERE s.episode_id=e.id AND s.withdrawn=1)
               AND (
                   EXISTS (SELECT 1 FROM event_tombstones t
                           WHERE t.producer_id = e.producer_id AND t.event_id = e.event_id)
                   OR EXISTS (SELECT 1 FROM source_ref_tombstones st
                              WHERE st.source_ref = COALESCE(e.source_ref, e.source)
                                AND (st.scope_layer = '' OR st.scope_layer = e.layer)
                                AND (st.scope_corpus = '' OR st.scope_corpus = e.corpus))
               )"
        )?;
        for id in related.query_map(params![scope_layer, scope_corpus], |r| r.get::<_, i64>(0))? {
            withdrawn_episodes.push(id?);
        }
        drop(related);
        withdrawn_episodes.sort_unstable();
        withdrawn_episodes.dedup();
        let mut retracted_facts = 0usize;
        let mut deleted_vectors = 0usize;
        for ep_id in &withdrawn_episodes {
            tx.execute("INSERT INTO v06_sources(episode_id,withdrawn) VALUES (?1,1)
                ON CONFLICT(episode_id) DO UPDATE SET withdrawn=1", params![ep_id])?;
            deleted_vectors += tx.execute(
                "DELETE FROM memory_vectors WHERE record_type = 'episode' AND record_id = ?1",
                params![ep_id],
            )?;
            deleted_vectors += tx.execute(
                "DELETE FROM memory_vectors WHERE record_type = 'fact' AND record_id IN (SELECT id FROM facts WHERE episode_id = ?1)",
                params![ep_id],
            )?;
            let n = tx.execute(
                "UPDATE facts SET status = 'retracted' WHERE episode_id = ?1 AND status != 'retracted'",
                params![ep_id],
            )?;
            retracted_facts += n;
            tx.execute("DELETE FROM episodes_fts WHERE rowid = ?1", params![ep_id])?;
            tx.execute("UPDATE foresight_states SET status='expired' WHERE source_episode_id=?1 AND status='open'", params![ep_id])?;
        }
        if !withdrawn_episodes.is_empty() || tombstoned != 0 {
            Self::record_audit_on(
                &tx,
                "source_withdraw",
                scope_layer.unwrap_or("all"),
                scope_corpus.unwrap_or("all"),
                "withdrawal",
                &format!("Withheld {} episodes and {} facts", withdrawn_episodes.len(), retracted_facts),
            )?;
        }
        tx.commit()?;
        if let Some(sha) = withdrawn_blob.as_deref() {
            self.remove_unreferenced_payload(sha)?;
        }
        Ok(json!({
            "withdrawn_episodes": withdrawn_episodes,
            "retracted_facts": retracted_facts,
            "deleted_vectors": deleted_vectors,
            "tombstoned_events": tombstoned,
            "withdrawn_at": now,
        }))
    }

    pub fn sleep_consolidate(
        &self,
        config: &Config,
        embedder: Option<&Embedder>,
        layer: Option<&str>,
        corpus: Option<&str>,
        apply: bool,
    ) -> Result<Value> {
        if let Some(l) = layer {
            validate_label(l, "layer")?;
        }
        if let Some(c) = corpus {
            validate_label(c, "corpus")?;
        }

        // Step 1: Deterministic triple consolidation.
        let deterministic = self.consolidate(layer, corpus, apply)?;

        // Step 2: Backfill missing vectors + HippoRAG-2 entity synonym linking.
        let vectors_embedded = if let Some(emb) = embedder
            && emb.has_endpoints()
            && !config.model.trim().is_empty()
        {
            self.embed_missing(emb, &config.model).unwrap_or(0)
        } else {
            0
        };
        let synonym_edges_linked = self.link_entity_synonyms(0.78, 2_000)?;

        // Step 3: Near-duplicate fact detection (cosine >= 0.95 within same (layer, corpus) and active status).
        struct FactVecRow {
            id: i64,
            layer: String,
            corpus: String,
            valid_from: String,
            supersedes_fact_id: Option<i64>,
            model: String,
            dim: i64,
            blob: Vec<u8>,
            statement: String,
        }
        let fact_vecs: Vec<FactVecRow> = {
            let mut stmt = self.conn.prepare(
                "SELECT f.id, f.layer, f.corpus, f.valid_from, f.supersedes_fact_id,
                        mv.model, mv.dim, mv.vector, f.statement
                 FROM facts f
                 JOIN memory_vectors mv
                   ON mv.record_type = 'fact' AND mv.record_id = f.id
                 WHERE f.status = 'active'
                   AND (?1 IS NULL OR f.layer = ?1)
                   AND (?2 IS NULL OR f.corpus = ?2)
                 ORDER BY f.valid_from ASC, f.id ASC
                 LIMIT 1000",
            )?;
            stmt.query_map(params![layer, corpus], |r| {
                Ok(FactVecRow {
                    id: r.get(0)?,
                    layer: r.get(1)?,
                    corpus: r.get(2)?,
                    valid_from: r.get(3)?,
                    supersedes_fact_id: r.get(4)?,
                    model: r.get(5)?,
                    dim: r.get(6)?,
                    blob: r.get(7)?,
                    statement: r.get(8)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut dedup_groups: BTreeMap<(String, String, String, i64), Vec<FactVecRow>> =
            BTreeMap::new();
        for row in fact_vecs {
            dedup_groups
                .entry((
                    row.layer.clone(),
                    row.corpus.clone(),
                    row.model.clone(),
                    row.dim,
                ))
                .or_default()
                .push(row);
        }

        let mut near_duplicates = Vec::new();
        let mut near_duplicates_applied = 0usize;
        let mut superseded_ids: HashSet<i64> = HashSet::new();

        {
            let tx = if apply {
                Some(self.begin_immediate_tx()?)
            } else {
                None
            };
            for group in dedup_groups.values() {
                if group.len() < 2 {
                    continue;
                }
                for i in 0..(group.len() - 1) {
                    let older = &group[i];
                    if superseded_ids.contains(&older.id) {
                        continue;
                    }
                    if is_passive_event_statement(&older.statement) {
                        continue;
                    }
                    for newer in &group[(i + 1)..] {
                        if is_passive_event_statement(&newer.statement) {
                            continue;
                        }
                        if compare_timestamps(&newer.valid_from, &older.valid_from)
                            != std::cmp::Ordering::Greater
                        {
                            continue;
                        }
                        if let Some(sim) = cosine_similarity_le_blobs(&older.blob, &newer.blob)
                            && sim >= 0.95
                        {
                            near_duplicates.push(json!({
                                "layer": newer.layer,
                                "corpus": newer.corpus,
                                "older_fact_id": older.id,
                                "newer_fact_id": newer.id,
                                "similarity": sim
                            }));
                            superseded_ids.insert(older.id);
                            if let Some(ref tx) = tx
                                && let CloseOutcome::Closed { .. } = Self::close_fact_interval_on(
                                    tx,
                                    older.id,
                                    &newer.layer,
                                    &newer.corpus,
                                    &newer.valid_from,
                                    CloseMode::AutoOrConsolidate,
                                )?
                            {
                                if newer.supersedes_fact_id.is_none() {
                                    tx.execute(
                                        "UPDATE facts SET supersedes_fact_id = COALESCE(supersedes_fact_id, ?1)
                                         WHERE id = ?2",
                                        params![older.id, newer.id],
                                    )?;
                                }
                                Self::record_audit_on(
                                    tx,
                                    "sleep_dedup_supersede",
                                    &newer.layer,
                                    &newer.corpus,
                                    &format!("fact:{}", newer.id),
                                    &format!(
                                        "Superseded near-duplicate fact:{} (cosine={sim:.3})",
                                        older.id
                                    ),
                                )?;
                                near_duplicates_applied += 1;
                            }
                            break;
                        }
                    }
                }
            }
            if let Some(tx) = tx {
                tx.commit()?;
            }
        }

        // Step 4: Opt-in LLM semantic contradictions & reflection synthesis (fail-open).
        let mut llm_used = false;
        let mut semantic_contradictions = Vec::new();
        let mut semantic_supersessions_applied = 0usize;
        let mut reflections = Vec::new();
        let mut reflections_created = Vec::new();

        if config
            .llm_endpoint
            .as_deref()
            .is_some_and(|ep| !ep.trim().is_empty())
        {
            struct ActiveFactLite {
                id: i64,
                episode_id: i64,
                layer: String,
                corpus: String,
                statement: String,
                valid_from: String,
            }
            let scoped_facts: Vec<ActiveFactLite> = {
                let mut stmt = self.conn.prepare(
                    "SELECT id, episode_id, layer, corpus, statement, valid_from
                     FROM facts
                     WHERE status = 'active'
                       AND (?1 IS NULL OR layer = ?1)
                       AND (?2 IS NULL OR corpus = ?2)
                     ORDER BY valid_from ASC, id ASC
                     LIMIT 60",
                )?;
                stmt.query_map(params![layer, corpus], |r| {
                    Ok(ActiveFactLite {
                        id: r.get(0)?,
                        episode_id: r.get(1)?,
                        layer: r.get(2)?,
                        corpus: r.get(3)?,
                        statement: r.get(4)?,
                        valid_from: r.get(5)?,
                    })
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            };

            if !scoped_facts.is_empty() {
                let fact_map: HashMap<i64, &ActiveFactLite> =
                    scoped_facts.iter().map(|f| (f.id, f)).collect();
                let payload_json = Value::Array(
                    scoped_facts
                        .iter()
                        .map(|f| {
                            json!({
                                "id": f.id,
                                "episode_id": f.episode_id,
                                "layer": f.layer,
                                "corpus": f.corpus,
                                "statement": f.statement,
                                "valid_from": f.valid_from
                            })
                        })
                        .collect(),
                )
                .to_string();

                if let Some(sleep_refl) =
                    cognitive::detect_semantic_contradictions_and_reflections(config, &payload_json)
                {
                    llm_used = true;

                    // Apply/report paraphrased contradictions strictly within same (layer, corpus).
                    let tx = if apply {
                        Some(self.begin_immediate_tx()?)
                    } else {
                        None
                    };
                    for c in sleep_refl.contradictions {
                        let (Some(older), Some(newer)) =
                            (fact_map.get(&c.older_fact_id), fact_map.get(&c.newer_fact_id))
                        else {
                            continue;
                        };
                        if older.layer != newer.layer || older.corpus != newer.corpus {
                            continue;
                        }
                        let safe_reason = if redaction::check_secrets(&c.reason).is_err() {
                            "[REDACTED]".to_string()
                        } else {
                            c.reason.clone()
                        };
                        semantic_contradictions.push(json!({
                            "layer": newer.layer,
                            "corpus": newer.corpus,
                            "older_fact_id": older.id,
                            "newer_fact_id": newer.id,
                            "reason": safe_reason
                        }));
                        if let Some(ref tx) = tx
                            && let CloseOutcome::Closed { .. } = Self::close_fact_interval_on(
                                tx,
                                older.id,
                                &newer.layer,
                                &newer.corpus,
                                &newer.valid_from,
                                CloseMode::AutoOrConsolidate,
                            )?
                        {
                            tx.execute(
                                "UPDATE facts SET supersedes_fact_id = COALESCE(supersedes_fact_id, ?1)
                                 WHERE id = ?2 AND layer = ?3 AND corpus = ?4",
                                params![older.id, newer.id, newer.layer, newer.corpus],
                            )?;
                            Self::record_audit_on(
                                tx,
                                "sleep_semantic_supersede",
                                &newer.layer,
                                &newer.corpus,
                                &format!("fact:{}", newer.id),
                                &format!(
                                    "Semantic contradiction superseded fact:{} ({})",
                                    older.id, safe_reason
                                ),
                            )?;
                            semantic_supersessions_applied += 1;
                        }
                    }
                    if let Some(tx) = tx {
                        tx.commit()?;
                    }

                    // Process reflection facts with pre-write redaction checks.
                    for r in sleep_refl.reflections {
                        let mut redaction_ok = redaction::check_secrets(&r.statement);
                        if redaction_ok.is_ok()
                            && let Some(ref s) = r.subject
                        {
                            redaction_ok = redaction::check_secrets(s);
                        }
                        if redaction_ok.is_ok()
                            && let Some(ref p) = r.predicate
                        {
                            redaction_ok = redaction::check_secrets(p);
                        }
                        if redaction_ok.is_ok()
                            && let Some(ref o) = r.object
                        {
                            redaction_ok = redaction::check_secrets(o);
                        }
                        if let Err(blocked) = redaction_ok {
                            let _ = self.record_audit(
                                "redaction_blocked",
                                layer.unwrap_or("semantic"),
                                corpus.unwrap_or("default"),
                                "sleep:reflection",
                                &format!("Blocked sleep reflection by rule {}", blocked.rule),
                            );
                            continue;
                        }

                        let cited: Vec<i64> = r
                            .source_fact_ids
                            .iter()
                            .copied()
                            .filter(|id| fact_map.contains_key(id))
                            .collect();
                        let anchor = cited
                            .first()
                            .and_then(|id| fact_map.get(id).copied())
                            .or_else(|| scoped_facts.last());
                        let Some(anchor) = anchor else {
                            continue;
                        };
                        let target_layer = r
                            .layer
                            .as_deref()
                            .filter(|l| matches!(*l, "semantic" | "procedural"))
                            .unwrap_or("semantic");
                        let cited_label = if cited.is_empty() {
                            format!("fact:{}", anchor.id)
                        } else {
                            cited
                                .iter()
                                .map(|id| format!("fact:{id}"))
                                .collect::<Vec<_>>()
                                .join(",")
                        };
                        reflections.push(json!({
                            "statement": r.statement,
                            "layer": target_layer,
                            "corpus": anchor.corpus,
                            "episode_id": anchor.episode_id,
                            "source_fact_ids": cited,
                            "confidence": r.confidence
                        }));

                        if apply {
                            // Ensure a reflection episode exists in target_layer if different from anchor layer.
                            let ep_id = if anchor.layer == target_layer {
                                anchor.episode_id
                            } else {
                                let ep = self.add_episode_with_embedder(
                                    &NewEpisode {
                                        layer: target_layer.to_string(),
                                        corpus: anchor.corpus.clone(),
                                        title: "Sleep consolidation reflection".to_string(),
                                        content: format!(
                                            "Distilled reflection synthesized from {cited_label}."
                                        ),
                                        source: "sleep".to_string(),
                                    },
                                    embedder,
                                    &config.model,
                                )?;
                                ep.id
                            };
                            if let Ok(created) = self.add_fact_with_embedder(
                                &NewFact {
                                    episode_id: ep_id,
                                    statement: r.statement.clone(),
                                    confidence: r.confidence,
                                    subject: r.subject.clone(),
                                    predicate: r.predicate.clone(),
                                    object: r.object.clone(),
                                    ..Default::default()
                                },
                                embedder,
                                &config.model,
                            ) {
                                let _ = self.record_audit(
                                    "sleep_reflection",
                                    &created.layer,
                                    &created.corpus,
                                    &format!("fact:{}", created.id),
                                    &format!(
                                        "Synthesized reflection fact:{} citing [{}]",
                                        created.id, cited_label
                                    ),
                                );
                                reflections_created.push(serde_json::to_value(&created)?);
                            }
                        }
                    }
                }
            }
        }

        let (scenes_rebuilt, expired_foresight_count, disk_ann_compacted) = if apply {
            let report = crate::scenes::rebuild_scenes(
                &self.conn,
                corpus,
                crate::scenes::DEFAULT_TEMPORAL_WINDOW_SECS,
            )?;
            let expired = crate::scenes::expire_overdue_foresight(&self.conn, None, corpus)?;
            let total_vecs: i64 = self
                .conn
                .query_row("SELECT COUNT(*) FROM memory_vectors", [], |r| r.get(0))
                .unwrap_or(0);
            let compacted = if total_vecs > DISK_ANN_AUTO_COMPACT_THRESHOLD
                && let Some(target_model) = self.default_vector_model(Some(&config.model))
            {
                self.compact_disk_ann(&target_model).ok()
            } else {
                None
            };
            (report.scenes_rebuilt, expired, compacted)
        } else {
            (0, 0, None)
        };

        let _ = self.record_audit(
            "sleep_consolidate",
            layer.unwrap_or("all"),
            corpus.unwrap_or("all"),
            "sleep",
            &format!(
                "Sleep consolidation (apply={apply}): vectors={vectors_embedded}, synonyms={synonym_edges_linked}, near_dups={}, scenes={scenes_rebuilt}, expired_foresight={expired_foresight_count}",
                near_duplicates.len()
            ),
        );

        Ok(json!({
            "applied": apply,
            "layer": layer,
            "corpus": corpus,
            "deterministic": deterministic,
            "vectors_embedded": vectors_embedded,
            "synonym_edges_linked": synonym_edges_linked,
            "near_duplicates_detected": near_duplicates.len(),
            "near_duplicates_superseded": near_duplicates_applied,
            "near_duplicates": near_duplicates,
            "llm_used": llm_used,
            "semantic_contradictions": semantic_contradictions,
            "semantic_supersessions_applied": semantic_supersessions_applied,
            "reflections": reflections,
            "reflections_created": reflections_created,
            "scenes_rebuilt": scenes_rebuilt,
            "expired_foresight_count": expired_foresight_count,
            "disk_ann_compacted": disk_ann_compacted
        }))
    }

    /// Resumable, idempotent, zero-LLM maintenance over stored facts.
    ///
    /// Pages active facts after `cursor_fact_id`, counts missing embeddings without
    /// inventing vectors, flags active triple contradictions without modifying
    /// originals, optionally applies near-duplicate supersession, and optionally
    /// runs a passive WAL checkpoint plus `PRAGMA optimize`. Withdrawn episodes
    /// and retracted facts are never treated as active, resurrected, or consolidated.
    pub fn run_maintenance_pass(
        &self,
        req: &MaintenancePassRequest,
    ) -> Result<MaintenancePassReceipt> {
        let started = Instant::now();
        let layer = req
            .layer
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let corpus = req
            .corpus
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(l) = layer {
            validate_label(l, "layer")?;
        }
        if let Some(c) = corpus {
            validate_label(c, "corpus")?;
        }
        let cursor = req.cursor_fact_id.unwrap_or(0).max(0);
        let max_items = req.max_items.unwrap_or(100).clamp(1, 1000);
        let dry_run = req.dry_run.unwrap_or(false);
        let run_wal_optimize = req.run_wal_optimize.unwrap_or(true);

        struct PageFact {
            id: i64,
            status: String,
            withdrawn: bool,
        }

        let mut page_rows: Vec<PageFact> = {
            let mut stmt = self.conn.prepare(
                "SELECT f.id, f.status,
                        CASE WHEN EXISTS(
                            SELECT 1 FROM v06_sources s
                            WHERE s.episode_id = f.episode_id AND s.withdrawn = 1
                        ) THEN 1 ELSE 0 END
                 FROM facts f
                 WHERE f.id > ?1
                   AND (?2 IS NULL OR f.layer = ?2)
                   AND (?3 IS NULL OR f.corpus = ?3)
                 ORDER BY f.id ASC
                 LIMIT ?4",
            )?;
            stmt.query_map(
                params![cursor, layer, corpus, (max_items as i64) + 1],
                |r| {
                    Ok(PageFact {
                        id: r.get(0)?,
                        status: r.get(1)?,
                        withdrawn: r.get::<_, i64>(2)? != 0,
                    })
                },
            )?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let has_more = page_rows.len() > max_items;
        if has_more {
            page_rows.truncate(max_items);
        }
        let next_cursor_fact_id = page_rows.last().map(|row| row.id).unwrap_or(cursor);

        let eligible = |row: &PageFact| row.status == "active" && !row.withdrawn;
        let active_page: Vec<&PageFact> = page_rows.iter().filter(|row| eligible(row)).collect();
        let scanned_facts = active_page.len();
        let page_active_ids: HashSet<i64> = active_page.iter().map(|row| row.id).collect();

        let mut missing_embeddings = 0usize;
        for row in &active_page {
            let has_vector: bool = self.conn.query_row(
                "SELECT EXISTS(
                    SELECT 1 FROM memory_vectors
                    WHERE record_type = 'fact' AND record_id = ?1
                 )",
                params![row.id],
                |r| r.get(0),
            )?;
            if !has_vector {
                missing_embeddings += 1;
            }
        }

        struct TripleFact {
            id: i64,
            layer: String,
            corpus: String,
            subject: String,
            predicate: String,
            object: String,
            valid_from: String,
            ingested_at: String,
        }
        let scoped_triples: Vec<TripleFact> = {
            let mut stmt = self.conn.prepare(
                "SELECT f.id, f.layer, f.corpus, e.canonical_name, t.predicate, t.object_value,
                        f.valid_from, f.ingested_at
                 FROM facts f
                 JOIN fact_triples t ON t.fact_id = f.id
                 JOIN entities e ON e.id = t.subject_entity_id
                 WHERE f.status = 'active'
                   AND (?1 IS NULL OR f.layer = ?1)
                   AND (?2 IS NULL OR f.corpus = ?2)
                   AND NOT EXISTS(
                        SELECT 1 FROM v06_sources s
                        WHERE s.episode_id = f.episode_id AND s.withdrawn = 1
                   )
                 ORDER BY f.id ASC",
            )?;
            stmt.query_map(params![layer, corpus], |r| {
                Ok(TripleFact {
                    id: r.get(0)?,
                    layer: r.get(1)?,
                    corpus: r.get(2)?,
                    subject: r.get(3)?,
                    predicate: r.get(4)?,
                    object: r.get(5)?,
                    valid_from: r.get(6)?,
                    ingested_at: r.get(7)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut grouped: BTreeMap<(String, String, String, String), Vec<&TripleFact>> =
            BTreeMap::new();
        for triple in &scoped_triples {
            grouped
                .entry((
                    triple.layer.clone(),
                    triple.corpus.clone(),
                    triple.subject.clone(),
                    triple.predicate.clone(),
                ))
                .or_default()
                .push(triple);
        }

        let mut contradiction_pairs = Vec::new();
        let mut seen_pairs: HashSet<(i64, i64)> = HashSet::new();
        for group in grouped.values() {
            if group.len() < 2 {
                continue;
            }
            for i in 0..group.len() {
                for other in group.iter().skip(i + 1) {
                    let left = group[i];
                    if left.object == other.object {
                        continue;
                    }
                    if !page_active_ids.contains(&left.id) && !page_active_ids.contains(&other.id) {
                        continue;
                    }
                    let (a, b) = if left.id < other.id {
                        (left, *other)
                    } else {
                        (*other, left)
                    };
                    if !seen_pairs.insert((a.id, b.id)) {
                        continue;
                    }
                    contradiction_pairs.push(MaintenanceContradictionFlag {
                        layer: a.layer.clone(),
                        corpus: a.corpus.clone(),
                        subject: a.subject.clone(),
                        predicate: a.predicate.clone(),
                        fact_id_a: a.id,
                        fact_id_b: b.id,
                        object_a: a.object.clone(),
                        object_b: b.object.clone(),
                        valid_from_a: a.valid_from.clone(),
                        valid_from_b: b.valid_from.clone(),
                        ingested_at_a: a.ingested_at.clone(),
                        ingested_at_b: b.ingested_at.clone(),
                    });
                }
            }
        }
        contradiction_pairs.sort_by_key(|pair| (pair.fact_id_a, pair.fact_id_b));
        let contradictions_found = contradiction_pairs.len();

        let consolidated_count = if dry_run {
            0
        } else {
            self.maintenance_near_duplicate_cleanup(layer, corpus, &page_active_ids)?
        };

        let mut wal_optimized = false;
        if run_wal_optimize && !dry_run {
            let _: (i64, i64, i64) = self.conn.query_row(
                "PRAGMA wal_checkpoint(PASSIVE)",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?;
            self.conn.execute_batch("PRAGMA optimize;")?;
            wal_optimized = true;
        }

        Ok(MaintenancePassReceipt {
            scanned_facts,
            missing_embeddings,
            contradictions_found,
            contradiction_pairs,
            consolidated_count,
            next_cursor_fact_id,
            has_more,
            wal_optimized,
            dry_run,
            elapsed_ms: started.elapsed().as_millis() as u64,
            store_gen: self.store_gen()?,
        })
    }

    /// Near-duplicate supersession for maintenance. Originals are superseded, never deleted.
    fn maintenance_near_duplicate_cleanup(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        page_active_ids: &HashSet<i64>,
    ) -> Result<usize> {
        if page_active_ids.is_empty() {
            return Ok(0);
        }
        struct FactVecRow {
            id: i64,
            layer: String,
            corpus: String,
            valid_from: String,
            supersedes_fact_id: Option<i64>,
            model: String,
            dim: i64,
            blob: Vec<u8>,
            statement: String,
        }
        let fact_vecs: Vec<FactVecRow> = {
            let mut stmt = self.conn.prepare(
                "SELECT f.id, f.layer, f.corpus, f.valid_from, f.supersedes_fact_id,
                        mv.model, mv.dim, mv.vector, f.statement
                 FROM facts f
                 JOIN memory_vectors mv
                   ON mv.record_type = 'fact' AND mv.record_id = f.id
                 WHERE f.status = 'active'
                   AND (?1 IS NULL OR f.layer = ?1)
                   AND (?2 IS NULL OR f.corpus = ?2)
                   AND NOT EXISTS(
                        SELECT 1 FROM v06_sources s
                        WHERE s.episode_id = f.episode_id AND s.withdrawn = 1
                   )
                 ORDER BY f.valid_from ASC, f.id ASC",
            )?;
            stmt.query_map(params![layer, corpus], |r| {
                Ok(FactVecRow {
                    id: r.get(0)?,
                    layer: r.get(1)?,
                    corpus: r.get(2)?,
                    valid_from: r.get(3)?,
                    supersedes_fact_id: r.get(4)?,
                    model: r.get(5)?,
                    dim: r.get(6)?,
                    blob: r.get(7)?,
                    statement: r.get(8)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut dedup_groups: BTreeMap<(String, String, String, i64), Vec<FactVecRow>> =
            BTreeMap::new();
        for row in fact_vecs {
            dedup_groups
                .entry((
                    row.layer.clone(),
                    row.corpus.clone(),
                    row.model.clone(),
                    row.dim,
                ))
                .or_default()
                .push(row);
        }

        let mut superseded_ids: HashSet<i64> = HashSet::new();
        let mut applied = 0usize;
        let tx = self.begin_immediate_tx()?;
        for group in dedup_groups.values() {
            if group.len() < 2 {
                continue;
            }
            for i in 0..(group.len() - 1) {
                let older = &group[i];
                if superseded_ids.contains(&older.id) {
                    continue;
                }
                if is_passive_event_statement(&older.statement) {
                    continue;
                }
                for newer in &group[(i + 1)..] {
                    if is_passive_event_statement(&newer.statement) {
                        continue;
                    }
                    if !page_active_ids.contains(&older.id) && !page_active_ids.contains(&newer.id)
                    {
                        continue;
                    }
                    if compare_timestamps(&newer.valid_from, &older.valid_from)
                        != std::cmp::Ordering::Greater
                    {
                        continue;
                    }
                    if let Some(sim) = cosine_similarity_le_blobs(&older.blob, &newer.blob)
                        && sim >= 0.95
                    {
                        superseded_ids.insert(older.id);
                        if let CloseOutcome::Closed { .. } = Self::close_fact_interval_on(
                            &tx,
                            older.id,
                            &newer.layer,
                            &newer.corpus,
                            &newer.valid_from,
                            CloseMode::AutoOrConsolidate,
                        )? {
                            if newer.supersedes_fact_id.is_none() {
                                tx.execute(
                                    "UPDATE facts SET supersedes_fact_id = COALESCE(supersedes_fact_id, ?1)
                                     WHERE id = ?2",
                                    params![older.id, newer.id],
                                )?;
                            }
                            Self::record_audit_on(
                                &tx,
                                "maintenance_dedup_supersede",
                                &newer.layer,
                                &newer.corpus,
                                &format!("fact:{}", newer.id),
                                &format!(
                                    "Superseded near-duplicate fact:{} (cosine={sim:.3})",
                                    older.id
                                ),
                            )?;
                            applied += 1;
                        }
                        break;
                    }
                }
            }
        }
        tx.commit()?;
        Ok(applied)
    }

    /// List pinned Letta/MemGPT-style Core Memory Blocks filtered by optional namespace / block_key.
    /// Return `(sessions_total, corpus_tokens_est)` for the given optional `layer`/`corpus` scope.
    /// `sessions_total` counts stored episodes; `corpus_tokens_est` estimates raw tokens across
    /// active facts plus episodes without child facts (`ceil(chars / 4)`).
    pub fn corpus_footprint(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<(usize, usize)> {
        #[allow(clippy::type_complexity)]
        static FOOTPRINT_CACHE: std::sync::OnceLock<
            std::sync::Mutex<
                HashMap<(PathBuf, DbFileIdentity, i64, Option<String>, Option<String>), (usize, usize)>,
            >,
        > = std::sync::OnceLock::new();
        let sgen = self.store_gen().unwrap_or(0);
        let cache_key = (
            self.db_path.clone(),
            self.db_identity,
            sgen,
            layer.map(str::to_string),
            corpus.map(str::to_string),
        );
        {
            let guard = FOOTPRINT_CACHE
                .get_or_init(|| std::sync::Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&hit) = guard.get(&cache_key) {
                return Ok(hit);
            }
        }
        let mut ep_conds: Vec<&str> = Vec::new();
        let mut ep_params: Vec<&str> = Vec::new();
        if let Some(l) = layer {
            ep_conds.push("layer = ?");
            ep_params.push(l);
        }
        if let Some(c) = corpus {
            ep_conds.push("corpus = ?");
            ep_params.push(c);
        }
        let ep_where = if ep_conds.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", ep_conds.join(" AND "))
        };
        let ep_sql = format!("SELECT COUNT(*) FROM episodes{ep_where}");
        let sessions_total_i64: i64 = self
            .conn
            .query_row(&ep_sql, rusqlite::params_from_iter(ep_params.iter()), |r| {
                r.get(0)
            })
            .unwrap_or(0);

        let mut fact_conds: Vec<&str> = vec!["status != 'superseded'"];
        let mut fact_params: Vec<&str> = Vec::new();
        if let Some(l) = layer {
            fact_conds.push("layer = ?");
            fact_params.push(l);
        }
        if let Some(c) = corpus {
            fact_conds.push("corpus = ?");
            fact_params.push(c);
        }
        let fact_sql = format!(
            "SELECT COALESCE(SUM(LENGTH(statement)), 0) FROM facts WHERE {}",
            fact_conds.join(" AND ")
        );
        let fact_chars: i64 = self
            .conn
            .query_row(
                &fact_sql,
                rusqlite::params_from_iter(fact_params.iter()),
                |r| r.get(0),
            )
            .unwrap_or(0);

        let mut orphan_conds: Vec<&str> = vec![
            "NOT EXISTS (SELECT 1 FROM facts f WHERE f.episode_id = e.id AND f.status != 'superseded')",
        ];
        let mut orphan_params: Vec<&str> = Vec::new();
        if let Some(l) = layer {
            orphan_conds.push("e.layer = ?");
            orphan_params.push(l);
        }
        if let Some(c) = corpus {
            orphan_conds.push("e.corpus = ?");
            orphan_params.push(c);
        }
        let orphan_sql = format!(
            "SELECT COALESCE(SUM(LENGTH(e.content)), 0) FROM episodes e WHERE {}",
            orphan_conds.join(" AND ")
        );
        let orphan_chars: i64 = self
            .conn
            .query_row(
                &orphan_sql,
                rusqlite::params_from_iter(orphan_params.iter()),
                |r| r.get(0),
            )
            .unwrap_or(0);

        let total_chars = fact_chars.max(0).saturating_add(orphan_chars.max(0)) as usize;
        let est_tok = total_chars.div_ceil(4);
        let res = (sessions_total_i64.max(0) as usize, est_tok);
        {
            let mut guard = FOOTPRINT_CACHE
                .get_or_init(|| std::sync::Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.len() >= 512 {
                guard.clear();
            }
            guard.insert(cache_key, res);
        }
        Ok(res)
    }

    pub fn list_memory_blocks(
        &self,
        namespace: Option<&str>,
        block_key: Option<&str>,
    ) -> Result<Vec<MemoryBlock>> {
        if let Some(ns) = namespace {
            validate_label(ns, "namespace")?;
        }
        if let Some(key) = block_key {
            validate_label(key, "block_key")?;
        }
        let mut stmt = self.conn.prepare(
            "SELECT namespace, block_key, content, max_chars, version, updated_at
             FROM memory_blocks
             WHERE (?1 IS NULL OR namespace = ?1)
               AND (?2 IS NULL OR block_key = ?2)
             ORDER BY namespace ASC, block_key ASC
             LIMIT 200",
        )?;
        let rows = stmt
            .query_map(params![namespace, block_key], |r| {
                let max_chars_i64: i64 = r.get(3)?;
                Ok(MemoryBlock {
                    namespace: r.get(0)?,
                    block_key: r.get(1)?,
                    content: r.get(2)?,
                    max_chars: usize::try_from(max_chars_i64).unwrap_or(DEFAULT_BLOCK_MAX_CHARS),
                    version: r.get(4)?,
                    updated_at: r.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn get_memory_block(
        &self,
        namespace: &str,
        block_key: &str,
    ) -> Result<Option<MemoryBlock>> {
        validate_label(namespace, "namespace")?;
        validate_label(block_key, "block_key")?;
        self.conn
            .query_row(
                "SELECT namespace, block_key, content, max_chars, version, updated_at
                 FROM memory_blocks
                 WHERE namespace = ?1 AND block_key = ?2",
                params![namespace, block_key],
                |r| {
                    let max_chars_i64: i64 = r.get(3)?;
                    Ok(MemoryBlock {
                        namespace: r.get(0)?,
                        block_key: r.get(1)?,
                        content: r.get(2)?,
                        max_chars: usize::try_from(max_chars_i64)
                            .unwrap_or(DEFAULT_BLOCK_MAX_CHARS),
                        version: r.get(4)?,
                        updated_at: r.get(5)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    /// Upsert a pinned Core Memory Block with label validation, pre-write secret redaction,
    /// max_chars enforcement, optimistic concurrency (`expected_version`), and audit logging.
    pub fn set_memory_block(&self, req: &UpsertMemoryBlock) -> Result<MemoryBlock> {
        validate_label(&req.namespace, "namespace")?;
        validate_label(&req.block_key, "block_key")?;

        if let Err(blocked) = redaction::check_secrets(&req.namespace)
            .and_then(|()| redaction::check_secrets(&req.block_key))
            .and_then(|()| redaction::check_secrets(&req.content))
        {
            let safe_ns = if redaction::check_secrets(&req.namespace).is_err() {
                "[REDACTED]"
            } else {
                req.namespace.as_str()
            };
            let safe_key = if redaction::check_secrets(&req.block_key).is_err() {
                "[REDACTED]"
            } else {
                req.block_key.as_str()
            };
            let _ = self.record_audit(
                "redaction_blocked",
                "core_memory",
                safe_ns,
                &format!("block:{safe_ns}:{safe_key}"),
                &format!("Blocked core memory block write by rule {}", blocked.rule),
            );
            return Err(blocked.into());
        }

        let max_chars = req.max_chars.unwrap_or(DEFAULT_BLOCK_MAX_CHARS);
        ensure!(
            (1..=MAX_BLOCK_CHARS_CAP).contains(&max_chars),
            "max_chars must be in 1..={MAX_BLOCK_CHARS_CAP}"
        );
        ensure!(
            req.content.chars().count() <= max_chars,
            "block content exceeds max_chars ({max_chars})"
        );

        let tx = self.begin_immediate_tx()?;
        let existing_version: Option<i64> = tx
            .query_row(
                "SELECT version FROM memory_blocks WHERE namespace = ?1 AND block_key = ?2",
                params![req.namespace, req.block_key],
                |r| r.get(0),
            )
            .optional()?;

        if let Some(expected) = req.expected_version {
            let actual = existing_version.unwrap_or(0);
            if actual != expected {
                return Err(BlockVersionConflict {
                    namespace: req.namespace.clone(),
                    block_key: req.block_key.clone(),
                    expected_version: expected,
                    actual_version: actual,
                }
                .into());
            }
        }

        let new_version = existing_version.map(|v| v + 1).unwrap_or(1);
        let now = canonical_utc_rfc3339(Utc::now());
        tx.execute(
            "INSERT INTO memory_blocks(namespace, block_key, content, max_chars, version, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(namespace, block_key) DO UPDATE SET
               content = excluded.content,
               max_chars = excluded.max_chars,
               version = excluded.version,
               updated_at = excluded.updated_at",
            params![
                req.namespace,
                req.block_key,
                req.content,
                max_chars as i64,
                new_version,
                now
            ],
        )?;
        Self::record_audit_on(
            &tx,
            "block_write",
            "core_memory",
            &req.namespace,
            &format!("block:{}:{}", req.namespace, req.block_key),
            &format!(
                "Updated core memory block '{}:{}' to v{new_version}",
                req.namespace, req.block_key
            ),
        )?;
        tx.commit()?;

        Ok(MemoryBlock {
            namespace: req.namespace.clone(),
            block_key: req.block_key.clone(),
            content: req.content.clone(),
            max_chars,
            version: new_version,
            updated_at: now,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_fact_fields(
        statement: &str,
        confidence: f64,
        status: &str,
        subject: Option<&str>,
        predicate: Option<&str>,
        object: Option<&str>,
        aliases: &[String],
        valid_from: Option<&str>,
        valid_until: Option<&str>,
        now: &str,
    ) -> Result<(String, Option<String>)> {
        ensure!(
            !statement.trim().is_empty() && statement.chars().count() <= 4096,
            "statement must be 1..=4096 chars"
        );
        ensure!(
            confidence.is_finite() && (0.0..=1.0).contains(&confidence),
            "confidence must be between 0.0 and 1.0"
        );
        ensure!(
            matches!(status, "active" | "superseded" | "draft" | "retired" | "retracted"),
            "status must be active, superseded, draft, retired, or retracted"
        );
        if let Some(s) = subject {
            ensure!(s.chars().count() <= 256, "subject must be <= 256 chars");
        }
        if let Some(p) = predicate {
            ensure!(p.chars().count() <= 128, "predicate must be <= 128 chars");
        }
        if let Some(o) = object {
            ensure!(o.chars().count() <= 1024, "object must be <= 1024 chars");
        }
        ensure!(aliases.len() <= 32, "aliases must have <= 32 entries");
        for alias in aliases {
            ensure!(alias.chars().count() <= 256, "alias must be <= 256 chars");
        }
        let vf = match valid_from {
            Some(ts) => validate_timestamp(ts, "valid_from")?,
            None => now.to_string(),
        };
        let vu = match valid_until {
            Some(ts) => Some(validate_timestamp(ts, "valid_until")?),
            None => None,
        };
        validate_fact_interval(&vf, vu.as_deref())?;
        Ok((vf, vu))
    }

    fn check_fact_redaction(
        statement: &str,
        subject: Option<&str>,
        predicate: Option<&str>,
        object: Option<&str>,
        aliases: &[String],
    ) -> std::result::Result<(), RedactionBlocked> {
        redaction::check_secrets(statement)?;
        if let Some(s) = subject {
            redaction::check_secrets(s)?;
        }
        if let Some(p) = predicate {
            redaction::check_secrets(p)?;
        }
        if let Some(o) = object {
            redaction::check_secrets(o)?;
        }
        for alias in aliases {
            redaction::check_secrets(alias)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_fact_on(
        tx: &Connection,
        episode_id: i64,
        layer: &str,
        corpus: &str,
        statement: &str,
        confidence: f64,
        status: &str,
        valid_from: &str,
        valid_until: Option<&str>,
        supersedes_fact_id: Option<i64>,
        subject: Option<&str>,
        predicate: Option<&str>,
        object: Option<&str>,
        aliases: &[String],
        auto_supersede: bool,
        now: &str,
    ) -> Result<Fact> {
        let statement = statement.trim();
        if let Some(old_id) = supersedes_fact_id {
            ensure!(status == "active", "only active facts may supersede");
            Self::ensure_supersede_role_allowed_on(tx, episode_id, old_id)?;
            Self::close_fact_interval_on(
                tx,
                old_id,
                layer,
                corpus,
                valid_from,
                CloseMode::ExplicitSupersede,
            )?;
        }

        tx.execute(
            "INSERT INTO facts(episode_id, layer, corpus, statement, confidence, status, valid_from, valid_until, ingested_at, supersedes_fact_id, access_count, last_accessed_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, ?9)",
            params![
                episode_id,
                layer,
                corpus,
                statement,
                confidence,
                status,
                valid_from,
                valid_until,
                now,
                supersedes_fact_id
            ],
        )?;
        let id = tx.last_insert_rowid();
        let (ep_event_time, ep_time_basis): (Option<String>, Option<String>) = tx
            .query_row(
                "SELECT event_time, source_time_basis FROM episodes WHERE id = ?1",
                params![episode_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
            .unwrap_or((None, None));
        let fts_text = crate::cognitive::fts_date_enrichment_for_fact(
            statement,
            valid_from,
            now,
            ep_event_time.as_deref(),
            ep_time_basis.as_deref(),
        );
        tx.execute(
            "INSERT INTO facts_fts(rowid, statement) VALUES (?1, ?2)",
            params![id, fts_text],
        )?;

        let triple_info = Self::index_fact_entities_and_triple_on(
            tx, id, statement, subject, predicate, object, aliases,
        )?;

        let mut final_supersedes = supersedes_fact_id;
        let mut final_status = status.to_string();
        let mut final_valid_until = valid_until.map(ToString::to_string);
        if auto_supersede && status == "active" {
            let (sup, st, vu) = Self::auto_supersede_fact_on(
                tx,
                id,
                layer,
                corpus,
                statement,
                valid_from,
                final_valid_until.as_deref(),
                triple_info,
                final_supersedes,
            )?;
            final_supersedes = sup;
            final_status = st;
            final_valid_until = vu;
        }

        Self::record_audit_on(
            tx,
            "fact_write",
            layer,
            corpus,
            &format!("fact:{id}"),
            &format!("Linked bi-temporal fact to episode:{episode_id}"),
        )?;

        let retention = ebbinghaus_retention(now, 0, layer);
        Ok(Fact {
            id,
            episode_id,
            layer: layer.to_string(),
            corpus: corpus.to_string(),
            statement: statement.to_string(),
            confidence,
            status: final_status,
            citation: format!("episode:{episode_id}#fact:{id}"),
            valid_from: valid_from.to_string(),
            valid_until: final_valid_until,
            ingested_at: now.to_string(),
            supersedes_fact_id: final_supersedes,
            access_count: 0,
            last_accessed_at: now.to_string(),
            retention,
        })
    }

    /// Transactional batch ingest for up to 500 episodes and/or facts.
    /// Validates and runs pre-write secret redaction on EVERY item before writing anything,
    /// commits all writes in a single SQLite transaction, and optionally embeds created records.
    pub fn ingest_batch(
        &self,
        req: &BatchIngestRequest,
        embedder: Option<&Embedder>,
        model: &str,
    ) -> Result<Value> {
        let nested_facts: usize = req.episodes.iter().map(|e| e.facts.len()).sum();
        let total_items = req.episodes.len() + nested_facts + req.facts.len();
        ensure!(
            (1..=MAX_BATCH_INGEST_ITEMS).contains(&total_items),
            "batch must contain 1..={MAX_BATCH_INGEST_ITEMS} items"
        );

        let now = canonical_utc_rfc3339(Utc::now());

        // Pre-validate & run secret redaction on EVERY episode and fact BEFORE starting writes.
        let mut prepared_nested_ts: Vec<Vec<(String, Option<String>)>> =
            Vec::with_capacity(req.episodes.len());
        for ep in &req.episodes {
            validate_label(&ep.layer, "layer")?;
            validate_label(&ep.corpus, "corpus")?;
            ensure!(
                !ep.title.trim().is_empty() && ep.title.chars().count() <= 256,
                "title must be 1..=256 chars"
            );
            ensure!(
                (!ep.content.trim().is_empty()
                    || (ep.producer_id.as_deref() == Some("context_proxy")
                        && ep.chunk_pos.is_some() && !ep.content.is_empty()))
                    && ep.content.chars().count() <= MAX_CONTENT_CHARS,
                "content must be 1..={MAX_CONTENT_CHARS} chars"
            );
            ensure!(
                ep.source.chars().count() <= MAX_LABEL_CHARS,
                "source must be <= {MAX_LABEL_CHARS} chars"
            );
            if let Err(blocked) = redaction::check_secrets(&ep.layer)
                .and_then(|()| redaction::check_secrets(&ep.corpus))
                .and_then(|()| redaction::check_secrets(&ep.title))
                .and_then(|()| redaction::check_secrets(&ep.content))
                .and_then(|()| redaction::check_secrets(&ep.source))
            {
                let safe_layer = if redaction::check_secrets(&ep.layer).is_err() {
                    "[REDACTED]"
                } else {
                    ep.layer.as_str()
                };
                let safe_corpus = if redaction::check_secrets(&ep.corpus).is_err() {
                    "[REDACTED]"
                } else {
                    ep.corpus.as_str()
                };
                let _ = self.record_audit(
                    "redaction_blocked",
                    safe_layer,
                    safe_corpus,
                    "batch:blocked",
                    &format!("Blocked batch episode write by rule {}", blocked.rule),
                );
                return Err(blocked.into());
            }

            let mut fact_ts = Vec::with_capacity(ep.facts.len());
            for f in &ep.facts {
                if let Err(blocked) = Self::check_fact_redaction(
                    &f.statement,
                    f.subject.as_deref(),
                    f.predicate.as_deref(),
                    f.object.as_deref(),
                    &f.aliases,
                ) {
                    let _ = self.record_audit(
                        "redaction_blocked",
                        &ep.layer,
                        &ep.corpus,
                        "batch:blocked",
                        &format!("Blocked batch fact write by rule {}", blocked.rule),
                    );
                    return Err(blocked.into());
                }
                let ts = Self::validate_fact_fields(
                    &f.statement,
                    f.confidence,
                    &f.status,
                    f.subject.as_deref(),
                    f.predicate.as_deref(),
                    f.object.as_deref(),
                    &f.aliases,
                    f.valid_from.as_deref(),
                    f.valid_until.as_deref(),
                    &now,
                )?;
                fact_ts.push(ts);
            }
            prepared_nested_ts.push(fact_ts);
        }

        let mut prepared_top_fact_ts: Vec<(String, Option<String>)> =
            Vec::with_capacity(req.facts.len());
        for f in &req.facts {
            if let Err(blocked) = Self::check_fact_redaction(
                &f.statement,
                f.subject.as_deref(),
                f.predicate.as_deref(),
                f.object.as_deref(),
                &f.aliases,
            ) {
                let _ = self.record_audit(
                    "redaction_blocked",
                    "batch",
                    "batch",
                    &format!("episode:{}", f.episode_id),
                    &format!("Blocked batch fact write by rule {}", blocked.rule),
                );
                return Err(blocked.into());
            }
            let ts = Self::validate_fact_fields(
                &f.statement,
                f.confidence,
                &f.status,
                f.subject.as_deref(),
                f.predicate.as_deref(),
                f.object.as_deref(),
                &f.aliases,
                f.valid_from.as_deref(),
                f.valid_until.as_deref(),
                &now,
            )?;
            prepared_top_fact_ts.push(ts);
        }

        // Single atomic SQLite transaction for all episodes and facts.
        let tx = self.begin_immediate_tx()?;
        let mut created_episodes = Vec::with_capacity(req.episodes.len());
        let mut created_facts = Vec::with_capacity(nested_facts + req.facts.len());

        let mut deduplicated_episodes = 0usize;
        let mut existing_fact_count = 0usize;
        let mut replayed = HashSet::new();
        for (ep_idx, ep_in) in req.episodes.iter().enumerate() {
            let title = ep_in.title.trim();
            // Whitespace at a chunk seam may be part of an indented file or a tool result.
            let content = if ep_in.producer_id.as_deref() == Some("context_proxy")
                && ep_in.chunk_pos.is_some()
            {
                ep_in.content.as_str()
            } else {
                ep_in.content.trim()
            };
            let source = if ep_in.source.trim().is_empty() {
                "api"
            } else {
                ep_in.source.trim()
            };
            let producer_id = ep_in.producer_id.as_deref().map(str::trim).filter(|s| !s.is_empty());
            let event_id = ep_in.event_id.as_deref().map(str::trim).filter(|s| !s.is_empty());
            ensure!(producer_id.is_some() == event_id.is_some()
                && ep_in.event_id.is_some() == event_id.is_some()
                && ep_in.producer_id.is_some() == producer_id.is_some()
                && (event_id.is_some() || (ep_in.revision.is_none() && ep_in.chunk_pos.is_none())),
                "event identity requires a nonblank producer_id and event_id");
            let revision = ep_in.revision.unwrap_or(0);
            let chunk_pos = ep_in.chunk_pos.unwrap_or(0);
            ensure!(revision >= 0 && chunk_pos >= 0, "negative event coordinate");
            let event_time = ep_in
                .event_time
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|ts| validate_timestamp(ts, "event_time"))
                .transpose()?;
            let source_ref = ep_in.source_ref.as_deref().map(str::trim).filter(|s| !s.is_empty());
            let source_time_basis = ep_in
                .source_time_basis
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let role = ep_in.role.as_deref().map(str::trim).filter(|s| !s.is_empty());

            let payload_digest = if let (Some(pid), Some(eid)) = (producer_id, event_id) {
                let tomb: i64 = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM event_tombstones WHERE producer_id = ?1 AND event_id = ?2)",
                    params![pid, eid],
                    |r| r.get(0),
                )?;
                ensure!(
                    tomb == 0,
                    "event_tombstoned: cannot resurrect withdrawn event ({pid}, {eid})"
                );
                let mut h = Sha256::new();
                let canonical = serde_json::to_string(&json!({
                    "layer": ep_in.layer,
                    "corpus": ep_in.corpus,
                    "title": title,
                    "content": content,
                    "source": source,
                    "event_order": ep_in.event_order,
                    "event_time": event_time,
                    "source_ref": source_ref,
                    "source_time_basis": source_time_basis,
                    "role": role,
                    "facts": ep_in.facts,
                }))?;
                h.update(canonical.as_bytes());
                let digest = format!("{:x}", h.finalize());

                if let Some((existing_ep_id, existing_digest)) = tx
                    .query_row(
                        "SELECT episode_id, payload_digest FROM event_identities
                         WHERE producer_id = ?1 AND event_id = ?2 AND revision = ?3 AND chunk_pos = ?4",
                        params![pid, eid, revision, chunk_pos],
                        |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)),
                    )
                    .optional()?
                {
                    ensure!(
                        existing_digest == digest,
                        "event_identity_conflict: differing payload for ({pid}, {eid}, rev={revision}, chunk={chunk_pos})"
                    );
                    let existing_ep: Episode = tx.query_row(
                        "SELECT id, layer, corpus, title, content, source, created_at
                         FROM episodes WHERE id = ?1",
                        params![existing_ep_id],
                        |r| {
                            Ok(Episode {
                                id: r.get(0)?,
                                layer: r.get(1)?,
                                corpus: r.get(2)?,
                                title: r.get(3)?,
                                content: r.get(4)?,
                                source: r.get(5)?,
                                created_at: r.get(6)?,
                            })
                        },
                    )?;
                    let mut existing_f_stmt = tx.prepare(
                        "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                                valid_from, valid_until, ingested_at, supersedes_fact_id,
                                access_count, last_accessed_at
                         FROM facts WHERE episode_id = ?1 ORDER BY id ASC",
                    )?;
                    let existing_facts: Vec<Fact> = existing_f_stmt
                        .query_map(params![existing_ep_id], Self::row_to_fact)?
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    created_episodes.push(existing_ep);
                    replayed.insert(created_episodes.len() - 1);
                    existing_fact_count += existing_facts.len();
                    created_facts.extend(existing_facts);
                    deduplicated_episodes += 1;
                    continue;
                }
                Some(digest)
            } else {
                None
            };

            let effective_sref = source_ref.or_else(|| (!source.is_empty()).then_some(source));
            if let Some(eff_sref) = effective_sref {
                let sref_tomb: i64 = tx.query_row(
                    "SELECT EXISTS(
                         SELECT 1 FROM source_ref_tombstones
                         WHERE source_ref = ?1
                           AND (scope_layer = '' OR scope_layer = ?2)
                           AND (scope_corpus = '' OR scope_corpus = ?3)
                     )",
                    params![eff_sref, ep_in.layer, ep_in.corpus],
                    |r| r.get(0),
                )?;
                ensure!(
                    sref_tomb == 0,
                    "source_ref_tombstoned: cannot resurrect withdrawn source_ref '{eff_sref}'"
                );
            }

            tx.execute(
                "INSERT OR IGNORE INTO layers(name, created_at) VALUES (?1, ?2)",
                params![ep_in.layer, now],
            )?;
            tx.execute(
                "INSERT INTO episodes(layer, corpus, title, content, source, created_at,
                                      producer_id, event_id, revision, chunk_pos, event_order,
                                      event_time, source_ref, source_time_basis, role)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
                params![
                    ep_in.layer,
                    ep_in.corpus,
                    title,
                    content,
                    source,
                    now,
                    producer_id,
                    event_id,
                    ep_in.revision,
                    ep_in.chunk_pos,
                    ep_in.event_order,
                    event_time,
                    source_ref,
                    source_time_basis,
                    role
                ],
            )?;
            let ep_id = tx.last_insert_rowid();
            if let (Some(pid), Some(eid), Some(digest)) = (producer_id, event_id, payload_digest) {
                tx.execute(
                    "INSERT INTO event_identities(producer_id, event_id, revision, chunk_pos, episode_id, payload_digest, created_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                    params![pid, eid, revision, chunk_pos, ep_id, digest, now],
                )?;
            }
            tx.execute(
                "INSERT INTO episodes_fts(rowid, title, content) VALUES (?1, ?2, ?3)",
                params![ep_id, title, content],
            )?;
            Self::record_audit_on(
                &tx,
                "episode_write",
                &ep_in.layer,
                &ep_in.corpus,
                &format!("episode:{ep_id}"),
                &format!("Recorded episode '{title}'"),
            )?;
            let ep = Episode {
                id: ep_id,
                layer: ep_in.layer.clone(),
                corpus: ep_in.corpus.clone(),
                title: title.to_string(),
                content: content.to_string(),
                source: source.to_string(),
                created_at: now.clone(),
            };
            for (f_idx, f_in) in ep_in.facts.iter().enumerate() {
                let (ref vf, ref vu) = prepared_nested_ts[ep_idx][f_idx];
                let fact = Self::insert_fact_on(
                    &tx,
                    ep.id,
                    &ep.layer,
                    &ep.corpus,
                    &f_in.statement,
                    f_in.confidence,
                    &f_in.status,
                    vf,
                    vu.as_deref(),
                    f_in.supersedes_fact_id,
                    f_in.subject.as_deref(),
                    f_in.predicate.as_deref(),
                    f_in.object.as_deref(),
                    &f_in.aliases,
                    f_in.auto_supersede,
                    &now,
                )?;
                created_facts.push(fact);
            }
            created_episodes.push(ep);
        }

        for (f_idx, f_in) in req.facts.iter().enumerate() {
            let (layer, corpus): (String, String) = tx
                .query_row(
                    "SELECT layer, corpus FROM episodes WHERE id = ?1",
                    params![f_in.episode_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .with_context(|| format!("episode {} not found", f_in.episode_id))?;
            let (ref vf, ref vu) = prepared_top_fact_ts[f_idx];
            let fact = Self::insert_fact_on(
                &tx,
                f_in.episode_id,
                &layer,
                &corpus,
                &f_in.statement,
                f_in.confidence,
                &f_in.status,
                vf,
                vu.as_deref(),
                f_in.supersedes_fact_id,
                f_in.subject.as_deref(),
                f_in.predicate.as_deref(),
                f_in.object.as_deref(),
                &f_in.aliases,
                f_in.auto_supersede,
                &now,
            )?;
            created_facts.push(fact);
        }

        Self::record_audit_on(
            &tx,
            "batch_ingest",
            "all",
            "all",
            "batch",
            &format!(
                "Committed batch ingest: {} episodes, {} facts",
                created_episodes.len(),
                created_facts.len()
            ),
        )?;
        tx.commit()?;

        // Optional batch embedding outside the write transaction so network calls
        // never hold SQLite locks, followed by a single bulk SQLite vector transaction.
        let mut vectors_embedded = 0usize;
        let mut vectors_retried = 0usize;
        let mut vectors_pending = 0usize;
        if let Some(emb) = embedder
            && emb.has_endpoints()
            && !model.trim().is_empty()
        {
            let mut expected_dim = self.model_dimension(model);
            let mut record_meta: Vec<(&str, i64)> =
                Vec::with_capacity(created_episodes.len() + created_facts.len());
            let mut owned_texts: Vec<String> =
                Vec::with_capacity(created_episodes.len() + created_facts.len());
            let mut new_sources = HashSet::new();
            for (idx, ep) in created_episodes.iter().enumerate() {
                if replayed.contains(&idx) {
                    continue;
                }
                new_sources.insert(ep.id);
                record_meta.push(("episode", ep.id));
                owned_texts.push(format!("{}\n{}", ep.title, ep.content));
            }
            let mut observed = HashSet::new();
            for fact in &created_facts {
                if !observed.insert(fact.id)
                    || (!new_sources.contains(&fact.episode_id)
                        && !req.facts.iter().any(|f| f.episode_id == fact.episode_id))
                {
                    continue;
                }
                record_meta.push(("fact", fact.id));
                owned_texts.push(fact.statement.clone());
            }
            let text_refs: Vec<&str> = owned_texts.iter().map(String::as_str).collect();
            let (embedded_vecs, retried_recovered) =
                emb.embed_batch_with_retry(&text_refs, expected_dim);
            vectors_retried = retried_recovered;

            let mut to_store: Vec<(&str, i64, Vec<f32>)> = Vec::with_capacity(record_meta.len());
            let mut unembedded: Vec<(&str, i64)> = Vec::new();
            for ((rtype, rid), maybe_vec) in record_meta.into_iter().zip(embedded_vecs) {
                if let Some(vec) = maybe_vec {
                    expected_dim = Some(vec.len());
                    to_store.push((rtype, rid, vec));
                } else {
                    unembedded.push((rtype, rid));
                }
            }
            if !to_store.is_empty() {
                let refs: Vec<(&str, i64, &str, &[f32])> = to_store
                    .iter()
                    .map(|(rt, id, v)| (*rt, *id, model, v.as_slice()))
                    .collect();
                match self.set_vectors_batch(&refs) {
                    Ok(saved) => {
                        vectors_embedded += saved;
                    }
                    Err(err) => {
                        crate::log::error(
                            "memory",
                            format_args!("batch vector store failed, tracking for backfill: {err}"),
                        );
                        for &(rt, id, _, _) in &refs {
                            unembedded.push((rt, id));
                        }
                    }
                }
                vectors_embedded += self
                    .embed_missing_entities(emb, model, 128, expected_dim)
                    .unwrap_or(0);
            }
            if !unembedded.is_empty() {
                vectors_pending = unembedded.len();
                crate::log::error(
                    "memory",
                    format_args!(
                        "batch ingest tracked {} unembedded records for backfill recovery (model={})",
                        vectors_pending,
                        model.trim()
                    ),
                );
                let _ = self.record_pending_embeddings_batch(
                    &unembedded,
                    model,
                    "batch_ingest_none",
                );
            }
        }

        Ok(json!({
            "ok": true,
            "episodes_created": created_episodes.len().saturating_sub(deduplicated_episodes),
            "episodes_deduplicated": deduplicated_episodes,
            "facts_created": created_facts.len().saturating_sub(existing_fact_count),
            "facts_replayed": existing_fact_count,
            "vectors_embedded": vectors_embedded,
            "vectors_retried": vectors_retried,
            "vectors_pending": vectors_pending,
            "episodes": created_episodes,
            "facts": created_facts
        }))
    }
}

pub fn is_redaction_blocked(err: &anyhow::Error) -> Option<&RedactionBlocked> {
    err.downcast_ref::<RedactionBlocked>()
}

pub fn is_version_conflict(err: &anyhow::Error) -> Option<&BlockVersionConflict> {
    err.downcast_ref::<BlockVersionConflict>()
}

/// Default weight given to the normalized Stage-2 cross-encoder score when blending
/// it with the normalized Stage-1 hybrid RRF score (`blend = w * rerank + (1 - w) * rrf`).
pub const DEFAULT_RERANK_BLEND_WEIGHT: f64 = 0.65;

/// Min-max normalizes `scores` into `[0.0, 1.0]`.
///
/// Non-finite inputs are treated as the minimum finite score. When every finite score
/// is equal (including a single candidate) all entries map to `1.0`, so a lone or tied
/// candidate never loses its full Stage weight. An empty slice yields an empty vector.
/// Pure in-memory contradiction detector over active candidate statements using the
/// deterministic triple parser (zero LLM calls, zero DB required).
pub(crate) fn count_conflicting_statement_triples(statements: &[&str]) -> usize {
    if statements.len() < 2 {
        return 0;
    }
    let mut groups: BTreeMap<(String, String), HashSet<String>> = BTreeMap::new();
    for &stmt in statements.iter().take(256) {
        if is_passive_event_statement(stmt) {
            continue;
        }
        if let Some((subj, pred, obj)) = extract_triple_deterministic(stmt, &|_| false) {
            let subj_canon = canonicalize_entity_name(&subj);
            let pred_norm = normalize_predicate(&pred);
            if !subj_canon.is_empty() && is_conflict_diagnostic_predicate(&pred_norm) {
                let obj_cmp = normalize_object_compare(&obj);
                if !obj_cmp.is_empty() {
                    groups
                        .entry((subj_canon, pred_norm))
                        .or_default()
                        .insert(obj_cmp);
                }
            }
        }
    }
    groups.values().filter(|objs| objs.len() >= 2).count()
}

pub fn min_max_normalize(scores: &[f64]) -> Vec<f64> {
    let finite = scores.iter().copied().filter(|s| s.is_finite());
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for s in finite {
        lo = lo.min(s);
        hi = hi.max(s);
    }
    if !lo.is_finite() || !hi.is_finite() {
        return vec![0.0; scores.len()];
    }
    let span = hi - lo;
    scores
        .iter()
        .map(|&s| {
            let v = if s.is_finite() { s } else { lo };
            if span <= f64::EPSILON {
                1.0
            } else {
                ((v - lo) / span).clamp(0.0, 1.0)
            }
        })
        .collect()
}

/// Blends Stage-1 hybrid memory hits with Stage-2 cross-encoder rerank scores.
///
/// Both the Stage-1 `score` (hybrid RRF) of every hit and the raw rerank scores are
/// min-max normalized into `[0.0, 1.0]` independently, then combined as
/// `blended = weight * rerank_norm + (1 - weight) * rrf_norm`. Hits inside the
/// Stage-2 window that the reranker did not return keep `rerank_norm = 0.0`. Hits
/// past `rerank_window` receive a Stage-1-shaped neutral floor scaled below the
/// scored window instead of a hard zero, avoiding a `0.35` blended ceiling cliff.
/// Hits are returned sorted by blended score (ties broken by original Stage-1 rank),
/// annotated with `rerank_score` (raw, only when scored), `rrf_norm`, `rerank_norm`,
/// and `blended_score`.
///
/// This keeps strong Stage-1 evidence (for example the second event of a temporal
/// question) from being buried when the cross-encoder scores it slightly lower, while
/// `weight = 1.0` reproduces pure rerank order and `weight = 0.0` keeps Stage-1 order.
pub fn blend_rerank_scores(
    hits: Vec<Value>,
    ranked: &[crate::rerank::RerankCandidate],
    weight: f64,
    rerank_window: usize,
) -> Vec<Value> {
    if hits.is_empty() {
        return hits;
    }
    let w = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        DEFAULT_RERANK_BLEND_WEIGHT
    };
    let stage1: Vec<f64> = hits
        .iter()
        .map(|h| h.get("score").and_then(Value::as_f64).unwrap_or(f64::NAN))
        .collect();
    let rrf_norm = min_max_normalize(&stage1);

    let mut raw_rerank: Vec<Option<f64>> = vec![None; hits.len()];
    for cand in ranked {
        if cand.index < hits.len() && cand.score.is_finite() && raw_rerank[cand.index].is_none() {
            raw_rerank[cand.index] = Some(cand.score);
        }
    }
    let scored: Vec<f64> = raw_rerank.iter().filter_map(|s| *s).collect();
    let scored_norm = min_max_normalize(&scored);
    let mut rerank_norm = vec![0.0_f64; hits.len()];
    let mut it = scored_norm.into_iter();
    for (i, raw) in raw_rerank.iter().enumerate() {
        if raw.is_some() {
            rerank_norm[i] = it.next().unwrap_or(0.0);
        }
    }

    let scored_min_rerank_norm = rerank_norm
        .iter()
        .enumerate()
        .filter(|(i, _)| *i < rerank_window && raw_rerank[*i].is_some())
        .map(|(_, rn)| *rn)
        .fold(f64::INFINITY, f64::min);
    let below_window_scale = if scored_min_rerank_norm.is_finite() {
        if scored_min_rerank_norm > f64::EPSILON {
            scored_min_rerank_norm * 0.99
        } else {
            ((1.0 - w) / w.max(f64::EPSILON)) * 0.99
        }
    } else {
        (1.0 - w) / w.max(f64::EPSILON)
    };
    for i in rerank_window..hits.len() {
        rerank_norm[i] = (rrf_norm[i] * below_window_scale).clamp(0.0, 1.0);
    }

    let mut blended: Vec<(usize, f64, Value)> = hits
        .into_iter()
        .enumerate()
        .map(|(i, mut h)| {
            let b = w * rerank_norm[i] + (1.0 - w) * rrf_norm[i];
            if let Some(map) = h.as_object_mut() {
                if let Some(raw) = raw_rerank[i] {
                    map.insert("rerank_score".to_string(), json!(raw));
                }
                map.insert("rrf_norm".to_string(), json!(rrf_norm[i]));
                map.insert("rerank_norm".to_string(), json!(rerank_norm[i]));
                map.insert("blended_score".to_string(), json!(b));
            }
            (i, b, h)
        })
        .collect();
    blended.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    blended.into_iter().map(|(_, _, h)| h).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitemporal_supersession_ebbinghaus_and_redaction_work() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        assert_eq!(store.list_layers().unwrap().len(), 5);

        let ep = store
            .add_episode(&NewEpisode {
                layer: "procedural".into(),
                corpus: "ops".into(),
                title: "GPU policy".into(),
                content: "Keep fan floor at 44 percent.".into(),
                source: "test".into(),
            })
            .unwrap();
        let f1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Fan floor is 17 percent.".into(),
                confidence: 0.9,
                status: "active".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                valid_until: None,
                supersedes_fact_id: None,
                ..Default::default()
            })
            .unwrap();
        let f2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Fan floor is 44 percent.".into(),
                confidence: 0.99,
                status: "active".into(),
                valid_from: Some("2026-06-01T00:00:00Z".into()),
                valid_until: None,
                supersedes_fact_id: Some(f1.id),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(f2.retention, 1.0); // procedural exempt from decay

        // Point-in-time query as_of March 2026 returns f1 only
        let past = store
            .list_facts(
                Some("procedural"),
                Some("ops"),
                None,
                Some("2026-03-01T00:00:00Z"),
                10,
            )
            .unwrap();
        assert_eq!(past.len(), 1);
        assert_eq!(past[0].id, f1.id);

        // Point-in-time query as_of July 2026 returns f2 only
        let present = store
            .list_facts(
                Some("procedural"),
                Some("ops"),
                None,
                Some("2026-07-01T00:00:00Z"),
                10,
            )
            .unwrap();
        assert_eq!(present.len(), 1);
        assert_eq!(present[0].id, f2.id);

        // Redaction guard blocks secret
        let bad = store.add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "ops".into(),
            title: "Leaked key".into(),
            content: format!("token={}{}", "sk-", "1234567890abcdefghijklmno"),
            source: "test".into(),
        });
        assert!(is_redaction_blocked(&bad.unwrap_err()).is_some());
    }

    #[test]
    fn recall_exceeds_old_200_record_cap() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let ep = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "scale".into(),
                title: "Large corpus".into(),
                content: "Container episode for scale verification.".into(),
                source: "test".into(),
            })
            .unwrap();

        // Insert needle as the very first fact, then 650 newer filler facts.
        let needle = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Quantum calibration token ZX-9941-OMEGA is verified.".into(),
                ..Default::default()
            })
            .unwrap();
        for i in 0..650 {
            store
                .add_fact(&NewFact {
                    episode_id: ep.id,
                    statement: format!("Routine telemetry heartbeat sample number {i} recorded."),
                    ..Default::default()
                })
                .unwrap();
        }

        let hits = store
            .search_records("ZX-9941-OMEGA", Some("semantic"), Some("scale"), None, 10)
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0]["record_type"], "fact");
        assert_eq!(hits[0]["id"].as_i64().unwrap(), needle.id);
        assert_eq!(hits[0]["retrieval_mode"], "lexical");
    }

    #[test]
    fn corpus_local_bm25_is_invariant_to_foreign_ingestion() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let add = |corpus: &str, layer: &str, body: &str| {
            let ep = store.add_episode(&NewEpisode {
                layer: layer.into(),
                corpus: corpus.into(),
                title: "log".into(),
                content: body.into(),
                source: "test".into(),
            }).unwrap();
            store.add_fact(&NewFact {
                episode_id: ep.id,
                statement: body.into(),
                ..Default::default()
            }).unwrap();
        };
        // Use procedural records and disable touches so even the final RRF
        // scores can be compared exactly, without time or access decay.
        let search = |layer: Option<&str>, corpus: Option<&str>| {
            store.search_records_hybrid_with_options(
                "amber cobalt", None, layer, corpus, None, 100,
                HybridSearchOptions { touch_on_search: false, ..Default::default() },
            ).unwrap().hits
        };
        let layer = Some("procedural");
        for body in ["cobalt one", "cobalt two", "amber three", "plain four", "plain five", "plain six"] {
            add("A", "procedural", body);
        }
        let before = search(layer, Some("A"));
        assert_eq!(before.len(), 6);
        assert_eq!(before, search(None, Some("A")));
        assert_eq!(before, search(layer, None));
        for kind in ["fact", "episode"] {
            let first = before.iter().find(|hit| hit["record_type"] == kind).unwrap();
            assert_eq!(first["excerpt"], "amber three");
        }

        for i in 0..300 {
            add("B", "procedural", &format!("amber {} {i}", "padding ".repeat(i % 30)));
        }
        // The unscoped control reverses the relative rarity of the two terms.
        assert_eq!(search(layer, None)[0]["excerpt"], "cobalt one");
        assert_eq!(before, search(layer, Some("A")));
        assert_eq!(before, search(None, Some("A")));
        for i in 0..8 {
            add("A", "semantic", &format!("amber other {i}"));
        }
        assert_eq!(search(None, Some("A"))[0]["excerpt"], "cobalt one");
        assert_eq!(before, search(layer, Some("A")));
        add("A", "procedural", "cobalt new");
        assert_eq!(search(layer, Some("A")).len(), 8);
    }

    #[test]
    fn fts5_bm25_and_vector_rrf_hybrid_search_preserves_exact_ids_and_semantics() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let ep = store
            .add_episode(&NewEpisode {
                layer: "knowledge_base".into(),
                corpus: "eng".into(),
                title: "Cluster notes".into(),
                content: "Deployment metadata.".into(),
                source: "test".into(),
            })
            .unwrap();

        let exact_id_fact = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Error code ERR_7F4A_9921 maps to disk timeout.".into(),
                ..Default::default()
            })
            .unwrap();
        let semantic_fact = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Thermal throttling occurs above 83C on blower GPUs.".into(),
                ..Default::default()
            })
            .unwrap();
        let both_fact = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Storage nvme_err_42 requires firmware reset.".into(),
                ..Default::default()
            })
            .unwrap();

        // Set orthogonal/near-zero cosine on exact_id_fact to prove zero hard cosine cutoff!
        store
            .set_vector("fact", exact_id_fact.id, "test-embed", &[0.0, 1.0, 0.0])
            .unwrap();
        store
            .set_vector("fact", semantic_fact.id, "test-embed", &[0.99, 0.05, 0.0])
            .unwrap();
        store
            .set_vector("fact", both_fact.id, "test-embed", &[0.95, 0.30, 0.0])
            .unwrap();

        // Pure semantic vector recall (zero lexical overlap with "overheating graphics card")
        let sem_hits = store
            .search_records_hybrid(
                "overheating graphics card",
                Some(&[1.0, 0.0, 0.0]),
                Some("knowledge_base"),
                Some("eng"),
                None,
                5,
            )
            .unwrap();
        assert!(!sem_hits.is_empty());
        assert_eq!(sem_hits[0]["id"].as_i64().unwrap(), semantic_fact.id);
        assert_eq!(sem_hits[0]["retrieval_mode"], "hybrid");

        // Exact ID recall survives even when vector similarity is 0.0!
        let id_hits = store
            .search_records_hybrid(
                "ERR_7F4A_9921",
                Some(&[1.0, 0.0, 0.0]),
                Some("knowledge_base"),
                Some("eng"),
                None,
                5,
            )
            .unwrap();
        let ids: Vec<i64> = id_hits
            .iter()
            .filter_map(|v| v["id"].as_i64())
            .collect();
        assert!(ids.contains(&exact_id_fact.id));
        assert_eq!(id_hits[0]["retrieval_mode"], "hybrid");
    }

    #[test]
    fn entity_canonicalization_and_multi_hop_memory_ppr_recall() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();

        // Separate episodes so facts ONLY connect through shared entities!
        let ep1 = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "infra".into(),
                title: "Routing topology".into(),
                content: "Hop one note.".into(),
                source: "test".into(),
            })
            .unwrap();
        let ep2 = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "infra".into(),
                title: "Hardware map".into(),
                content: "Hop two note.".into(),
                source: "test".into(),
            })
            .unwrap();
        let ep3 = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "infra".into(),
                title: "Driver baseline".into(),
                content: "Hop three note.".into(),
                source: "test".into(),
            })
            .unwrap();

        let f1 = store
            .add_fact(&NewFact {
                episode_id: ep1.id,
                statement: "Atlas deploys to Warp host.".into(),
                ..Default::default()
            })
            .unwrap();
        let f2 = store
            .add_fact(&NewFact {
                episode_id: ep2.id,
                statement: "Warp node runs RTX 2070.".into(),
                ..Default::default()
            })
            .unwrap();
        let f3 = store
            .add_fact(&NewFact {
                episode_id: ep3.id,
                statement: "RTX 2070 driver is 595.99.02.".into(),
                ..Default::default()
            })
            .unwrap();

        // Query only mentions "Atlas"; zero lexical overlap with f2 ("Warp node runs RTX 2070")
        // or f3 ("RTX 2070 driver is 595.99.02"). Entity canonicalization merges "Warp host"
        // and "Warp node" -> "warp", letting PPR walk f1 -> entity:warp -> f2 -> entity:rtx 2070 -> f3!
        let hits = store
            .search_records_hybrid("Atlas", None, Some("semantic"), Some("infra"), None, 10)
            .unwrap();
        assert_eq!(hits[0]["id"].as_i64().unwrap(), f1.id);
        assert_eq!(hits[0]["graph_expanded"], false);

        let f2_hit = hits
            .iter()
            .find(|h| h["id"].as_i64() == Some(f2.id))
            .expect("2-hop entity-connected fact f2 must be recalled via PPR");
        assert_eq!(f2_hit["graph_expanded"], true);
        assert!(f2_hit["hop_distance"].as_u64().unwrap() >= 2);

        let f3_hit = hits
            .iter()
            .find(|h| h["id"].as_i64() == Some(f3.id))
            .expect("multi-hop entity-connected fact f3 must be recalled via PPR");
        assert_eq!(f3_hit["graph_expanded"], true);
        assert!(f3_hit["hop_distance"].as_u64().unwrap() >= 4);

        // Verify graph_snapshot includes entity nodes and mentions/triple edges.
        let snap = store.graph_snapshot(Some("semantic"), Some("infra")).unwrap();
        let nodes = snap["nodes"].as_array().unwrap();
        let edges = snap["edges"].as_array().unwrap();
        assert!(nodes.iter().any(|n| n["kind"] == "entity" && n["canonical_name"] == "warp"));
        assert!(edges.iter().any(|e| e["kind"] == "mentions"));
        assert!(edges.iter().any(|e| e["kind"] == "triple"));
    }

    #[test]
    fn contradiction_detection_auto_supersede_consolidate_and_as_of_history() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let ep = store
            .add_episode(&NewEpisode {
                layer: "procedural".into(),
                corpus: "fleet".into(),
                title: "Power tuning".into(),
                content: "Power limit adjustments.".into(),
                source: "test".into(),
            })
            .unwrap();

        // Test 1: auto_supersede on write with alias canonicalization ("Warp" vs "Warp host")
        let f1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Warp power limit is 125W.".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let f2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Warp host power limit is 140W.".into(),
                valid_from: Some("2026-06-01T00:00:00Z".into()),
                auto_supersede: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(f2.supersedes_fact_id, Some(f1.id));

        // as_of preserves non-destructive history
        let march = store
            .search_records(
                "Warp power limit",
                Some("procedural"),
                Some("fleet"),
                Some("2026-03-01T00:00:00Z"),
                10,
            )
            .unwrap();
        let march_fact_ids: Vec<i64> = march
            .iter()
            .filter(|h| h["record_type"] == "fact")
            .filter_map(|h| h["id"].as_i64())
            .collect();
        assert_eq!(march_fact_ids, vec![f1.id]);

        let july = store
            .search_records(
                "Warp power limit",
                Some("procedural"),
                Some("fleet"),
                Some("2026-07-01T00:00:00Z"),
                10,
            )
            .unwrap();
        let july_fact_ids: Vec<i64> = july
            .iter()
            .filter(|h| h["record_type"] == "fact")
            .filter_map(|h| h["id"].as_i64())
            .collect();
        assert_eq!(july_fact_ids, vec![f2.id]);

        // Test 2: batch consolidate dry-run + apply on conflicting Echo facts
        let e1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Echo: fan_floor = 30%".into(),
                valid_from: Some("2026-02-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let e2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Echo: fan_floor = 44%".into(),
                valid_from: Some("2026-05-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();

        let dry = store
            .consolidate(Some("procedural"), Some("fleet"), false)
            .unwrap();
        assert_eq!(dry["applied"], false);
        assert_eq!(dry["conflicts_detected"], 1);
        assert_eq!(dry["supersessions_applied"], 0);
        assert_eq!(dry["conflicts"][0]["older_fact_id"], e1.id);
        assert_eq!(dry["conflicts"][0]["newer_fact_id"], e2.id);

        let applied = store
            .consolidate(Some("procedural"), Some("fleet"), true)
            .unwrap();
        assert_eq!(applied["applied"], true);
        assert_eq!(applied["conflicts_detected"], 1);
        assert_eq!(applied["supersessions_applied"], 1);

        // Subsequent dry-run sees zero remaining active conflicts
        let after = store
            .consolidate(Some("procedural"), Some("fleet"), false)
            .unwrap();
        assert_eq!(after["conflicts_detected"], 0);

        // Audit log contains consolidation_supersede entries
        let audit = store.folio_entries(50).unwrap();
        assert!(audit.iter().any(|a| a.action == "consolidation_supersede"));
    }

    #[test]
    fn fts5_special_character_queries_never_error() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let ep = store
            .add_episode(&NewEpisode {
                layer: "agent_memory".into(),
                corpus: "default".into(),
                title: "CLI flags and UUIDs".into(),
                content: "Run with --max-tokens=512 and id 550e8400-e29b-41d4-a716-446655440000.".into(),
                source: "test".into(),
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Job UUID 550e8400-e29b-41d4-a716-446655440000 uses --max-tokens=512.".into(),
                ..Default::default()
            })
            .unwrap();

        let tricky_queries = [
            "550e8400-e29b-41d4-a716-446655440000",
            "--max-tokens=512",
            "AND OR NOT NEAR (\"unterminated",
            "title:injected* ^foo {bar} +baz -qux",
            "*** ??? !!! --- ...",
            "\"\"\" '' :: ;; () [] {}",
        ];
        for q in tricky_queries {
            let res = store.search_records(q, None, None, None, 10);
            assert!(res.is_ok(), "query failed: {q}");
        }
        let uuid_hits = store
            .search_records("550e8400-e29b-41d4-a716-446655440000", None, None, None, 5)
            .unwrap();
        assert!(!uuid_hits.is_empty());
        let flag_hits = store
            .search_records("--max-tokens=512", None, None, None, 5)
            .unwrap();
        assert!(!flag_hits.is_empty());
    }

    #[test]
    fn legacy_database_auto_backfills_fts5_and_entity_graph_on_open() {
        let tmp = tempfile::tempdir().unwrap();
        let db_path = MemoryStore::db_path(tmp.path());
        // Simulate a legacy DB created before FTS5 and entity graph tables existed.
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE layers (name TEXT PRIMARY KEY, created_at TEXT NOT NULL);
                 CREATE TABLE episodes (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     layer TEXT NOT NULL,
                     corpus TEXT NOT NULL,
                     title TEXT NOT NULL,
                     content TEXT NOT NULL,
                     source TEXT NOT NULL,
                     created_at TEXT NOT NULL
                 );
                 CREATE TABLE facts (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     episode_id INTEGER NOT NULL,
                     layer TEXT NOT NULL,
                     corpus TEXT NOT NULL,
                     statement TEXT NOT NULL,
                     confidence REAL NOT NULL,
                     status TEXT NOT NULL,
                     valid_from TEXT NOT NULL,
                     valid_until TEXT,
                     ingested_at TEXT NOT NULL,
                     supersedes_fact_id INTEGER,
                     access_count INTEGER NOT NULL DEFAULT 0,
                     last_accessed_at TEXT NOT NULL
                 );
                 CREATE TABLE folio_audit (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     ts TEXT NOT NULL,
                     action TEXT NOT NULL,
                     layer TEXT NOT NULL,
                     corpus TEXT NOT NULL,
                     entity_id TEXT NOT NULL,
                     summary TEXT NOT NULL
                 );
                 INSERT INTO layers(name, created_at) VALUES ('semantic', '2026-01-01T00:00:00Z');
                 INSERT INTO episodes(id, layer, corpus, title, content, source, created_at)
                 VALUES (1, 'semantic', 'legacy', 'Legacy note', 'Migrated episode content.', 'api', '2026-01-01T00:00:00Z');
                 INSERT INTO facts(id, episode_id, layer, corpus, statement, confidence, status, valid_from, valid_until, ingested_at, supersedes_fact_id, access_count, last_accessed_at)
                 VALUES (1, 1, 'semantic', 'legacy', 'Beacon port is 5900.', 0.95, 'active', '2026-01-01T00:00:00Z', NULL, '2026-01-01T00:00:00Z', NULL, 0, '2026-01-01T00:00:00Z');",
            )
            .unwrap();
        }

        let store = MemoryStore::open(tmp.path()).unwrap();
        let hits = store
            .search_records("Beacon 5900", Some("semantic"), Some("legacy"), None, 5)
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0]["id"].as_i64().unwrap(), 1);
        let snap = store.graph_snapshot(Some("semantic"), Some("legacy")).unwrap();
        assert!(
            snap["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|n| n["kind"] == "entity" && n["canonical_name"] == "beacon")
        );
    }

    #[test]
    fn three_horizon_consolidate_chaining_preserves_each_as_of_window() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let ep = store
            .add_episode(&NewEpisode {
                layer: "procedural".into(),
                corpus: "horizons".into(),
                title: "Power schedule".into(),
                content: "Three sequential policy updates.".into(),
                source: "test".into(),
            })
            .unwrap();

        let t1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Warp power limit is 100W.".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let t2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Warp power limit is 125W.".into(),
                valid_from: Some("2026-04-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let t3 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Warp power limit is 140W.".into(),
                valid_from: Some("2026-07-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();

        let report = store
            .consolidate(Some("procedural"), Some("horizons"), true)
            .unwrap();
        assert_eq!(report["conflicts_detected"], 2);
        assert_eq!(report["supersessions_applied"], 2);

        // Each horizon must return ONLY the single valid fact for that point in time.
        let h1 = store
            .list_facts(
                Some("procedural"),
                Some("horizons"),
                None,
                Some("2026-02-15T00:00:00Z"),
                10,
            )
            .unwrap();
        assert_eq!(h1.len(), 1);
        assert_eq!(h1[0].id, t1.id);
        assert_eq!(h1[0].valid_until.as_deref(), Some("2026-04-01T00:00:00.000000000Z"));

        let h2 = store
            .list_facts(
                Some("procedural"),
                Some("horizons"),
                None,
                Some("2026-05-15T00:00:00Z"),
                10,
            )
            .unwrap();
        assert_eq!(h2.len(), 1);
        assert_eq!(h2[0].id, t2.id);
        assert_eq!(h2[0].supersedes_fact_id, Some(t1.id));
        assert_eq!(h2[0].valid_until.as_deref(), Some("2026-07-01T00:00:00.000000000Z"));

        let h3 = store
            .list_facts(
                Some("procedural"),
                Some("horizons"),
                None,
                Some("2026-08-15T00:00:00Z"),
                10,
            )
            .unwrap();
        assert_eq!(h3.len(), 1);
        assert_eq!(h3[0].id, t3.id);
        assert_eq!(h3[0].supersedes_fact_id, Some(t2.id));
        assert_eq!(h3[0].valid_until, None);
    }

    #[test]
    fn security_validations_reject_bad_timestamps_secret_labels_and_cross_corpus_supersede() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();

        let ep_a = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "corpus_a".into(),
                title: "Corpus A".into(),
                content: "Alpha episode.".into(),
                source: "test".into(),
            })
            .unwrap();
        let ep_b = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "corpus_b".into(),
                title: "Corpus B".into(),
                content: "Beta episode.".into(),
                source: "test".into(),
            })
            .unwrap();

        // 1. Invalid or secret valid_from / valid_until / as_of rejected
        let fake_secret = format!("{}{}", "sk-", "1234567890abcdefghijklmno");
        assert!(
            store
                .add_fact(&NewFact {
                    episode_id: ep_a.id,
                    statement: "Normal statement.".into(),
                    valid_from: Some(fake_secret.clone()),
                    ..Default::default()
                })
                .is_err()
        );
        assert!(
            store
                .add_fact(&NewFact {
                    episode_id: ep_a.id,
                    statement: "Normal statement.".into(),
                    valid_until: Some("zzzz-not-a-date".into()),
                    ..Default::default()
                })
                .is_err()
        );
        assert!(
            store
                .list_facts(Some("semantic"), Some("corpus_a"), None, Some("not-rfc3339"), 10)
                .is_err()
        );
        assert!(
            store
                .search_records_hybrid("Alpha", None, None, None, Some("bad-as-of"), 5)
                .is_err()
        );

        // 2. Secret tokens placed in layer or corpus rejected by pre-write redaction
        let bad_layer = store.add_episode(&NewEpisode {
            layer: fake_secret.clone(),
            corpus: "ops".into(),
            title: "Safe title".into(),
            content: "Safe content.".into(),
            source: "test".into(),
        });
        assert!(is_redaction_blocked(&bad_layer.unwrap_err()).is_some());

        let bad_corpus = store.add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: format!("{}{}", "ghp_", "1234567890abcdefghijklmnopqrstuvwxyz"),
            title: "Safe title".into(),
            content: "Safe content.".into(),
            source: "test".into(),
        });
        assert!(is_redaction_blocked(&bad_corpus.unwrap_err()).is_some());

        // 3. Cross-corpus supersedes_fact_id rejected and target remains active
        let f_a = store
            .add_fact(&NewFact {
                episode_id: ep_a.id,
                statement: "Service A port is 8080.".into(),
                ..Default::default()
            })
            .unwrap();
        let cross = store.add_fact(&NewFact {
            episode_id: ep_b.id,
            statement: "Service B tries to supersede corpus A.".into(),
            supersedes_fact_id: Some(f_a.id),
            ..Default::default()
        });
        assert!(cross.is_err());

        let still_active = store
            .list_facts(Some("semantic"), Some("corpus_a"), None, None, 10)
            .unwrap();
        assert_eq!(still_active.len(), 1);
        assert_eq!(still_active[0].status, "active");
        assert_eq!(still_active[0].valid_until, None);
    }

    #[test]
    fn user_version_migration_gate_skips_rebackfill_on_reopen() {
        let tmp = tempfile::tempdir().unwrap();
        {
            let store = MemoryStore::open(tmp.path()).unwrap();
            let ver: i64 = store
                .conn
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap();
            assert_eq!(ver, MEMORY_SCHEMA_VERSION);

            let ep = store
                .add_episode(&NewEpisode {
                    layer: "episodic".into(),
                    corpus: "bench".into(),
                    title: "Prose".into(),
                    content: "Unstructured note.".into(),
                    source: "test".into(),
                })
                .unwrap();
            // Add a fact, then clear fact_entities to simulate facts that yield zero entities.
            store
                .add_fact(&NewFact {
                    episode_id: ep.id,
                    statement: "Warp power limit is 125W.".into(),
                    ..Default::default()
                })
                .unwrap();
            store.conn.execute("DELETE FROM fact_entities", []).unwrap();
        }

        // Re-opening at user_version == 2 must skip legacy backfill (fact_entities stays 0).
        let reopened = MemoryStore::open(tmp.path()).unwrap();
        let fe_count: i64 = reopened
            .conn
            .query_row("SELECT COUNT(*) FROM fact_entities", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fe_count, 0);
    }

    #[test]
    fn mixed_timezone_timestamps_normalize_to_utc_for_as_of_and_supersession() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let ep_tz = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "tz-test".into(),
                title: "Timezone ordering".into(),
                content: "Check offset normalization.".into(),
                source: "test".into(),
            })
            .unwrap();
        let f_tz1 = store
            .add_fact(&NewFact {
                episode_id: ep_tz.id,
                statement: "Cluster mode is active-passive.".into(),
                subject: Some("Cluster".into()),
                predicate: Some("mode".into()),
                object: Some("active-passive".into()),
                valid_from: Some("2026-06-01T02:00:00+05:00".into()),
                ..Default::default()
            })
            .unwrap();
        let f_tz2 = store
            .add_fact(&NewFact {
                episode_id: ep_tz.id,
                statement: "Cluster mode is active-active.".into(),
                subject: Some("Cluster".into()),
                predicate: Some("mode".into()),
                object: Some("active-active".into()),
                valid_from: Some("2026-05-31T22:00:00Z".into()),
                auto_supersede: true,
                ..Default::default()
            })
            .unwrap();
        assert!(f_tz1.valid_from.ends_with('Z'));
        let at_2130 = store
            .list_facts(Some("semantic"), Some("tz-test"), None, Some("2026-05-31T21:30:00Z"), 10)
            .unwrap();
        assert_eq!(at_2130.len(), 1);
        assert_eq!(at_2130[0].id, f_tz1.id);
        // Mixed-offset as_of queries (2026-06-01T02:30:00+05:00 == 2026-05-31T21:30:00Z)
        let at_2130_offset = store
            .list_facts(Some("semantic"), Some("tz-test"), None, Some("2026-06-01T02:30:00+05:00"), 10)
            .unwrap();
        assert_eq!(at_2130_offset.len(), 1);
        assert_eq!(at_2130_offset[0].id, f_tz1.id);

        let search_2130_offset = store
            .search_records_hybrid(
                "Cluster mode",
                None,
                Some("semantic"),
                Some("tz-test"),
                Some("2026-06-01T02:30:00+05:00"),
                10,
            )
            .unwrap();
        let fact_hits_early: Vec<i64> = search_2130_offset
            .iter()
            .filter(|h| h["record_type"] == "fact")
            .map(|h| h["id"].as_i64().unwrap())
            .collect();
        assert_eq!(fact_hits_early, vec![f_tz1.id]);

        let at_2230 = store
            .list_facts(Some("semantic"), Some("tz-test"), None, Some("2026-06-01T03:30:00+05:00"), 10)
            .unwrap();
        assert_eq!(at_2230.len(), 1);
        assert_eq!(at_2230[0].id, f_tz2.id);

        // Legacy v2 database rows with non-canonical offsets normalize on schema v3 migration.
        drop(store);
        {
            let db_path = tmp.path().join("memory_layers.sqlite");
            let conn = Connection::open(&db_path).unwrap();
            conn.execute(
                "UPDATE facts SET valid_from = '2026-06-01T02:00:00+05:00' WHERE id = ?1",
                params![f_tz1.id],
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 2_i64).unwrap();
        }
        let reopened = MemoryStore::open(tmp.path()).unwrap();
        let migrated = reopened
            .list_facts(Some("semantic"), Some("tz-test"), None, Some("2026-05-31T21:30:00Z"), 10)
            .unwrap();
        assert_eq!(migrated.len(), 1);
        assert_eq!(migrated[0].id, f_tz1.id);
        assert_eq!(migrated[0].valid_from, "2026-05-31T21:00:00.000000000Z");
    }

    #[test]
    fn hipporag2_dense_and_offline_entity_synonymy_enables_2hop_ppr_recall() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();

        // Separate episodes so facts ONLY connect through entity_synonym_edges.
        let ep1 = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "syn".into(),
                title: "Codename registry".into(),
                content: "First independent note.".into(),
                source: "test".into(),
            })
            .unwrap();
        let ep2 = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "syn".into(),
                title: "Deployment log".into(),
                content: "Second independent note.".into(),
                source: "test".into(),
            })
            .unwrap();

        // Vector-based synonymy: completely distinct lexical names ("Kestrel" vs "Falcon").
        let f_a = store
            .add_fact(&NewFact {
                episode_id: ep1.id,
                statement: "Kestrel handles ingress routing.".into(),
                subject: Some("Kestrel".into()),
                predicate: Some("role".into()),
                object: Some("ingress routing".into()),
                ..Default::default()
            })
            .unwrap();
        let f_b = store
            .add_fact(&NewFact {
                episode_id: ep2.id,
                statement: "Falcon terminates TLS on port 443.".into(),
                subject: Some("Falcon".into()),
                predicate: Some("tls_port".into()),
                object: Some("443".into()),
                ..Default::default()
            })
            .unwrap();

        let kestrel_id: i64 = store
            .conn
            .query_row(
                "SELECT id FROM entities WHERE canonical_name = 'kestrel'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let falcon_id: i64 = store
            .conn
            .query_row(
                "SELECT id FROM entities WHERE canonical_name = 'falcon'",
                [],
                |r| r.get(0),
            )
            .unwrap();

        store
            .set_entity_vector(kestrel_id, "test-embed", &[0.99, 0.14, 0.0])
            .unwrap();
        store
            .set_entity_vector(falcon_id, "test-embed", &[0.98, 0.19, 0.0])
            .unwrap();

        let linked = store.link_entity_synonyms(0.78, 500).unwrap();
        assert!(linked >= 1);

        // Query mentions only Kestrel; zero lexical overlap with Falcon.
        // PPR traverses f_a -> entity:kestrel -> entity:falcon -> f_b!
        let hits = store
            .search_records("Kestrel", Some("semantic"), Some("syn"), None, 10)
            .unwrap();
        assert_eq!(hits[0]["id"].as_i64().unwrap(), f_a.id);
        let f_b_hit = hits
            .iter()
            .find(|h| h["id"].as_i64() == Some(f_b.id))
            .expect("2-hop dense synonym fact f_b must be recalled via PPR");
        assert_eq!(f_b_hit["graph_expanded"], true);

        // Offline zero-LLM deterministic synonymy: acronym ("GPU" <-> "Graphics Processing Unit").
        let ep3 = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "offline_syn".into(),
                title: "Hardware A".into(),
                content: "Alpha.".into(),
                source: "test".into(),
            })
            .unwrap();
        let ep4 = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "offline_syn".into(),
                title: "Hardware B".into(),
                content: "Beta.".into(),
                source: "test".into(),
            })
            .unwrap();
        let f_gpu = store
            .add_fact(&NewFact {
                episode_id: ep3.id,
                statement: "GPU runs quantized models.".into(),
                subject: Some("GPU".into()),
                predicate: Some("workload".into()),
                object: Some("quantized models".into()),
                ..Default::default()
            })
            .unwrap();
        let f_full = store
            .add_fact(&NewFact {
                episode_id: ep4.id,
                statement: "Graphics Processing Unit uses 130W cap.".into(),
                subject: Some("Graphics Processing Unit".into()),
                predicate: Some("power_cap".into()),
                object: Some("130W".into()),
                ..Default::default()
            })
            .unwrap();

        let linked_offline = store.link_entity_synonyms(0.78, 500).unwrap();
        assert!(linked_offline >= 1);

        let offline_hits = store
            .search_records("GPU", Some("semantic"), Some("offline_syn"), None, 10)
            .unwrap();
        assert_eq!(offline_hits[0]["id"].as_i64().unwrap(), f_gpu.id);
        assert!(
            offline_hits
                .iter()
                .any(|h| h["id"].as_i64() == Some(f_full.id) && h["graph_expanded"] == true),
            "offline acronym synonym fact must be recalled via PPR"
        );

        // graph_snapshot surfaces synonym edges too.
        let snap = store.graph_snapshot(Some("semantic"), Some("syn")).unwrap();
        assert!(
            snap["edges"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["kind"] == "synonym")
        );
    }

    #[test]
    fn core_memory_blocks_enforce_concurrency_bounds_and_redaction() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();

        let v1 = store
            .set_memory_block(&UpsertMemoryBlock {
                namespace: "agent_alpha".into(),
                block_key: "persona".into(),
                content: "Concise systems engineer.".into(),
                max_chars: Some(256),
                expected_version: Some(0),
            })
            .unwrap();
        assert_eq!(v1.version, 1);

        let v2 = store
            .set_memory_block(&UpsertMemoryBlock {
                namespace: "agent_alpha".into(),
                block_key: "persona".into(),
                content: "Concise distributed systems engineer.".into(),
                max_chars: Some(256),
                expected_version: Some(1),
            })
            .unwrap();
        assert_eq!(v2.version, 2);

        // Stale expected_version fails with BlockVersionConflict
        let err = store
            .set_memory_block(&UpsertMemoryBlock {
                namespace: "agent_alpha".into(),
                block_key: "persona".into(),
                content: "Stale update.".into(),
                max_chars: None,
                expected_version: Some(1),
            })
            .unwrap_err();
        let conflict = is_version_conflict(&err).expect("expected BlockVersionConflict");
        assert_eq!(conflict.expected_version, 1);
        assert_eq!(conflict.actual_version, 2);

        // Exceeding max_chars rejected
        assert!(
            store
                .set_memory_block(&UpsertMemoryBlock {
                    namespace: "agent_alpha".into(),
                    block_key: "tiny".into(),
                    content: "0123456789".into(),
                    max_chars: Some(5),
                    expected_version: None,
                })
                .is_err()
        );

        // Secret blocked by redaction
        let fake_secret = format!("{}{}", "sk-", "1234567890abcdefghijklmnop");
        let blocked = store
            .set_memory_block(&UpsertMemoryBlock {
                namespace: "agent_alpha".into(),
                block_key: "secrets".into(),
                content: format!("token={fake_secret}"),
                max_chars: None,
                expected_version: None,
            })
            .unwrap_err();
        assert!(is_redaction_blocked(&blocked).is_some());
        assert!(
            store
                .get_memory_block("agent_alpha", "secrets")
                .unwrap()
                .is_none()
        );

        let audit = store.folio_entries(20).unwrap();
        assert!(audit.iter().any(|a| a.action == "block_write"));
        assert!(audit.iter().any(|a| a.action == "redaction_blocked"));
    }

    #[test]
    fn transactional_batch_ingest_commits_atomically_and_rolls_back_on_secret() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();

        let good_batch = BatchIngestRequest {
            episodes: vec![BatchEpisodeInput {
                layer: "semantic".into(),
                corpus: "batch_ok".into(),
                title: "Batch Ep 1".into(),
                content: "Batch content one.".into(),
                source: "test".into(),
                facts: vec![
                    BatchFactInput {
                        statement: "Alpha port is 5820.".into(),
                        confidence: 0.95,
                        status: "active".into(),
                        valid_from: None,
                        valid_until: None,
                        supersedes_fact_id: None,
                        subject: None,
                        predicate: None,
                        object: None,
                        aliases: Vec::new(),
                        auto_supersede: false,
                    },
                    BatchFactInput {
                        statement: "Beta port is 5900.".into(),
                        confidence: 0.92,
                        status: "active".into(),
                        valid_from: None,
                        valid_until: None,
                        supersedes_fact_id: None,
                        subject: None,
                        predicate: None,
                        object: None,
                        aliases: Vec::new(),
                        auto_supersede: false,
                    },
                ],
                            ..Default::default()
            }],
            facts: Vec::new(),
        };
        let res = store.ingest_batch(&good_batch, None, "test-model").unwrap();
        assert_eq!(res["episodes_created"], 1);
        assert_eq!(res["facts_created"], 2);

        // Batch containing a secret in item #2 must fail atomically with 0 items written!
        let fake_gh = format!("{}{}", "ghp_", "1234567890abcdefghijklmnop");
        let poisoned = BatchIngestRequest {
            episodes: vec![BatchEpisodeInput {
                layer: "semantic".into(),
                corpus: "batch_poison".into(),
                title: "Clean first episode".into(),
                content: "Clean content.".into(),
                source: "test".into(),
                facts: vec![BatchFactInput {
                    statement: format!("Leaked {fake_gh}"),
                    confidence: 0.9,
                    status: "active".into(),
                    valid_from: None,
                    valid_until: None,
                    supersedes_fact_id: None,
                    subject: None,
                    predicate: None,
                    object: None,
                    aliases: Vec::new(),
                    auto_supersede: false,
                }],
                            ..Default::default()
            }],
            facts: Vec::new(),
        };
        let err = store.ingest_batch(&poisoned, None, "test-model").unwrap_err();
        assert!(is_redaction_blocked(&err).is_some());
        assert!(
            store
                .list_episodes(Some("semantic"), Some("batch_poison"), 10)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn sleep_consolidate_supersedes_near_duplicates_without_llm() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let cfg = Config {
            state_root: tmp.path().to_path_buf(),
            ..Config::default()
        };

        let ep = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "dedup".into(),
                title: "Redundant notes".into(),
                content: "Duplicate facts test.".into(),
                source: "test".into(),
            })
            .unwrap();
        let f1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Beacon listens on loopback port 5900.".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let f2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Beacon admin API binds to 127.0.0.1:5900.".into(),
                valid_from: Some("2026-02-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        store.set_vector("fact", f1.id, "test", &[1.0, 0.01, 0.0]).unwrap();
        store.set_vector("fact", f2.id, "test", &[1.0, 0.02, 0.0]).unwrap();

        let dry = store
            .sleep_consolidate(&cfg, None, Some("semantic"), Some("dedup"), false)
            .unwrap();
        assert_eq!(dry["near_duplicates_detected"], 1);
        assert_eq!(dry["near_duplicates_superseded"], 0);
        assert_eq!(dry["llm_used"], false);

        let applied = store
            .sleep_consolidate(&cfg, None, Some("semantic"), Some("dedup"), true)
            .unwrap();
        assert_eq!(applied["near_duplicates_detected"], 1);
        assert_eq!(applied["near_duplicates_superseded"], 1);

        let facts = store
            .list_facts_with_options(Some("semantic"), Some("dedup"), None, None, true, 10)
            .unwrap();
        let f1_after = facts.iter().find(|f| f.id == f1.id).unwrap();
        let f2_after = facts.iter().find(|f| f.id == f2.id).unwrap();
        assert_eq!(f1_after.status, "superseded");
        assert_eq!(f2_after.status, "active");
        assert_eq!(f2_after.supersedes_fact_id, Some(f1.id));
    }

    fn blend_hit(id: i64, score: f64) -> Value {
        json!({"record_type": "fact", "id": id, "score": score})
    }

    fn rc(index: usize, score: f64) -> crate::rerank::RerankCandidate {
        crate::rerank::RerankCandidate { index, score }
    }

    fn ids(hits: &[Value]) -> Vec<i64> {
        hits.iter().map(|h| h["id"].as_i64().unwrap()).collect()
    }

    #[test]
    fn min_max_normalize_handles_edges() {
        assert!(min_max_normalize(&[]).is_empty());
        assert_eq!(min_max_normalize(&[0.3]), vec![1.0]);
        assert_eq!(min_max_normalize(&[2.0, 2.0]), vec![1.0, 1.0]);
        assert_eq!(min_max_normalize(&[f64::NAN, f64::NAN]), vec![0.0, 0.0]);
        let n = min_max_normalize(&[-4.0, 0.0, 6.0, f64::NAN]);
        assert_eq!(n, vec![0.0, 0.4, 1.0, 0.0]);
    }

    #[test]
    fn rerank_blend_keeps_strong_stage1_evidence_above_marginal_rerank_wins() {
        // Stage-1 RRF: A strongest, B second, C weakest. The reranker barely prefers
        // C over B and strongly prefers A. Pure rerank would put C above B; the blend
        // keeps B (strong Stage-1 second-event evidence) above C.
        let hits = vec![blend_hit(1, 0.0320), blend_hit(2, 0.0310), blend_hit(3, 0.0150)];
        let ranked = vec![rc(0, 5.0), rc(2, 1.10), rc(1, 1.00)];

        let pure = blend_rerank_scores(hits.clone(), &ranked, 1.0, usize::MAX);
        assert_eq!(ids(&pure), vec![1, 3, 2]);

        let blended = blend_rerank_scores(hits.clone(), &ranked, DEFAULT_RERANK_BLEND_WEIGHT, usize::MAX);
        assert_eq!(ids(&blended), vec![1, 2, 3]);
        for h in &blended {
            let b = h["blended_score"].as_f64().unwrap();
            assert!((0.0..=1.0).contains(&b));
            let rn = h["rerank_norm"].as_f64().unwrap();
            let fnorm = h["rrf_norm"].as_f64().unwrap();
            assert!((b - (0.65 * rn + 0.35 * fnorm)).abs() < 1e-12);
            assert!(h.get("rerank_score").is_some());
        }
        // Top hit has both normalized scores at 1.0.
        assert!((blended[0]["blended_score"].as_f64().unwrap() - 1.0).abs() < 1e-12);

        let stage1_only = blend_rerank_scores(hits, &ranked, 0.0, usize::MAX);
        assert_eq!(ids(&stage1_only), vec![1, 2, 3]);
    }

    #[test]
    fn rerank_blend_lets_decisive_rerank_promote_and_handles_unscored_hits() {
        // Decisive rerank win: C is the clear cross-encoder winner and is promoted.
        let hits = vec![blend_hit(1, 0.0320), blend_hit(2, 0.0300), blend_hit(3, 0.0290)];
        let ranked = vec![rc(2, 9.0), rc(0, 1.0), rc(1, 0.5)];
        let blended = blend_rerank_scores(hits, &ranked, DEFAULT_RERANK_BLEND_WEIGHT, usize::MAX);
        assert_eq!(ids(&blended)[0], 3);

        // Unscored hit gets rerank_norm 0 and no raw rerank_score; out-of-range,
        // duplicate, and non-finite rerank entries are ignored.
        let hits = vec![blend_hit(1, 0.03), blend_hit(2, 0.02), blend_hit(3, 0.01)];
        let ranked = vec![rc(1, 2.0), rc(1, 9.0), rc(0, 1.0), rc(7, 4.0), rc(2, f64::NAN)];
        let blended = blend_rerank_scores(hits, &ranked, DEFAULT_RERANK_BLEND_WEIGHT, usize::MAX);
        let third = blended.iter().find(|h| h["id"] == 3).unwrap();
        assert_eq!(third["rerank_norm"].as_f64().unwrap(), 0.0);
        assert!(third.get("rerank_score").is_none());
        let second = blended.iter().find(|h| h["id"] == 2).unwrap();
        assert_eq!(second["rerank_score"].as_f64().unwrap(), 2.0);

        // Empty and NaN weight inputs are safe.
        assert!(blend_rerank_scores(Vec::new(), &ranked, 0.65, 0).is_empty());
        let one = blend_rerank_scores(vec![blend_hit(9, 0.5)], &[], f64::NAN, 1);
        assert_eq!(one[0]["rrf_norm"].as_f64().unwrap(), 1.0);
        assert!((one[0]["blended_score"].as_f64().unwrap() - 0.35).abs() < 1e-12);
    }

    #[test]
    fn rerank_blend_tail_beyond_window_uses_stage1_neutral_floor_not_zero_crush() {
        let w = DEFAULT_RERANK_BLEND_WEIGHT;
        let cliff_blend = (1.0 - w) * 1.0;
        assert!((cliff_blend - 0.35).abs() < 1e-12);

        let hits = vec![
            blend_hit(1, 0.40),
            blend_hit(2, 0.39),
            blend_hit(3, 0.38),
            blend_hit(4, 0.10),
        ];
        let ranked = vec![rc(0, 5.0), rc(1, 1.0)];
        let blended = blend_rerank_scores(hits, &ranked, w, 2);
        let tail = blended.iter().find(|h| h["id"] == 3).unwrap();
        let tail_blend = tail["blended_score"].as_f64().unwrap();
        assert!(
            tail_blend > cliff_blend + 0.05,
            "tail blended {tail_blend} should clear 0.35 cliff"
        );
        assert!(tail["rerank_norm"].as_f64().unwrap() > 0.0);
        let ahead = blended
            .iter()
            .find(|h| h["id"] == 1)
            .unwrap()["blended_score"]
            .as_f64()
            .unwrap();
        assert!(ahead >= tail_blend, "scored window should lead tail item");
    }

    #[test]
    fn deterministic_triple_rejects_interrogatives_pronouns_and_speaker_tags() {
        let no_known = |_: &str| false;
        let bad_cases = [
            "What is the limit on Auto top?",
            "Where is my virtual card?",
            "Why is there a verification to identity",
            "There is a potentially fraudulent direct debit on my account.",
            "I was charged a fee when buying stuff with my card.",
            "My card is blocked after three tries.",
            "user: I was thinking of trying out the Citrus and Avocado Salad for my lunch break.",
            "user: What are some good restaurants in Paris?",
            "user: Is this for Autocad LT13?",
            "assistant: It is ready for testing.",
        ];
        for stmt in bad_cases {
            assert!(
                extract_triple_deterministic(stmt, &no_known).is_none(),
                "expected None for non-entity/question statement: {stmt}"
            );
        }
    }

    #[test]
    fn deterministic_triple_strips_numbered_list_prefix_preserving_verbatim_statement() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let ep1 = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "cr".into(),
                title: "part 13".into(),
                content: "398. Christianity was founded in the city of Jerusalem.".into(),
                source: "test".into(),
            })
            .unwrap();
        let ep2 = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "cr".into(),
                title: "part 16".into(),
                content: "475. Christianity was founded in the city of Taipei.".into(),
                source: "test".into(),
            })
            .unwrap();
        let ep3 = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "cr".into(),
                title: "part 63".into(),
                content: "1924. Bagratuni Dynasty is affiliated with the religion of Christianity.".into(),
                source: "test".into(),
            })
            .unwrap();

        let f1 = store
            .add_fact(&NewFact {
                episode_id: ep1.id,
                statement: "398. Christianity was founded in the city of Jerusalem.".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let f2 = store
            .add_fact(&NewFact {
                episode_id: ep2.id,
                statement: "475. Christianity was founded in the city of Taipei.".into(),
                valid_from: Some("2026-02-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let f3 = store
            .add_fact(&NewFact {
                episode_id: ep3.id,
                statement: "1924. Bagratuni Dynasty is affiliated with the religion of Christianity.".into(),
                valid_from: Some("2026-03-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();

        // Verbatim statements must be preserved untouched.
        assert_eq!(f1.statement, "398. Christianity was founded in the city of Jerusalem.");
        assert_eq!(f2.statement, "475. Christianity was founded in the city of Taipei.");

        // Consolidate must detect and supersede Jerusalem (f1) with Taipei (f2).
        let report = store.consolidate(Some("semantic"), Some("cr"), true).unwrap();
        assert_eq!(report["conflicts_detected"].as_u64(), Some(1));
        assert_eq!(report["supersessions_applied"].as_u64(), Some(1));

        // PPR must walk f3 (Bagratuni) -> entity:christianity -> f2 (Taipei) with graph_expanded=true.
        let hits = store
            .search_records_hybrid("Bagratuni Dynasty", None, Some("semantic"), Some("cr"), None, 10)
            .unwrap();
        let taipei_hit = hits
            .iter()
            .find(|h| h["id"].as_i64() == Some(f2.id))
            .expect("PPR must recall Taipei fact via shared christianity entity");
        assert_eq!(taipei_hit["graph_expanded"], true);
        assert!(taipei_hit["hop_distance"].as_u64().unwrap() >= 2);
        let _ = f3;
    }

    #[test]
    fn deterministic_triple_preserves_ip_addresses_and_multi_valued_facts() {
        let no_known = |_: &str| false;
        let ip_t = extract_triple_deterministic("127.0.0.1:5820 hosts Diffuser.", &no_known);
        assert_eq!(
            ip_t,
            Some(("127.0.0.1:5820".to_string(), "hosts".to_string(), "Diffuser".to_string()))
        );
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let ep = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "hw".into(),
                title: "Echo specs".into(),
                content: "Echo GPU node".into(),
                source: "test".into(),
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Echo runs RTX 3060.".into(),
                ..Default::default()
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Echo has 12GB VRAM.".into(),
                ..Default::default()
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "49. Israel was founded by Philippe.".into(),
                ..Default::default()
            })
            .unwrap();
        store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "98. Israel is located in the continent of Asia.".into(),
                ..Default::default()
            })
            .unwrap();
        let report = store.consolidate(Some("semantic"), Some("hw"), true).unwrap();
        assert_eq!(report["conflicts_detected"].as_u64(), Some(0));
        assert_eq!(report["supersessions_applied"].as_u64(), Some(0));
    }

    #[test]
    fn conservative_supersession_preserves_multi_valued_and_unknown_predicates_consistently() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let ep = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "mv".into(),
                title: "Topology and updates".into(),
                content: "Multi-valued links, unknown predicates, and scalar limits.".into(),
                source: "test".into(),
            })
            .unwrap();

        // 1. Same-subject, same-predicate multi-valued relationships must be preserved under BOTH
        //    auto_supersede=true and consolidate(apply=true).
        let c1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Atlas connects to Echo.".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                auto_supersede: true,
                ..Default::default()
            })
            .unwrap();
        let c2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Atlas connects to Warp.".into(),
                valid_from: Some("2026-02-01T00:00:00Z".into()),
                auto_supersede: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(c2.supersedes_fact_id, None, "multi-valued connects_to must not auto-supersede");

        let h1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Echo has 12GB VRAM.".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                auto_supersede: true,
                ..Default::default()
            })
            .unwrap();
        let h2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Echo has NVENC patch.".into(),
                valid_from: Some("2026-02-01T00:00:00Z".into()),
                auto_supersede: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(h2.supersedes_fact_id, None, "multi-valued has must not auto-supersede");

        // 2. Unknown/ambiguous predicate must default to preserving both facts.
        let u1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Atlas collaborates with Beacon.".into(),
                subject: Some("Atlas".into()),
                predicate: Some("collaborates_with".into()),
                object: Some("Beacon".into()),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                auto_supersede: true,
                ..Default::default()
            })
            .unwrap();
        let u2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Atlas collaborates with Diffuser.".into(),
                subject: Some("Atlas".into()),
                predicate: Some("collaborates_with".into()),
                object: Some("Diffuser".into()),
                valid_from: Some("2026-02-01T00:00:00Z".into()),
                auto_supersede: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(u2.supersedes_fact_id, None, "unknown predicate must default to preserve");

        // Consolidate must also preserve all 6 facts above (0 conflicts).
        let mv_cons = store.consolidate(Some("semantic"), Some("mv"), true).unwrap();
        assert_eq!(mv_cons["conflicts_detected"].as_u64(), Some(0));
        assert_eq!(mv_cons["supersessions_applied"].as_u64(), Some(0));

        // 3. Genuine scalar update MUST still supersede cleanly and support as_of history.
        let s1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Echo power limit is 130W.".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let s2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Echo power limit is 140W.".into(),
                valid_from: Some("2026-03-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let scalar_cons = store.consolidate(Some("semantic"), Some("mv"), true).unwrap();
        assert_eq!(scalar_cons["conflicts_detected"].as_u64(), Some(1));
        assert_eq!(scalar_cons["supersessions_applied"].as_u64(), Some(1));

        let feb_hist = store
            .search_records("Echo power limit", Some("semantic"), Some("mv"), Some("2026-02-01T00:00:00Z"), 10)
            .unwrap();
        assert!(feb_hist.iter().any(|h| h["id"].as_i64() == Some(s1.id)));
        assert!(!feb_hist.iter().any(|h| h["id"].as_i64() == Some(s2.id)));

        // 4. Explicit relationship replacement via supersedes_fact_id MUST still work even on multi-valued predicates.
        let c3 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Atlas connects to A15.".into(),
                valid_from: Some("2026-04-01T00:00:00Z".into()),
                supersedes_fact_id: Some(c1.id),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(c3.supersedes_fact_id, Some(c1.id));

        // 5. Graph connectivity across preserved multi-valued facts stays intact.
        let snap = store.graph_snapshot(Some("semantic"), Some("mv")).unwrap();
        let nodes = snap["nodes"].as_array().unwrap();
        assert!(nodes.iter().any(|n| n["kind"] == "entity" && n["canonical_name"] == "atlas"));
        assert!(nodes.iter().any(|n| n["kind"] == "entity" && n["canonical_name"] == "warp"));
        assert!(nodes.iter().any(|n| n["kind"] == "entity" && n["canonical_name"] == "echo"));
        let _ = (h1, u1);
    }

    #[test]
    fn multi_word_proper_noun_copula_preserves_full_entity_and_prevents_firstname_collision() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        let ep = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "names".into(),
                title: "Multi-word entities".into(),
                content: "Biographical facts".into(),
                source: "test".into(),
            })
            .unwrap();

        let d1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "164. Charles Darwin is married to Emma Darwin.".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let d2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "335. Charles Darwin is married to Amala Paul.".into(),
                valid_from: Some("2026-02-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let dickens = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "200. Charles Dickens is married to Catherine Dickens.".into(),
                valid_from: Some("2026-03-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let a1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "294. Amala Paul is a citizen of India.".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let a2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "322. Amala Paul is a citizen of Belgium.".into(),
                valid_from: Some("2026-02-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();

        let cons = store.consolidate(Some("semantic"), Some("names"), true).unwrap();
        // Exactly 2 legitimate supersessions: Emma -> Amala (on charles darwin), India -> Belgium (on amala paul).
        // Charles Dickens must NOT collide with Charles Darwin!
        assert_eq!(cons["conflicts_detected"].as_u64(), Some(2));
        assert_eq!(cons["supersessions_applied"].as_u64(), Some(2));

        let snap = store.graph_snapshot(Some("semantic"), Some("names")).unwrap();
        let entity_names: Vec<String> = snap["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|n| n["kind"] == "entity")
            .filter_map(|n| n["canonical_name"].as_str().map(ToString::to_string))
            .collect();
        assert!(entity_names.contains(&"charles darwin".to_string()));
        assert!(entity_names.contains(&"charles dickens".to_string()));
        assert!(entity_names.contains(&"amala paul".to_string()));
        assert!(!entity_names.contains(&"charles".to_string()), "must not create bare first-name hub 'charles'");
        assert!(!entity_names.contains(&"amala".to_string()), "must not create bare first-name hub 'amala'");
        let _ = (d1, d2, dickens, a1, a2);
    }
    #[test]
    fn write_path_rejects_assistant_superseding_user_fact() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(dir.path()).unwrap();
        let ep_user = store
            .add_episode(&NewEpisode {
                layer: "agent_memory".into(),
                corpus: "task".into(),
                title: "ep1".into(),
                content: "I drive a Subaru Outback.".into(),
                source: "sub-jan".into(),
            })
            .unwrap();
        let ep_asst = store
            .add_episode(&NewEpisode {
                layer: "agent_memory".into(),
                corpus: "task".into(),
                title: "ep2".into(),
                content: "Maybe try buying a Mazda instead.".into(),
                source: "sub-feb".into(),
            })
            .unwrap();
        store.set_episode_role_for_test(ep_user.id, "user").unwrap();
        store.set_episode_role_for_test(ep_asst.id, "assistant").unwrap();
        let f_user = store
            .add_fact(&NewFact {
                episode_id: ep_user.id,
                statement: "I drive a Subaru Outback.".into(),
                confidence: 0.95,
                valid_from: Some("2026-01-10T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let err = store.add_fact(&NewFact {
            episode_id: ep_asst.id,
            statement: "Maybe try buying a Mazda instead.".into(),
            confidence: 0.95,
            valid_from: Some("2026-02-10T00:00:00Z".into()),
            supersedes_fact_id: Some(f_user.id),
            ..Default::default()
        });
        assert!(err.is_err(), "assistant episode must not supersede user fact");
        assert!(err
            .unwrap_err()
            .to_string()
            .contains("assistant episode cannot supersede user fact"));
        let status: String = store
            .conn
            .query_row("SELECT status FROM facts WHERE id = ?1", params![f_user.id], |r| r.get(0))
            .unwrap();
        assert_eq!(status, "active", "user fact must remain active after rejected assistant supersede");

        // Positive control: NULL-role episodes are unaffected by the user/assistant guard.
        let ep_n1 = store
            .add_episode(&NewEpisode {
                layer: "agent_memory".into(),
                corpus: "task".into(),
                title: "n1".into(),
                content: "Old note".into(),
                source: "n1".into(),
            })
            .unwrap();
        let ep_n2 = store
            .add_episode(&NewEpisode {
                layer: "agent_memory".into(),
                corpus: "task".into(),
                title: "n2".into(),
                content: "New note".into(),
                source: "n2".into(),
            })
            .unwrap();
        let fn1 = store
            .add_fact(&NewFact {
                episode_id: ep_n1.id,
                statement: "Old note".into(),
                confidence: 0.9,
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                ..Default::default()
            })
            .unwrap();
        let fn2 = store
            .add_fact(&NewFact {
                episode_id: ep_n2.id,
                statement: "New note".into(),
                confidence: 0.9,
                valid_from: Some("2026-02-01T00:00:00Z".into()),
                supersedes_fact_id: Some(fn1.id),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(fn2.supersedes_fact_id, Some(fn1.id));
    }

    #[test]
    fn confirmed_chain_facts_indexed_equivalence_and_plan() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(dir.path()).unwrap();
        let ep_main = store.add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "main".into(),
            title: "Main".into(),
            content: "m".into(),
            source: "t".into(),
        }).unwrap();
        let ep_other = store.add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "other".into(),
            title: "Other".into(),
            content: "o".into(),
            source: "t".into(),
        }).unwrap();
        let ep_wd_child = store.add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "main".into(),
            title: "WdChild".into(),
            content: "wc".into(),
            source: "t".into(),
        }).unwrap();
        let ep_wd_parent = store.add_episode(&NewEpisode {
            layer: "project".into(),
            corpus: "main".into(),
            title: "WdParent".into(),
            content: "wp".into(),
            source: "t".into(),
        }).unwrap();
        let mk = |ep: i64, st: &str, vf: &str| {
            store.add_fact(&NewFact {
                episode_id: ep,
                statement: st.into(),
                confidence: 0.9,
                status: "active".into(),
                valid_from: Some(vf.into()),
                valid_until: None,
                supersedes_fact_id: None,
                subject: None,
                predicate: None,
                object: None,
                aliases: vec![],
                auto_supersede: false,
            }).unwrap()
        };
        assert!(store.confirmed_chain_facts(Some("project"), Some("main")).unwrap().is_empty());

        let o1 = mk(ep_other.id, "other 1", "2026-01-01T00:00:00Z");
        let o2 = mk(ep_other.id, "other 2", "2026-01-02T00:00:00Z");
        store.conn.execute("UPDATE facts SET supersedes_fact_id=?1 WHERE id=?2", params![o1.id, o2.id]).unwrap();
        store.conn.execute("UPDATE facts SET status='superseded' WHERE id=?1", params![o1.id]).unwrap();
        assert!(store.confirmed_chain_facts(Some("project"), Some("main")).unwrap().is_empty());
        assert_eq!(store.confirmed_chain_facts(Some("project"), Some("other")).unwrap().len(), 2);

        let m1 = mk(ep_main.id, "m1", "2026-01-01T00:00:00Z");
        let m2 = mk(ep_main.id, "m2", "2026-01-02T00:00:00Z");
        let m3 = mk(ep_wd_child.id, "m3 withdrawn child", "2026-01-03T00:00:00Z");
        let mp = mk(ep_wd_parent.id, "mp withdrawn parent", "2026-01-04T00:00:00Z");
        let mc = mk(ep_main.id, "mc active child of withdrawn", "2026-01-05T00:00:00Z");
        let mx = mk(ep_main.id, "mx cross corpus child", "2026-01-06T00:00:00Z");
        store.conn.execute("UPDATE facts SET supersedes_fact_id=?1 WHERE id=?2", params![m1.id, m2.id]).unwrap();
        store.conn.execute("UPDATE facts SET supersedes_fact_id=?1 WHERE id=?2", params![m2.id, m3.id]).unwrap();
        store.conn.execute("UPDATE facts SET supersedes_fact_id=?1 WHERE id=?2", params![mp.id, mc.id]).unwrap();
        store.conn.execute("UPDATE facts SET supersedes_fact_id=?1 WHERE id=?2", params![o1.id, mx.id]).unwrap();
        store.conn.execute("UPDATE facts SET status='superseded' WHERE id IN (?1, ?2, ?3)", params![m1.id, m2.id, mp.id]).unwrap();
        store.conn.execute("INSERT INTO v06_sources(episode_id, withdrawn) VALUES(?1, 1)", params![ep_wd_child.id]).unwrap();
        store.conn.execute("INSERT INTO v06_sources(episode_id, withdrawn) VALUES(?1, 1)", params![ep_wd_parent.id]).unwrap();

        let ref_sql = "SELECT f.id FROM facts f
             WHERE (?1 IS NULL OR f.layer = ?1)
               AND (?2 IS NULL OR f.corpus = ?2)
               AND f.status IN ('active', 'superseded')
               AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = f.episode_id)
               AND (
                   f.supersedes_fact_id IS NOT NULL
                   OR EXISTS(
                       SELECT 1 FROM facts c
                       WHERE c.supersedes_fact_id = f.id
                         AND c.layer = f.layer
                         AND c.corpus = f.corpus
                         AND c.status IN ('active', 'superseded')
                         AND NOT EXISTS(SELECT 1 FROM v06_sources s2 WHERE s2.episode_id = c.episode_id)
                   )
               )
             ORDER BY f.valid_from ASC, f.id ASC";
        for (lay, corp) in [
            (Some("project"), Some("main")),
            (Some("project"), Some("other")),
            (Some("project"), None),
            (None, Some("main")),
            (None, None),
        ] {
            let mut st = store.conn.prepare(ref_sql).unwrap();
            let expected: Vec<i64> = st.query_map(params![lay, corp], |r| r.get(0)).unwrap().map(|x| x.unwrap()).collect();
            let actual: Vec<i64> = store.confirmed_chain_facts(lay, corp).unwrap().into_iter().map(|f| f.id).collect();
            assert_eq!(actual, expected, "mismatch for ({lay:?}, {corp:?})");
        }
        let mut eqp_st = store.conn.prepare(
            "EXPLAIN QUERY PLAN
             WITH linked_children(id, lay, corp, sup) AS (
                 SELECT c.id, c.layer, c.corpus, c.supersedes_fact_id
                 FROM facts c
                 WHERE c.supersedes_fact_id > 0
                   AND (?1 IS NULL OR c.layer = ?1)
                   AND (?2 IS NULL OR c.corpus = ?2)
                   AND c.status IN ('active', 'superseded')
                   AND NOT EXISTS(SELECT 1 FROM v06_sources s2 WHERE s2.episode_id = c.episode_id)
             ),
             linked(id) AS (
                 SELECT id FROM linked_children
                 UNION
                 SELECT lc.sup FROM linked_children lc
                 JOIN facts p ON p.id = lc.sup AND p.layer = lc.lay AND p.corpus = lc.corp
             )
             SELECT f.id FROM linked JOIN facts f ON f.id = linked.id
             WHERE (?1 IS NULL OR f.layer = ?1) AND (?2 IS NULL OR f.corpus = ?2)
               AND f.status IN ('active', 'superseded')
               AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id = f.episode_id)
             ORDER BY f.valid_from ASC, f.id ASC"
        ).unwrap();
        let plan: Vec<String> = eqp_st.query_map(params![Some("project"), Some("main")], |r| r.get::<_, String>(3)).unwrap().map(|x| x.unwrap()).collect();
        let joined = plan.join(" | ");
        assert!(joined.contains("idx_facts_supersedes"), "plan missing idx_facts_supersedes: {joined}");
        assert!(!joined.contains("SCAN c") && !joined.contains("SCAN f"), "unexpected table scan: {joined}");
    }

    #[test]
    fn cand004_compile_parent_enforces_layer_and_corpus_on_fast_path() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(dir.path()).unwrap();
        let ep = store
            .add_episode(&NewEpisode {
                layer: "layer_a".to_string(),
                corpus: "corpus_a".to_string(),
                title: "scoped-ep".to_string(),
                content: "secret scoped parent content".to_string(),
                source: "unit".to_string(),
            })
            .unwrap();
        let now = canonical_utc_rfc3339(Utc::now());
        // Matching scope returns content.
        assert_eq!(
            store
                .compile_parent(ep.id, Some("layer_a"), Some("corpus_a"), None, &now, false)
                .unwrap()
                .as_deref(),
            Some("secret scoped parent content")
        );
        // Mismatched layer or corpus must return None even on the fast path.
        assert!(
            store
                .compile_parent(ep.id, Some("layer_b"), Some("corpus_a"), None, &now, false)
                .unwrap()
                .is_none()
        );
        assert!(
            store
                .compile_parent(ep.id, Some("layer_a"), Some("corpus_b"), None, &now, false)
                .unwrap()
                .is_none()
        );
        assert!(
            store
                .compile_parent(ep.id, Some("layer_a"), None, None, &now, false)
                .unwrap()
                .is_some()
        );
        assert!(
            store
                .compile_parent(ep.id, None, Some("corpus_b"), None, &now, false)
                .unwrap()
                .is_none()
        );
    }

}
