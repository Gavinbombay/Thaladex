use crate::{
    cognitive,
    config::Config,
    embedding::Embedder,
    ppr::personalized_pagerank,
    redaction::{self, RedactionBlocked},
    search,
};
use anyhow::{Context, Result, ensure};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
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

#[derive(Debug, Clone, Serialize, Deserialize)]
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

/// Sanitize a free-text query into a safe SQLite FTS5 MATCH expression by
/// extracting alphanumeric/underscore/hyphen/dot terms, wrapping each in double
/// quotes, and joining with `OR`. Punctuation, operators, and unmatched quotes
/// can never cause FTS5 syntax errors or injection.
fn is_fts5_stop_word(lower: &str) -> bool {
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

fn extract_triple_deterministic(
    statement: &str,
    known_entity_lookup: &dyn Fn(&str) -> bool,
) -> Option<(String, String, String)> {
    let trimmed = statement.trim();
    if trimmed.is_empty() {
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
            && left.split_whitespace().count() <= 4
        {
            if let Some(eq_idx) = right.find('=') {
                let pred = right[..eq_idx].trim();
                let obj = normalize_object_display(&right[eq_idx + 1..]);
                if !pred.is_empty() && !obj.is_empty() {
                    return Some((left.to_string(), normalize_predicate(pred), obj));
                }
            }
            for verb in [" is set to ", " set to ", " equals ", " is ", " are "] {
                if let Some(v_idx) = find_case_insensitive_phrase(right, verb) {
                    let pred = right[..v_idx].trim();
                    let obj = normalize_object_display(&right[v_idx + verb.len()..]);
                    if !pred.is_empty() && !obj.is_empty() {
                        return Some((left.to_string(), normalize_predicate(pred), obj));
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
            if !norm_pred.is_empty() {
                return Some((subj, norm_pred, rhs));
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
            if !lhs.is_empty() && !rhs.is_empty() && lhs.split_whitespace().count() <= 6 {
                return Some((lhs.to_string(), normalize_predicate(verb), rhs));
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
            if !lhs.is_empty()
                && !rhs.is_empty()
                && let Some((subj, pred)) =
                    split_subject_and_predicate_from_lhs(lhs, known_entity_lookup)
            {
                let norm_pred = normalize_predicate(&pred);
                if !norm_pred.is_empty() {
                    return Some((subj, norm_pred, rhs));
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

pub struct MemoryStore {
    conn: Connection,
    db_path: PathBuf,
}

impl MemoryStore {
    pub fn db_path(state_root: &Path) -> PathBuf {
        state_root.join("memory_layers.sqlite")
    }

    pub fn open(state_root: &Path) -> Result<Self> {
        std::fs::create_dir_all(state_root)
            .with_context(|| format!("create state dir {}", state_root.display()))?;
        let db_path = Self::db_path(state_root);
        let mut conn = Connection::open(&db_path)?;
        conn.busy_timeout(Duration::from_millis(5_000))?;
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -16000;",
        )?;

        let user_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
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
                         supersedes_fact_id INTEGER,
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

        crate::scenes::ensure_scenes_schema(&conn)?;
        Self::ensure_scene_store_gen_triggers(&conn)?;

        Ok(Self { conn, db_path })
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
        let sgen: i64 = self
            .conn
            .query_row(
                "SELECT val FROM memory_meta WHERE key = 'store_gen'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);
        Ok(sgen)
    }

    fn begin_immediate_tx(&self) -> Result<rusqlite::Transaction<'_>> {
        rusqlite::Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)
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
        let exists: bool = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM memory_vectors LIMIT 1)",
            [],
            |r| r.get(0),
        )?;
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
        let blob = encode_vector(vec);
        self.conn.execute(
            "INSERT OR REPLACE INTO memory_vectors(record_type, record_id, model, dim, vector)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![record_type, record_id, model.trim(), vec.len() as i64, blob],
        )?;
        let key_type = if record_type == "episode" {
            crate::ann::RECORD_TYPE_EPISODE
        } else {
            crate::ann::RECORD_TYPE_FACT
        };
        crate::ann::AnnRegistry::upsert_if_loaded(
            &self.db_path,
            vec.len(),
            "",
            (key_type, record_id),
            vec,
        );
        if let Ok(fp) = self.vector_fingerprint(vec.len() as i64) {
            crate::ann::AnnRegistry::update_fingerprint(&self.db_path, vec.len(), "", fp);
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
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO memory_vectors(record_type, record_id, model, dim, vector)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            for &(record_type, record_id, model, vec) in items {
                let blob = encode_vector(vec);
                stmt.execute(params![
                    record_type,
                    record_id,
                    model.trim(),
                    vec.len() as i64,
                    blob
                ])?;
            }
        }
        tx.commit()?;
        let mut dims_seen: HashSet<usize> = HashSet::new();
        for &(record_type, record_id, _, vec) in items {
            let key_type = if record_type == "episode" {
                crate::ann::RECORD_TYPE_EPISODE
            } else {
                crate::ann::RECORD_TYPE_FACT
            };
            crate::ann::AnnRegistry::upsert_if_loaded(
                &self.db_path,
                vec.len(),
                "",
                (key_type, record_id),
                vec,
            );
            dims_seen.insert(vec.len());
        }
        for dim in dims_seen {
            if let Ok(fp) = self.vector_fingerprint(dim as i64) {
                crate::ann::AnnRegistry::update_fingerprint(&self.db_path, dim, "", fp);
            }
        }
        Ok(items.len())
    }

    fn vector_fingerprint(&self, dim: i64) -> Result<(i64, i64, i64)> {
        let vec_gen: i64 = self
            .conn
            .query_row(
                "SELECT val FROM memory_meta WHERE key = 'vec_gen'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        // Fast O(1) check: if vec_gen is unchanged since last load, we avoid scanning
        // memory_vectors on every search (folio_audit and touch_facts never bump vec_gen).
        let has_dim: i64 = self
            .conn
            .query_row(
                "SELECT COALESCE(MAX(record_id), 0) FROM memory_vectors WHERE dim = ?1 LIMIT 1",
                params![dim],
                |r| r.get(0),
            )
            .unwrap_or(0);
        Ok((vec_gen, has_dim, dim))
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

    pub fn delete_fact(&self, fact_id: i64) -> Result<bool> {
        ensure!(fact_id > 0, "fact_id must be positive");
        let existing: Option<(String, String, Option<i64>)> = self
            .conn
            .query_row(
                "SELECT f.layer, f.corpus,
                        (SELECT mv.dim FROM memory_vectors mv
                         WHERE mv.record_type = 'fact' AND mv.record_id = f.id LIMIT 1)
                 FROM facts f
                 WHERE f.id = ?1",
                params![fact_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((layer, corpus, vec_dim)) = existing else {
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
            && let Some(dim) = vec_dim.and_then(|d| usize::try_from(d).ok()).filter(|&d| d > 0)
        {
            crate::ann::AnnRegistry::remove_if_loaded(
                &self.db_path,
                dim,
                "",
                (crate::ann::RECORD_TYPE_FACT, fact_id),
            );
            if let Ok(fp) = self.vector_fingerprint(dim as i64) {
                crate::ann::AnnRegistry::update_fingerprint(&self.db_path, dim, "", fp);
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

    fn find_disk_ann_manifest_for_dim(&self, dim: usize) -> Option<(DiskAnnManifest, PathBuf)> {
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
            if manifest.dim != dim {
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
        if candidates.is_empty() {
            return None;
        }
        if candidates.len() == 1 {
            return candidates.into_iter().next();
        }
        let active_model: Option<String> = self
            .conn
            .query_row(
                "SELECT model FROM memory_vectors WHERE dim = ?1 ORDER BY rowid DESC LIMIT 1",
                params![dim as i64],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten();
        candidates.sort_by(|a, b| {
            let a_match = active_model.as_deref() == Some(a.0.model.as_str());
            let b_match = active_model.as_deref() == Some(b.0.model.as_str());
            b_match
                .cmp(&a_match)
                .then_with(|| b.0.vec_gen.cmp(&a.0.vec_gen))
        });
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
                            .upsert_delta(packed_id, &vec, crate::ann::RECORD_TYPE_FACT)?;
                    }
                } else {
                    guard.store.tombstone(packed_id)?;
                }
            }
        }
        guard.synced_vec_gen = current_vec_gen;
        Ok(())
    }

    pub fn embed_missing(&self, embedder: &Embedder, model: &str) -> Result<usize> {
        if !embedder.has_endpoints() || model.trim().is_empty() {
            return Ok(0);
        }
        let mut expected_dim = self.model_dimension(model);
        let mut embedded = 0usize;

        let missing_episodes: Vec<(i64, String, String)> = {
            let mut stmt = self.conn.prepare(
                "SELECT e.id, e.title, e.content
                 FROM episodes e
                 LEFT JOIN memory_vectors mv
                   ON mv.record_type = 'episode' AND mv.record_id = e.id AND mv.model = ?1
                 WHERE mv.record_id IS NULL
                 ORDER BY e.id ASC
                 LIMIT ?2",
            )?;
            stmt.query_map(params![model, EMBED_BATCH_LIMIT], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        if !missing_episodes.is_empty() {
            let ep_texts: Vec<String> = missing_episodes
                .iter()
                .map(|(_, title, content)| format!("{title}\n{content}"))
                .collect();
            let ep_refs: Vec<&str> = ep_texts.iter().map(String::as_str).collect();
            let ep_vecs = embedder.embed_batch(&ep_refs, expected_dim);
            let mut stored_eps: Vec<(i64, Vec<f32>)> = Vec::with_capacity(missing_episodes.len());
            for ((id, _, _), maybe_vec) in missing_episodes.into_iter().zip(ep_vecs) {
                if let Some(vec) = maybe_vec {
                    expected_dim = Some(vec.len());
                    stored_eps.push((id, vec));
                }
            }
            if !stored_eps.is_empty() {
                let batch_refs: Vec<(&str, i64, &str, &[f32])> = stored_eps
                    .iter()
                    .map(|(id, v)| ("episode", *id, model, v.as_slice()))
                    .collect();
                embedded += self.set_vectors_batch(&batch_refs)?;
            } else {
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
                   ON mv.record_type = 'fact' AND mv.record_id = f.id AND mv.model = ?1
                 WHERE mv.record_id IS NULL
                 ORDER BY f.id ASC
                 LIMIT ?2",
            )?;
            stmt.query_map(params![model, remaining_budget as i64], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        if !missing_facts.is_empty() {
            let fact_refs: Vec<&str> = missing_facts.iter().map(|(_, s)| s.as_str()).collect();
            let fact_vecs = embedder.embed_batch(&fact_refs, expected_dim);
            let mut stored_facts: Vec<(i64, Vec<f32>)> = Vec::with_capacity(missing_facts.len());
            for ((id, _), maybe_vec) in missing_facts.into_iter().zip(fact_vecs) {
                if let Some(vec) = maybe_vec {
                    expected_dim = Some(vec.len());
                    stored_facts.push((id, vec));
                }
            }
            if !stored_facts.is_empty() {
                let batch_refs: Vec<(&str, i64, &str, &[f32])> = stored_facts
                    .iter()
                    .map(|(id, v)| ("fact", *id, model, v.as_slice()))
                    .collect();
                embedded += self.set_vectors_batch(&batch_refs)?;
            } else {
                return Ok(embedded);
            }
        }

        let entity_budget = (EMBED_BATCH_LIMIT as usize)
            .saturating_sub(embedded)
            .min(250);
        if entity_budget > 0 {
            embedded += self.embed_missing_entities(embedder, model, entity_budget, expected_dim)?;
        }

        Ok(embedded)
    }

    pub fn set_entity_vector(&self, entity_id: i64, model: &str, vec: &[f32]) -> Result<()> {
        ensure!(!model.trim().is_empty(), "model must not be empty");
        ensure!(
            !vec.is_empty() && vec.iter().all(|x| x.is_finite()),
            "vector must be non-empty and finite"
        );
        let blob = encode_vector(vec);
        self.conn.execute(
            "INSERT OR REPLACE INTO entity_vectors(entity_id, model, dim, vector)
             VALUES (?1, ?2, ?3, ?4)",
            params![entity_id, model.trim(), vec.len() as i64, blob],
        )?;
        Ok(())
    }

    fn embed_missing_entities(
        &self,
        embedder: &Embedder,
        model: &str,
        budget: usize,
        mut expected_dim: Option<usize>,
    ) -> Result<usize> {
        if !embedder.has_endpoints() || model.trim().is_empty() || budget == 0 {
            return Ok(0);
        }
        if expected_dim.is_none() {
            expected_dim = self
                .conn
                .query_row(
                    "SELECT dim FROM entity_vectors WHERE model = ?1 LIMIT 1",
                    params![model],
                    |r| r.get::<_, i64>(0),
                )
                .optional()
                .ok()
                .flatten()
                .and_then(|d| usize::try_from(d).ok())
                .filter(|&d| d > 0)
                .or_else(|| self.model_dimension(model));
        }

        let missing_entities: Vec<(i64, String, String)> = {
            let mut stmt = self.conn.prepare(
                "SELECT e.id, e.display_name, e.canonical_name
                 FROM entities e
                 LEFT JOIN entity_vectors ev
                   ON ev.entity_id = e.id AND ev.model = ?1
                 WHERE ev.entity_id IS NULL
                 ORDER BY e.id ASC
                 LIMIT ?2",
            )?;
            stmt.query_map(params![model, budget as i64], |r| {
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
        let vectors = embedder.embed_batch(&labels, expected_dim);
        let mut pairs: Vec<(i64, Vec<f32>)> = Vec::new();
        for ((eid, _, _), maybe_vec) in missing_entities.into_iter().zip(vectors) {
            if let Some(vec) = maybe_vec {
                pairs.push((eid, vec));
            }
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
            for (eid, vec) in &pairs {
                let blob = encode_vector(vec);
                stmt.execute(params![eid, model.trim(), vec.len() as i64, blob])?;
            }
        }
        tx.commit()?;
        Ok(pairs.len())
    }

    fn embed_fact_entities(&self, fact_id: i64, embedder: &Embedder, model: &str) {
        if !embedder.has_endpoints() || model.trim().is_empty() {
            return;
        }
        let expected_dim = self.model_dimension(model);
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
                .query_map(params![model, fact_id], |r| {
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
        let vecs = embedder.embed_batch(&labels, expected_dim);
        let pairs: Vec<(i64, Vec<f32>)> = entities
            .into_iter()
            .zip(vecs)
            .filter_map(|((eid, _, _), mv)| mv.map(|v| (eid, v)))
            .collect();
        if pairs.is_empty() {
            return;
        }
        if let Ok(tx) = self.begin_immediate_tx() {
            let ok = (|| -> rusqlite::Result<()> {
                let mut stmt = tx.prepare(
                    "INSERT OR REPLACE INTO entity_vectors(entity_id, model, dim, vector)
                     VALUES (?1, ?2, ?3, ?4)",
                )?;
                for (eid, vec) in &pairs {
                    let blob = encode_vector(vec);
                    stmt.execute(params![eid, model.trim(), vec.len() as i64, blob])?;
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

        let now = canonical_utc_rfc3339(Utc::now());
        let title = req.title.trim();
        let content = req.content.trim();
        let source = if req.source.trim().is_empty() {
            "api"
        } else {
            req.source.trim()
        };
        let tx = self.begin_immediate_tx()?;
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
            &tx,
            "episode_write",
            &req.layer,
            &req.corpus,
            &format!("episode:{id}"),
            &format!("Recorded episode '{title}'"),
        )?;
        tx.commit()?;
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
            if let Some(vec) = emb.embed(&text, expected_dim) {
                let _ = self.set_vector("episode", ep.id, model, &vec);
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
            matches!(req.status.as_str(), "active" | "superseded" | "draft"),
            "status must be active, superseded, or draft"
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
        let statement = req.statement.trim();

        let tx = self.begin_immediate_tx()?;

        // Explicit bi-temporal supersession scoped strictly to the same (layer, corpus).
        if let Some(old_id) = req.supersedes_fact_id {
            let updated = tx.execute(
                "UPDATE facts SET status = 'superseded', valid_until = COALESCE(valid_until, ?1)
                 WHERE id = ?2 AND layer = ?3 AND corpus = ?4",
                params![valid_from, old_id, layer, corpus],
            )?;
            ensure!(
                updated == 1,
                "supersedes_fact_id {old_id} not found in layer '{layer}' corpus '{corpus}'"
            );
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
        let date_anchor = crate::cognitive::explicit_valid_from(&valid_from, &now);
        let fts_text = crate::cognitive::fts_date_enrichment_opt(statement, date_anchor);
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

        // Automated contradiction detection & supersession on write when requested.
        if req.auto_supersede
            && req.status == "active"
            && let Some((subj_id, subj_canon, pred, new_obj)) = triple_info
        {
            let new_obj_cmp = normalize_object_compare(&new_obj);
            let candidates: Vec<(i64, String, String)> = {
                let mut stmt = tx.prepare(
                    "SELECT f.id, f.valid_from, t.object_value
                     FROM fact_triples t
                     JOIN facts f ON f.id = t.fact_id
                     WHERE t.subject_entity_id = ?1
                       AND t.predicate = ?2
                       AND f.layer = ?3
                       AND f.corpus = ?4
                       AND f.status = 'active'
                       AND f.id != ?5
                     ORDER BY f.valid_from DESC, f.id DESC",
                )?;
                stmt.query_map(params![subj_id, pred, layer, corpus, id], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            };

            let mut newest_superseded: Option<i64> = None;
            for (old_id, old_valid_from, old_obj) in candidates {
                if normalize_object_compare(&old_obj) == new_obj_cmp {
                    continue;
                }
                if old_valid_from > valid_from {
                    continue;
                }
                tx.execute(
                    "UPDATE facts SET status = 'superseded', valid_until = COALESCE(valid_until, ?1)
                     WHERE id = ?2 AND layer = ?3 AND corpus = ?4",
                    params![valid_from, old_id, layer, corpus],
                )?;
                if newest_superseded.is_none() {
                    newest_superseded = Some(old_id);
                }
                Self::record_audit_on(
                    &tx,
                    "consolidation_supersede",
                    &layer,
                    &corpus,
                    &format!("fact:{id}"),
                    &format!(
                        "Auto-superseded conflicting fact:{old_id} on ({subj_canon} {pred}: '{old_obj}' -> '{new_obj}')"
                    ),
                )?;
            }
            if final_supersedes.is_none()
                && let Some(old_id) = newest_superseded
            {
                tx.execute(
                    "UPDATE facts SET supersedes_fact_id = ?1 WHERE id = ?2",
                    params![old_id, id],
                )?;
                final_supersedes = Some(old_id);
            }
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
            status: req.status.clone(),
            citation: format!("episode:{}#fact:{}", req.episode_id, id),
            valid_from,
            valid_until,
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
            if let Some(vec) = emb.embed(&fact.statement, expected_dim) {
                let _ = self.set_vector("fact", fact.id, model, &vec);
            }
            self.embed_fact_entities(fact.id, emb, model);
        }
        Ok(fact)
    }

    /// Detect contradicting active facts in the same `(layer, corpus)` sharing
    /// `(subject_entity_id, predicate)` with differing `object_value`.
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
        }

        let rows: Vec<TripleRow> = {
            let mut stmt = self.conn.prepare(
                "SELECT f.id, f.layer, f.corpus, f.valid_from, f.supersedes_fact_id,
                        t.subject_entity_id, e.canonical_name, t.predicate, t.object_value
                 FROM facts f
                 JOIN fact_triples t ON t.fact_id = f.id
                 JOIN entities e ON e.id = t.subject_entity_id
                 WHERE f.status = 'active'
                   AND (?1 IS NULL OR f.layer = ?1)
                   AND (?2 IS NULL OR f.corpus = ?2)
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
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut groups: BTreeMap<(String, String, i64, String), Vec<TripleRow>> = BTreeMap::new();
        for row in rows {
            groups
                .entry((
                    row.layer.clone(),
                    row.corpus.clone(),
                    row.subject_entity_id,
                    row.predicate.clone(),
                ))
                .or_default()
                .push(row);
        }

        let mut conflicts = Vec::new();
        let mut applied_supersessions = Vec::new();

        // Collect chronological pairwise transitions so 3+ horizon chains (T1 -> T2 -> T3)
        // close each older fact at the next conflicting fact's valid_from.
        let tx = if apply {
            Some(self.begin_immediate_tx()?)
        } else {
            None
        };

        for group in groups.values() {
            if group.len() < 2 {
                continue;
            }
            let mut linked_supersedes: HashSet<i64> = HashSet::new();

            for i in 0..(group.len() - 1) {
                let older = &group[i];
                let older_obj_cmp = normalize_object_compare(&older.object_value);
                let Some(newer) = group[i + 1..]
                    .iter()
                    .find(|cand| normalize_object_compare(&cand.object_value) != older_obj_cmp)
                else {
                    continue;
                };

                let conflict = json!({
                    "layer": newer.layer,
                    "corpus": newer.corpus,
                    "subject": newer.subject_canon,
                    "subject_entity_id": newer.subject_entity_id,
                    "predicate": newer.predicate,
                    "older_fact_id": older.id,
                    "older_object": older.object_value,
                    "older_valid_from": older.valid_from,
                    "newer_fact_id": newer.id,
                    "newer_object": newer.object_value,
                    "newer_valid_from": newer.valid_from
                });
                conflicts.push(conflict.clone());

                if let Some(ref tx) = tx {
                    tx.execute(
                        "UPDATE facts SET status = 'superseded', valid_until = COALESCE(valid_until, ?1)
                         WHERE id = ?2 AND layer = ?3 AND corpus = ?4",
                        params![newer.valid_from, older.id, newer.layer, newer.corpus],
                    )?;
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
                            "Consolidated conflicting fact:{} on ({} {}: '{}' -> '{}')",
                            older.id,
                            newer.subject_canon,
                            newer.predicate,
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
        let as_of_canon = as_of
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let as_of = as_of_canon.as_deref();
        let mut stmt = self.conn.prepare(
            "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                    valid_from, valid_until, ingested_at, supersedes_fact_id,
                    access_count, last_accessed_at
             FROM facts
             WHERE (?1 IS NULL OR layer = ?1)
               AND (?2 IS NULL OR corpus = ?2)
               AND (?3 IS NULL OR episode_id = ?3)
               AND (?4 IS NULL OR (valid_from <= ?4 AND (valid_until IS NULL OR valid_until > ?4)))
             ORDER BY id DESC
             LIMIT ?5",
        )?;
        let rows = stmt
            .query_map(
                params![layer, corpus, episode_id, as_of, limit.min(200) as i64],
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

    fn get_fact_filtered(
        &self,
        id: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Option<Fact>> {
        self.conn
            .query_row(
                "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                        valid_from, valid_until, ingested_at, supersedes_fact_id,
                        access_count, last_accessed_at
                 FROM facts
                 WHERE id = ?1
                   AND (?2 IS NULL OR layer = ?2)
                   AND (?3 IS NULL OR corpus = ?3)
                   AND (?4 IS NULL OR (valid_from <= ?4 AND (valid_until IS NULL OR valid_until > ?4)))",
                params![id, layer, corpus, as_of],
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
        let as_of_canon = as_of
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let as_of = as_of_canon.as_deref();
        let active_only: i64 = if as_of.is_none() { 1 } else { 0 };

        let prev = self
            .conn
            .query_row(
                "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                        valid_from, valid_until, ingested_at, supersedes_fact_id,
                        access_count, last_accessed_at
                 FROM facts
                 WHERE episode_id = ?1
                   AND id < ?2
                   AND (?3 IS NULL OR layer = ?3)
                   AND (?4 IS NULL OR corpus = ?4)
                   AND (?5 = 0 OR status != 'superseded')
                   AND (?6 IS NULL OR (valid_from <= ?6 AND (valid_until IS NULL OR valid_until > ?6)))
                 ORDER BY id DESC
                 LIMIT 1",
                params![episode_id, fact_id, layer, corpus, active_only, as_of],
                Self::row_to_fact,
            )
            .optional()?;

        let next = self
            .conn
            .query_row(
                "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                        valid_from, valid_until, ingested_at, supersedes_fact_id,
                        access_count, last_accessed_at
                 FROM facts
                 WHERE episode_id = ?1
                   AND id > ?2
                   AND (?3 IS NULL OR layer = ?3)
                   AND (?4 IS NULL OR corpus = ?4)
                   AND (?5 = 0 OR status != 'superseded')
                   AND (?6 IS NULL OR (valid_from <= ?6 AND (valid_until IS NULL OR valid_until > ?6)))
                 ORDER BY id ASC
                 LIMIT 1",
                params![episode_id, fact_id, layer, corpus, active_only, as_of],
                Self::row_to_fact,
            )
            .optional()?;

        Ok((prev, next))
    }

    fn get_episode_filtered(
        &self,
        id: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<Option<Episode>> {
        self.conn
            .query_row(
                "SELECT id, layer, corpus, title, content, source, created_at
                 FROM episodes
                 WHERE id = ?1
                   AND (?2 IS NULL OR layer = ?2)
                   AND (?3 IS NULL OR corpus = ?3)",
                params![id, layer, corpus],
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

    fn expand_memory_graph_ppr(
        &self,
        stage1_seeds: &[(RecordKey, f64)],
        existing_fact_ids: &HashSet<i64>,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        max_expanded: usize,
    ) -> Result<Vec<(Fact, f64, usize)>> {
        if stage1_seeds.is_empty() || max_expanded == 0 {
            return Ok(Vec::new());
        }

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
                        && self.get_fact_filtered(old_id, layer, corpus, as_of)?.is_some()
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
                       AND (?4 IS NULL OR (valid_from <= ?4 AND (valid_until IS NULL OR valid_until > ?4)))
                     LIMIT ?5",
                )?;
                let rev_ids: Vec<i64> = rev_stmt
                    .query_map(params![fid, layer, corpus, as_of, PER_NODE_LIMIT], |r| {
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
                       AND (?4 IS NULL OR (valid_from <= ?4 AND (valid_until IS NULL OR valid_until > ?4)))
                     ORDER BY id DESC
                     LIMIT ?5",
                )?;
                let fids: Vec<i64> = f_stmt
                    .query_map(params![ep_id, layer, corpus, as_of, PER_NODE_LIMIT], |r| {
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
                       AND (?4 IS NULL OR (f.valid_from <= ?4 AND (f.valid_until IS NULL OR f.valid_until > ?4)))
                     ORDER BY fe.fact_id DESC
                     LIMIT ?5",
                )?;
                let fids: Vec<i64> = f_stmt
                    .query_map(params![ent_id, layer, corpus, as_of, PER_NODE_LIMIT], |r| {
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
            if let Some(fact) = self.get_fact_filtered(fid, layer, corpus, as_of)? {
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
        dim: i64,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        on_score: &mut F,
    ) -> Result<usize>
    where
        F: FnMut(RecordKey, f64),
    {
        let mut fact_rescore = self.conn.prepare_cached(
            "SELECT mv.vector
             FROM memory_vectors mv
             JOIN facts f ON f.id = mv.record_id
             WHERE mv.record_type = 'fact'
               AND mv.record_id = ?1
               AND mv.dim = ?2
               AND (?3 IS NULL OR f.layer = ?3)
               AND (?4 IS NULL OR f.corpus = ?4)
               AND (?5 IS NULL OR (f.valid_from <= ?5 AND (f.valid_until IS NULL OR f.valid_until > ?5)))",
        )?;
        let mut ep_rescore = self.conn.prepare_cached(
            "SELECT mv.vector
             FROM memory_vectors mv
             JOIN episodes e ON e.id = mv.record_id
             WHERE mv.record_type = 'episode'
               AND mv.record_id = ?1
               AND mv.dim = ?2
               AND (?3 IS NULL OR e.layer = ?3)
               AND (?4 IS NULL OR e.corpus = ?4)",
        )?;
        let mut matched = 0usize;
        for key in keys {
            match key {
                RecordKey::Fact(fid) => {
                    let mut rows = fact_rescore.query(params![fid, dim, layer, corpus, as_of])?;
                    if let Some(row) = rows.next()? {
                        let blob = row.get_ref(0)?.as_blob()?;
                        if let Some(sim) = cosine_similarity_le_bytes(qvec, blob) {
                            on_score(RecordKey::Fact(fid), sim);
                            matched += 1;
                        }
                    }
                }
                RecordKey::Episode(eid) => {
                    let mut rows = ep_rescore.query(params![eid, dim, layer, corpus])?;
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
        search::validate_query(query)?;
        let as_of_canon = as_of
            .map(|ts| validate_timestamp(ts, "as_of"))
            .transpose()?;
        let as_of = as_of_canon.as_deref();
        if limit == 0 {
            return Ok(Vec::new());
        }
        let capped_limit = limit.min(100);
        let pool_cap = (capped_limit.max(50) * 5).clamp(250, 1000);
        let pool_limit = pool_cap as i64;
        let fts_query = sanitize_fts5_query(query);
        let valid_qvec = query_vector.filter(|v| !v.is_empty() && v.iter().all(|x| x.is_finite()));

        if fts_query.is_none() && valid_qvec.is_none() {
            return Ok(Vec::new());
        }

        // 1. Lexical BM25 branch across the ENTIRE filtered corpus via FTS5.
        let mut lexical_scored: Vec<(RecordKey, f64)> = Vec::new();
        if let Some(ref fts_q) = fts_query {
            let mut fact_stmt = self.conn.prepare(
                "SELECT f.id, -bm25(facts_fts) AS bm25_score
                 FROM facts_fts
                 JOIN facts f ON f.id = facts_fts.rowid
                 WHERE facts_fts MATCH ?1
                   AND (?2 IS NULL OR f.layer = ?2)
                   AND (?3 IS NULL OR f.corpus = ?3)
                   AND (?4 IS NULL OR (f.valid_from <= ?4 AND (f.valid_until IS NULL OR f.valid_until > ?4)))
                 ORDER BY bm25(facts_fts), f.id
                 LIMIT ?5",
            )?;
            let fact_rows = fact_stmt
                .query_map(params![fts_q, layer, corpus, as_of, pool_limit], |r| {
                    Ok((RecordKey::Fact(r.get(0)?), r.get::<_, f64>(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            lexical_scored.extend(fact_rows);

            let mut ep_stmt = self.conn.prepare(
                "SELECT e.id, -bm25(episodes_fts) AS bm25_score
                 FROM episodes_fts
                 JOIN episodes e ON e.id = episodes_fts.rowid
                 WHERE episodes_fts MATCH ?1
                   AND (?2 IS NULL OR e.layer = ?2)
                   AND (?3 IS NULL OR e.corpus = ?3)
                 ORDER BY bm25(episodes_fts), e.id
                 LIMIT ?4",
            )?;
            let ep_rows = ep_stmt
                .query_map(params![fts_q, layer, corpus, pool_limit], |r| {
                    Ok((RecordKey::Episode(r.get(0)?), r.get::<_, f64>(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            lexical_scored.extend(ep_rows);
        }
        lexical_scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        let mut lexical_ranks: HashMap<RecordKey, usize> = HashMap::new();
        for (idx, (key, _)) in lexical_scored.iter().enumerate() {
            lexical_ranks.entry(*key).or_insert(idx + 1);
        }

        // 2. Streaming O(K)-memory vector cosine scan (zero full-table BLOB collect, zero hard cosine cutoff).
        let mut top_heap: BinaryHeap<MinScored> = BinaryHeap::with_capacity(pool_cap + 1);
        let mut lexical_vec_scores: HashMap<RecordKey, f64> = HashMap::new();
        if let Some(qvec) = valid_qvec {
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
                            || (cand.score.total_cmp(&worst.score).is_eq() && cand.key < worst.key))
                    {
                        top_heap.pop();
                        top_heap.push(cand);
                    }
                }
            };

            const ANN_MIN_VECTORS: i64 = 512;
            let fp = self.vector_fingerprint(dim).unwrap_or((0, 0, 0));
            let has_filters = layer.is_some() || corpus.is_some() || as_of.is_some();
            let mut used_ann = false;

            // Prefer compiled disk-backed .tseg ANN segment + live delta overlay when present
            // for the active (model, dim). Falls back seamlessly to in-RAM AnnIndex or SQLite scan.
            if let Some((manifest, seg_path)) = self.find_disk_ann_manifest_for_dim(qvec.len()) {
                let has_other_model: bool = self
                    .conn
                    .query_row(
                        "SELECT EXISTS(SELECT 1 FROM memory_vectors WHERE dim = ?1 AND model != ?2 LIMIT 1)",
                        params![dim, manifest.model],
                        |r| r.get(0),
                    )
                    .unwrap_or(false);
                if !has_other_model
                    && let Ok(cached) = DiskAnnRegistry::get_or_open(
                        &self.db_path,
                        &manifest,
                        &seg_path,
                        DISK_ANN_CACHE_RAM_BYTES,
                    )
                    && self
                        .sync_disk_ann_delta(&cached, &manifest.model, manifest.dim)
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
                            .search_with_params(
                                qvec,
                                disk_top_k,
                                crate::ann_disk::DiskSearchParams::default(),
                            )
                            .map(|hits| (total_indexed, hits))
                    };
                    if let Ok((total_indexed, disk_hits)) = search_outcome {
                        let mut fact_check = self.conn.prepare(
                            "SELECT 1
                             FROM facts f
                             WHERE f.id = ?1
                               AND (?2 IS NULL OR f.layer = ?2)
                               AND (?3 IS NULL OR f.corpus = ?3)
                               AND (?4 IS NULL OR (f.valid_from <= ?4 AND (f.valid_until IS NULL OR f.valid_until > ?4)))",
                        )?;
                        let mut ep_check = self.conn.prepare(
                            "SELECT 1
                             FROM episodes e
                             WHERE e.id = ?1
                               AND (?2 IS NULL OR e.layer = ?2)
                               AND (?3 IS NULL OR e.corpus = ?3)",
                        )?;
                        let mut matched_filtered = 0usize;
                        let mut disk_scored_keys: HashSet<RecordKey> = HashSet::new();
                        for hit in disk_hits {
                            let Some(key) = unpack_disk_record_id(hit.record_id) else {
                                continue;
                            };
                            let passes = match key {
                                RecordKey::Fact(fid) => fact_check
                                    .query_row(params![fid, layer, corpus, as_of], |_| Ok(()))
                                    .optional()?
                                    .is_some(),
                                RecordKey::Episode(eid) => ep_check
                                    .query_row(params![eid, layer, corpus], |_| Ok(()))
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
                                dim,
                                layer,
                                corpus,
                                as_of,
                                &mut consider,
                            )?;
                        }

                        if total_indexed > 0
                            && (!has_filters || matched_filtered >= capped_limit)
                        {
                            used_ann = true;
                        }
                    }
                }
            }

            // Use in-RAM ANN whenever no disk segment is active and at least ANN_MIN_VECTORS exist.
            let likely_large = fp.0 >= ANN_MIN_VECTORS || fp.1 >= ANN_MIN_VECTORS;
            if !used_ann && likely_large
                && let Ok(ann_arc) = crate::ann::AnnRegistry::get_or_load(
                    &self.db_path,
                    qvec.len(),
                    "",
                    fp,
                    |ann| {
                        let cnt: i64 = self
                            .conn
                            .query_row(
                                "SELECT COUNT(*) FROM memory_vectors WHERE dim = ?1",
                                params![dim],
                                |r| r.get(0),
                            )
                            .unwrap_or(0);
                        if cnt < 0 || cnt as usize > crate::ann::MAX_ANN_VECTORS {
                            anyhow::bail!("memory_vectors count exceeds MAX_ANN_VECTORS");
                        }
                        ann.reserve(cnt as usize);
                        let mut load_stmt = self.conn.prepare(
                            "SELECT record_type, record_id, vector FROM memory_vectors WHERE dim = ?1",
                        )?;
                        let mut rows = load_stmt.query(params![dim])?;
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
                                anyhow::bail!("memory_vectors exceeded MAX_ANN_VECTORS during load");
                            }
                            ann.upsert_le_bytes((ktype, rid), blob);
                        }
                        Ok(())
                    },
                ) {
                    let oversample = if has_filters {
                        (pool_cap * 8).clamp(512, 2048)
                    } else {
                        (pool_cap * 2).clamp(256, 1024)
                    };
                    let (ann_len, ann_cands) = {
                        let guard = ann_arc
                            .read()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        (guard.len(), guard.search_candidates(qvec, pool_cap, oversample))
                    };

                    // Exact f32 SQLite rescoring for ANN candidates (with metadata/temporal filters).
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
                        dim,
                        layer,
                        corpus,
                        as_of,
                        &mut |k, sim| {
                            ann_scored_keys.insert(k);
                            consider(k, sim);
                        },
                    )?;
                    // Also exact-rescore any lexical hits so exact lexical IDs retain their vector score.
                    if !lexical_ranks.is_empty() {
                        let missing_lexical = lexical_ranks
                            .keys()
                            .copied()
                            .filter(|k| !ann_scored_keys.contains(k));
                        self.rescore_record_keys_exact(
                            missing_lexical,
                            qvec,
                            dim,
                            layer,
                            corpus,
                            as_of,
                            &mut consider,
                        )?;
                    }
                    // If selective metadata filters eliminated almost all ANN candidates,
                    // fall back to exact filtered SQLite streaming scan so zero valid hits are missed.
                    if ann_len > 0 && (!has_filters || matched_filtered >= capped_limit) {
                        used_ann = true;
                    }
            }

            if !used_ann {
                {
                    let mut fvec_stmt = self.conn.prepare(
                        "SELECT mv.record_id, mv.vector
                         FROM memory_vectors mv
                         JOIN facts f ON f.id = mv.record_id
                         WHERE mv.record_type = 'fact'
                           AND mv.dim = ?1
                           AND (?2 IS NULL OR f.layer = ?2)
                           AND (?3 IS NULL OR f.corpus = ?3)
                           AND (?4 IS NULL OR (f.valid_from <= ?4 AND (f.valid_until IS NULL OR f.valid_until > ?4)))",
                    )?;
                    let mut rows = fvec_stmt.query(params![dim, layer, corpus, as_of])?;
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
                         JOIN episodes e ON e.id = mv.record_id
                         WHERE mv.record_type = 'episode'
                           AND mv.dim = ?1
                           AND (?2 IS NULL OR e.layer = ?2)
                           AND (?3 IS NULL OR e.corpus = ?3)",
                    )?;
                    let mut rows = evec_stmt.query(params![dim, layer, corpus])?;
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

        for (key, rrf) in pre_scored.into_iter().take(hydrate_cap) {
            match key {
                RecordKey::Fact(fid) => {
                    if let Some(f) = self.get_fact_filtered(fid, layer, corpus, as_of)? {
                        let status_mult = if f.status == "superseded" && as_of.is_none() {
                            0.25
                        } else {
                            1.0
                        };
                        let score = rrf * f.confidence * f.retention * status_mult;
                        stage1_fact_ids.insert(f.id);
                        let date_anchor = crate::cognitive::explicit_valid_from(
                            &f.valid_from,
                            &f.ingested_at,
                        );
                        let resolved_dates = crate::cognitive::resolve_relative_dates_opt(
                            &f.statement,
                            date_anchor,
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
                            "retention": f.retention,
                            "access_count": f.access_count + 1,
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
                    if let Some(ep) = self.get_episode_filtered(eid, layer, corpus)? {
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
            as_of,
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
            all_hits.push((
                RecordKey::Fact(f.id),
                score,
                json!({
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
                    "retention": f.retention,
                    "access_count": f.access_count + 1,
                    "retrieval_mode": retrieval_mode,
                    "graph_expanded": true,
                    "hop_distance": hop_distance
                }),
            ));
        }

        all_hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let final_hits: Vec<(RecordKey, Value)> = all_hits
            .into_iter()
            .take(capped_limit)
            .map(|(k, _, v)| (k, v))
            .collect();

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

        Ok(final_hits.into_iter().map(|(_, v)| v).collect())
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
        }
        let fact_vecs: Vec<FactVecRow> = {
            let mut stmt = self.conn.prepare(
                "SELECT f.id, f.layer, f.corpus, f.valid_from, f.supersedes_fact_id,
                        mv.model, mv.dim, mv.vector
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
                    for newer in &group[(i + 1)..] {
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
                            if let Some(ref tx) = tx {
                                tx.execute(
                                    "UPDATE facts SET status = 'superseded', valid_until = COALESCE(valid_until, ?1)
                                     WHERE id = ?2 AND layer = ?3 AND corpus = ?4 AND status = 'active'",
                                    params![newer.valid_from, older.id, newer.layer, newer.corpus],
                                )?;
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
                        if let Some(ref tx) = tx {
                            let changed = tx.execute(
                                "UPDATE facts SET status = 'superseded', valid_until = COALESCE(valid_until, ?1)
                                 WHERE id = ?2 AND layer = ?3 AND corpus = ?4 AND status = 'active'",
                                params![newer.valid_from, older.id, newer.layer, newer.corpus],
                            )?;
                            if changed == 1 {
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

    /// List pinned Letta/MemGPT-style Core Memory Blocks filtered by optional namespace / block_key.
    /// Return `(sessions_total, corpus_tokens_est)` for the given optional `layer`/`corpus` scope.
    /// `sessions_total` counts stored episodes; `corpus_tokens_est` estimates raw tokens across
    /// active facts plus episodes without child facts (`ceil(chars / 4)`).
    pub fn corpus_footprint(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
    ) -> Result<(usize, usize)> {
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
        Ok((sessions_total_i64.max(0) as usize, est_tok))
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
            matches!(status, "active" | "superseded" | "draft"),
            "status must be active, superseded, or draft"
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
            let updated = tx.execute(
                "UPDATE facts SET status = 'superseded', valid_until = COALESCE(valid_until, ?1)
                 WHERE id = ?2 AND layer = ?3 AND corpus = ?4",
                params![valid_from, old_id, layer, corpus],
            )?;
            ensure!(
                updated == 1,
                "supersedes_fact_id {old_id} not found in layer '{layer}' corpus '{corpus}'"
            );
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
        let date_anchor = crate::cognitive::explicit_valid_from(valid_from, now);
        let fts_text = crate::cognitive::fts_date_enrichment_opt(statement, date_anchor);
        tx.execute(
            "INSERT INTO facts_fts(rowid, statement) VALUES (?1, ?2)",
            params![id, fts_text],
        )?;

        let triple_info = Self::index_fact_entities_and_triple_on(
            tx, id, statement, subject, predicate, object, aliases,
        )?;

        let mut final_supersedes = supersedes_fact_id;
        if auto_supersede
            && status == "active"
            && let Some((subj_id, subj_canon, pred, new_obj)) = triple_info
        {
            let new_obj_cmp = normalize_object_compare(&new_obj);
            let candidates: Vec<(i64, String, String)> = {
                let mut stmt = tx.prepare(
                    "SELECT f.id, f.valid_from, t.object_value
                     FROM fact_triples t
                     JOIN facts f ON f.id = t.fact_id
                     WHERE t.subject_entity_id = ?1
                       AND t.predicate = ?2
                       AND f.layer = ?3
                       AND f.corpus = ?4
                       AND f.status = 'active'
                       AND f.id != ?5
                     ORDER BY f.valid_from DESC, f.id DESC",
                )?;
                stmt.query_map(params![subj_id, pred, layer, corpus, id], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            };

            let mut newest_superseded: Option<i64> = None;
            for (old_id, old_valid_from, old_obj) in candidates {
                if normalize_object_compare(&old_obj) == new_obj_cmp || old_valid_from.as_str() > valid_from {
                    continue;
                }
                tx.execute(
                    "UPDATE facts SET status = 'superseded', valid_until = COALESCE(valid_until, ?1)
                     WHERE id = ?2 AND layer = ?3 AND corpus = ?4",
                    params![valid_from, old_id, layer, corpus],
                )?;
                if newest_superseded.is_none() {
                    newest_superseded = Some(old_id);
                }
                Self::record_audit_on(
                    tx,
                    "consolidation_supersede",
                    layer,
                    corpus,
                    &format!("fact:{id}"),
                    &format!(
                        "Auto-superseded conflicting fact:{old_id} on ({subj_canon} {pred}: '{old_obj}' -> '{new_obj}')"
                    ),
                )?;
            }
            if final_supersedes.is_none()
                && let Some(old_id) = newest_superseded
            {
                tx.execute(
                    "UPDATE facts SET supersedes_fact_id = ?1 WHERE id = ?2",
                    params![old_id, id],
                )?;
                final_supersedes = Some(old_id);
            }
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
            status: status.to_string(),
            citation: format!("episode:{episode_id}#fact:{id}"),
            valid_from: valid_from.to_string(),
            valid_until: valid_until.map(ToString::to_string),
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
                !ep.content.trim().is_empty() && ep.content.chars().count() <= MAX_CONTENT_CHARS,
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

        for (ep_idx, ep_in) in req.episodes.iter().enumerate() {
            let title = ep_in.title.trim();
            let content = ep_in.content.trim();
            let source = if ep_in.source.trim().is_empty() {
                "api"
            } else {
                ep_in.source.trim()
            };
            tx.execute(
                "INSERT OR IGNORE INTO layers(name, created_at) VALUES (?1, ?2)",
                params![ep_in.layer, now],
            )?;
            tx.execute(
                "INSERT INTO episodes(layer, corpus, title, content, source, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![ep_in.layer, ep_in.corpus, title, content, source, now],
            )?;
            let ep_id = tx.last_insert_rowid();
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
        if let Some(emb) = embedder
            && emb.has_endpoints()
            && !model.trim().is_empty()
        {
            let mut expected_dim = self.model_dimension(model);
            let mut record_meta: Vec<(&str, i64)> =
                Vec::with_capacity(created_episodes.len() + created_facts.len());
            let mut owned_texts: Vec<String> =
                Vec::with_capacity(created_episodes.len() + created_facts.len());
            for ep in &created_episodes {
                record_meta.push(("episode", ep.id));
                owned_texts.push(format!("{}
{}", ep.title, ep.content));
            }
            for fact in &created_facts {
                record_meta.push(("fact", fact.id));
                owned_texts.push(fact.statement.clone());
            }
            let text_refs: Vec<&str> = owned_texts.iter().map(String::as_str).collect();
            let embedded_vecs = emb.embed_batch(&text_refs, expected_dim);
            let mut to_store: Vec<(&str, i64, Vec<f32>)> = Vec::with_capacity(record_meta.len());
            for ((rtype, rid), maybe_vec) in record_meta.into_iter().zip(embedded_vecs) {
                if let Some(vec) = maybe_vec {
                    expected_dim = Some(vec.len());
                    to_store.push((rtype, rid, vec));
                }
            }
            if !to_store.is_empty() {
                let refs: Vec<(&str, i64, &str, &[f32])> = to_store
                    .iter()
                    .map(|(rt, id, v)| (*rt, *id, model, v.as_slice()))
                    .collect();
                vectors_embedded += self.set_vectors_batch(&refs).unwrap_or(0);
                vectors_embedded += self
                    .embed_missing_entities(emb, model, 128, expected_dim)
                    .unwrap_or(0);
            }
        }

        Ok(json!({
            "ok": true,
            "episodes_created": created_episodes.len(),
            "facts_created": created_facts.len(),
            "vectors_embedded": vectors_embedded,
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
/// `blended = weight * rerank_norm + (1 - weight) * rrf_norm`. Hits the reranker did
/// not score receive `rerank_norm = 0.0`. Hits are returned sorted by blended score
/// (ties broken by original Stage-1 rank), annotated with `rerank_score` (raw, only
/// when scored), `rrf_norm`, `rerank_norm`, and `blended_score`.
///
/// This keeps strong Stage-1 evidence (for example the second event of a temporal
/// question) from being buried when the cross-encoder scores it slightly lower, while
/// `weight = 1.0` reproduces pure rerank order and `weight = 0.0` keeps Stage-1 order.
pub fn blend_rerank_scores(
    hits: Vec<Value>,
    ranked: &[crate::rerank::RerankCandidate],
    weight: f64,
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
            .list_facts(Some("semantic"), Some("dedup"), None, None, 10)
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

        let pure = blend_rerank_scores(hits.clone(), &ranked, 1.0);
        assert_eq!(ids(&pure), vec![1, 3, 2]);

        let blended = blend_rerank_scores(hits.clone(), &ranked, DEFAULT_RERANK_BLEND_WEIGHT);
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

        let stage1_only = blend_rerank_scores(hits, &ranked, 0.0);
        assert_eq!(ids(&stage1_only), vec![1, 2, 3]);
    }

    #[test]
    fn rerank_blend_lets_decisive_rerank_promote_and_handles_unscored_hits() {
        // Decisive rerank win: C is the clear cross-encoder winner and is promoted.
        let hits = vec![blend_hit(1, 0.0320), blend_hit(2, 0.0300), blend_hit(3, 0.0290)];
        let ranked = vec![rc(2, 9.0), rc(0, 1.0), rc(1, 0.5)];
        let blended = blend_rerank_scores(hits, &ranked, DEFAULT_RERANK_BLEND_WEIGHT);
        assert_eq!(ids(&blended)[0], 3);

        // Unscored hit gets rerank_norm 0 and no raw rerank_score; out-of-range,
        // duplicate, and non-finite rerank entries are ignored.
        let hits = vec![blend_hit(1, 0.03), blend_hit(2, 0.02), blend_hit(3, 0.01)];
        let ranked = vec![rc(1, 2.0), rc(1, 9.0), rc(0, 1.0), rc(7, 4.0), rc(2, f64::NAN)];
        let blended = blend_rerank_scores(hits, &ranked, DEFAULT_RERANK_BLEND_WEIGHT);
        let third = blended.iter().find(|h| h["id"] == 3).unwrap();
        assert_eq!(third["rerank_norm"].as_f64().unwrap(), 0.0);
        assert!(third.get("rerank_score").is_none());
        let second = blended.iter().find(|h| h["id"] == 2).unwrap();
        assert_eq!(second["rerank_score"].as_f64().unwrap(), 2.0);

        // Empty and NaN weight inputs are safe.
        assert!(blend_rerank_scores(Vec::new(), &ranked, 0.65).is_empty());
        let one = blend_rerank_scores(vec![blend_hit(9, 0.5)], &[], f64::NAN);
        assert_eq!(one[0]["rrf_norm"].as_f64().unwrap(), 1.0);
        assert!((one[0]["blended_score"].as_f64().unwrap() - 0.35).abs() < 1e-12);
    }
}
