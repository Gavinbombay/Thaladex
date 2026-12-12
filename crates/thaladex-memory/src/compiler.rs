use crate::{
    config::Config,
    embedding::Embedder,
    index,
    memory::{self, MemoryStore},
    redaction, rerank,
    scenes::ProactiveContextSignals,
    search,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

pub const DEFAULT_TOKEN_BUDGET: usize = 2048;
pub const MIN_TOKEN_BUDGET: usize = 64;
pub const MAX_TOKEN_BUDGET: usize = 65_536;
pub const DEFAULT_DIVERSITY_LAMBDA: f64 = 0.72;
pub const DEFAULT_MAX_CANDIDATES: usize = 60;
pub const MAX_CANDIDATES_CAP: usize = 200;

/// Token-set Jaccard similarity at or above this threshold classifies a candidate
/// as a near-duplicate of an already selected item (`why_dropped == "redundant"`).
pub const REDUNDANCY_JACCARD_THRESHOLD: f64 = 0.80;
pub const EXCLUDE_JACCARD_THRESHOLD: f64 = 0.80;
pub const MAX_EXCLUDE_ITEMS: usize = 256;
pub const MAX_EXCLUDE_TEXT_CHARS: usize = 8192;
pub const MIN_EXCLUDE_HASH_PREFIX_LEN: usize = 8;

/// Source group tag for pre-calibrated proactive signals (foresight, scenes,
/// trajectories). Their `raw_score` is already a deterministic value in `[0.0, 1.0]`.
pub const PROACTIVE_SOURCE_GROUP: &str = "proactive";

/// Upper bound on matched items harvested per proactive signal kind.
pub const MAX_PROACTIVE_SIGNALS_PER_KIND: usize = 50;

/// Maximum number of trajectory steps rendered into a compiled candidate.
const MAX_TRAJECTORY_STEPS_RENDERED: usize = 12;

/// Selective neighbor expansion: only the top-N highest-scoring active fact hits are
/// expanded with their +-1 sibling turns, keeping packs lean on long dialogues.
pub const MAX_NEIGHBOR_EXPANSIONS: usize = 4;

/// Default reader profile when `reader_profile` is omitted from `/v1/context/compile`.
pub const DEFAULT_READER_PROFILE: &str = "standard";

/// Maximum accepted character length for `reader_model`.
pub const MAX_READER_MODEL_CHARS: usize = 256;

/// Default smooth multiplicative decay per already-selected item from the same
/// source episode (`0.88^count`), balancing multi-session spread with single-session
/// coherence without hard lock-out.
pub const DEFAULT_EPISODE_DECAY: f64 = 0.88;

/// Default relative relevance floor for the `"standard"` (30B+ Instruct) profile.
/// Disabled (`0.0`) so multi-hop secondary turns are never pruned away.
pub const DEFAULT_MIN_SCORE_RATIO: f64 = 0.0;

/// Default relative relevance floor for the `"thinking"` (reasoning model) profile.
pub const THINKING_MIN_SCORE_RATIO: f64 = 0.28;

/// Default relative relevance floor for the `"small"` (<= 14B model) profile.
pub const SMALL_MIN_SCORE_RATIO: f64 = 0.25;

/// Safety minimum number of MMR items kept before `min_score_ratio` stops packing early.
pub const DEFAULT_MIN_ITEMS: usize = 5;

fn default_token_budget() -> usize {
    DEFAULT_TOKEN_BUDGET
}

fn default_diversity_lambda() -> f64 {
    DEFAULT_DIVERSITY_LAMBDA
}

fn default_true() -> bool {
    true
}

fn default_max_candidates() -> usize {
    DEFAULT_MAX_CANDIDATES
}

fn default_min_items() -> Option<usize> {
    Some(DEFAULT_MIN_ITEMS)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PackFormat {
    Markdown,
    Json,
    Xml,
    /// Lean framing for readers: one `[n] text` entry per selected item,
    /// without headers, citations, or per-item metadata.
    #[default]
    Compact,
}

impl PackFormat {
    /// Parse a case-insensitive pack format label (`compact`, `markdown`, `xml`, `json`).
    pub fn parse_label(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "compact" => Some(Self::Compact),
            "markdown" | "md" => Some(Self::Markdown),
            "xml" => Some(Self::Xml),
            "json" => Some(Self::Json),
            _ => None,
        }
    }
}

/// Configurable length normalization strategy inside MMR context packing (`A6` / `V05-R01`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LengthPenaltyMode {
    /// Current v0.3.3 / v0.4.0 gentle sublinear penalty: `(1 + tokens / 256)^0.25`.
    #[default]
    #[serde(alias = "current", alias = "v04")]
    CurrentV04,
    /// Legacy v0.3.2 tighter penalty: `(1 + tokens / 64)^0.5`.
    #[serde(alias = "legacy", alias = "v032")]
    LegacyV032,
    /// Deterministic zero-LLM query-intent gated penalty: uses `LegacyV032` for
    /// factual, multi-hop, temporal, and open-domain queries, and `CurrentV04` for
    /// long-evidence, table, behavioral, enumeration, and list-all queries.
    #[serde(alias = "intent", alias = "auto")]
    IntentGated,
}

impl LengthPenaltyMode {
    /// Parse a case-insensitive mode label (used by env/config overrides).
    pub fn parse_label(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "current_v04" | "current" | "v04" | "v0.4" | "v0.4.0" => Some(Self::CurrentV04),
            "legacy_v032" | "legacy" | "v032" | "v0.3.2" => Some(Self::LegacyV032),
            "intent_gated" | "intent" | "auto" => Some(Self::IntentGated),
            _ => None,
        }
    }
}

/// Deterministic zero-LLM query intent classifier for `LengthPenaltyMode::IntentGated`.
///
/// Returns `LengthPenaltyMode::CurrentV04` (relaxed `(1 + t/256)^0.25`) for queries that
/// require long-evidence retention (enumerations, list-all, tables, rubrics, behavioral
/// records, structured checklists, or long multi-constraint prompts), and
/// `LengthPenaltyMode::LegacyV032` (tighter `(1 + t/64)^0.5`) for concise factual,
/// multi-hop, temporal, and open-domain QA queries where packing density matters most.
pub fn classify_length_penalty_intent(query: &str) -> LengthPenaltyMode {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return LengthPenaltyMode::LegacyV032;
    }

    // Long multi-constraint prompts or multi-line structured instructions benefit from
    // retaining full long-form evidence chunks rather than aggressively penalizing length.
    let word_count = trimmed.split_whitespace().count();
    let non_empty_lines = trimmed.lines().filter(|l| !l.trim().is_empty()).count();
    if word_count > 60 || non_empty_lines >= 4 {
        return LengthPenaltyMode::CurrentV04;
    }

    let lower = trimmed.to_ascii_lowercase();
    const LONG_EVIDENCE_PHRASES: &[&str] = &[
        "list all",
        "all of the",
        "full list",
        "complete list",
        "summarize all",
        "compare all",
        "count all",
        "how many times",
        "chronological order",
        "timeline of all",
        "all tasks",
        "all items",
        "all steps",
        "all rules",
        "all constraints",
        "all requirements",
        "step-by-step",
        "step by step",
        "compare and contrast",
        "in detail",
        "detailed breakdown",
        "full log",
        "behavior pattern",
        "behavioral pattern",
        "behavioral record",
        "markdown table",
    ];
    if LONG_EVIDENCE_PHRASES.iter().any(|p| lower.contains(p)) {
        return LengthPenaltyMode::CurrentV04;
    }

    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    const LONG_EVIDENCE_TOKENS: &[&str] = &[
        "enumerate",
        "every",
        "table",
        "tables",
        "tabular",
        "csv",
        "schema",
        "rubric",
        "checklist",
        "policy",
        "policies",
        "specification",
        "procedure",
        "workflow",
        "behavioral",
        "behavioural",
        "transcript",
        "matrix",
    ];
    if tokens.iter().any(|t| LONG_EVIDENCE_TOKENS.contains(t)) {
        return LengthPenaltyMode::CurrentV04;
    }

    LengthPenaltyMode::LegacyV032
}

/// Resolve any `LengthPenaltyMode` (including `IntentGated`) to its concrete penalty curve
/// (`CurrentV04` or `LegacyV032`) for a specific query.
pub fn resolve_length_penalty_mode(mode: LengthPenaltyMode, query: &str) -> LengthPenaltyMode {
    match mode {
        LengthPenaltyMode::CurrentV04 => LengthPenaltyMode::CurrentV04,
        LengthPenaltyMode::LegacyV032 => LengthPenaltyMode::LegacyV032,
        LengthPenaltyMode::IntentGated => classify_length_penalty_intent(query),
    }
}

/// Resolved reader-model profile supplying default packing thresholds when a
/// request omits explicit overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReaderProfile {
    /// 30B+ Instruct readers: no relevance floor pruning (`min_score_ratio = 0.0`).
    Standard,
    /// Reasoning / thinking readers: trims low-relevance tail (`min_score_ratio = 0.28`).
    Thinking,
    /// Small readers (<= 14B): trims distracting tail (`min_score_ratio = 0.25`).
    Small,
}

/// Profile-derived defaults before request-level explicit overrides are applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileDefaults {
    pub profile: ReaderProfile,
    pub min_score_ratio: f64,
    pub episode_decay: f64,
    pub pack_format: PackFormat,
}

/// Effective packing options after resolving `reader_profile` / `reader_model`
/// and applying any explicit per-request overrides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedCompileOptions {
    pub profile: ReaderProfile,
    pub min_score_ratio: f64,
    pub episode_decay: f64,
    pub min_items: usize,
    pub pack_format: PackFormat,
    pub length_penalty_mode: LengthPenaltyMode,
}

fn classify_reader_model(model: &str) -> ReaderProfile {
    let lower = model.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return ReaderProfile::Standard;
    }
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();

    let is_thinking = lower.contains("think")
        || lower.contains("qwq")
        || tokens.iter().any(|t| matches!(*t, "r1" | "o1" | "o3"));
    if is_thinking {
        return ReaderProfile::Thinking;
    }

    let is_small = tokens
        .iter()
        .any(|t| matches!(*t, "3b" | "4b" | "7b" | "8b" | "9b" | "12b" | "14b"));
    if is_small {
        return ReaderProfile::Small;
    }

    ReaderProfile::Standard
}

/// Resolve `reader_profile` (`"small" | "standard" | "thinking" | "auto"`, default
/// `"standard"`) and optional `reader_model` into concrete packing defaults.
pub fn resolve_reader_profile(
    reader_profile: Option<&str>,
    reader_model: Option<&str>,
) -> Result<ProfileDefaults> {
    if let Some(model) = reader_model
        && model.chars().count() > MAX_READER_MODEL_CHARS
    {
        anyhow::bail!(
            "reader_model exceeds maximum length of {MAX_READER_MODEL_CHARS} characters"
        );
    }

    let raw = reader_profile
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_READER_PROFILE);

    let profile = match raw.to_ascii_lowercase().as_str() {
        "standard" => ReaderProfile::Standard,
        "thinking" => ReaderProfile::Thinking,
        "small" => ReaderProfile::Small,
        "auto" => reader_model
            .map(classify_reader_model)
            .unwrap_or(ReaderProfile::Standard),
        other => anyhow::bail!(
            "invalid reader_profile {other}: expected one of small, standard, thinking, auto"
        ),
    };

    let min_score_ratio = match profile {
        ReaderProfile::Standard => DEFAULT_MIN_SCORE_RATIO,
        ReaderProfile::Thinking => THINKING_MIN_SCORE_RATIO,
        ReaderProfile::Small => SMALL_MIN_SCORE_RATIO,
    };

    Ok(ProfileDefaults {
        profile,
        min_score_ratio,
        episode_decay: DEFAULT_EPISODE_DECAY,
        pack_format: PackFormat::Compact,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileRequest {
    pub query: String,
    #[serde(default = "default_token_budget")]
    pub token_budget: usize,
    #[serde(default = "default_diversity_lambda")]
    pub diversity_lambda: f64,
    #[serde(default)]
    pub as_of: Option<String>,
    #[serde(default)]
    pub layer: Option<String>,
    #[serde(default)]
    pub corpus: Option<String>,
    #[serde(default = "default_true")]
    pub include_core_blocks: bool,
    #[serde(default = "default_true")]
    pub include_vault: bool,
    /// Include matched open Foresight States (`kind == "foresight"`).
    #[serde(default = "default_true")]
    pub include_foresight: bool,
    /// Include matched thematic Memory Scenes (`kind == "scene"`).
    #[serde(default = "default_true")]
    pub include_scenes: bool,
    /// Include matched Procedural Agent Trajectories (`kind == "trajectory"`).
    #[serde(default = "default_true")]
    pub include_trajectories: bool,
    /// Expand top matched facts with immediate +-1 sibling turns from the same
    /// episode so dialogue pronouns and multi-turn exchanges retain context.
    #[serde(default = "default_true")]
    pub expand_neighbors: bool,
    /// Optional reader-model profile (`"small" | "standard" | "thinking" | "auto"`,
    /// default `"standard"`). Supplies defaults for `min_score_ratio`, `episode_decay`,
    /// and `pack_format` whenever those fields are omitted.
    #[serde(default)]
    pub reader_profile: Option<String>,
    /// Optional reader model name inspected when `reader_profile` is `"auto"`.
    #[serde(default)]
    pub reader_model: Option<String>,
    /// Optional explicit soft cap on selected memory items per source episode.
    /// `None` or `0` disables hard deferral and relies on smooth `episode_decay`.
    #[serde(default)]
    pub max_per_episode: Option<usize>,
    /// Smooth multiplicative diminishing-return factor applied per already-selected
    /// item from the same episode (`decay^count`, profile default `0.88`, `1.0` disables decay).
    #[serde(default)]
    pub episode_decay: Option<f64>,
    /// Optional relative relevance floor in `(0.0, 1.0]`. Once `min_items` non-pinned
    /// candidates are selected, remaining candidates with
    /// `score < top_score * min_score_ratio` are dropped with `below_relevance_floor`.
    /// When omitted (`None`), uses the resolved `reader_profile` default (`0.0` for
    /// `"standard"`, `0.28` for `"thinking"`, `0.25` for `"small"`). Explicit `0.0`
    /// disables the floor on any profile.
    #[serde(default)]
    pub min_score_ratio: Option<f64>,
    /// Safety floor on selected MMR items before `min_score_ratio` stops packing early
    /// (default `5`).
    #[serde(default = "default_min_items")]
    pub min_items: Option<usize>,
    #[serde(default = "default_max_candidates")]
    pub max_candidates: usize,
    #[serde(default)]
    pub pack_format: PackFormat,
    /// Optional Stage-2 reranker mode override (`"off" | "rust_heuristic" | "external" | "combined"`).
    #[serde(default)]
    pub rerank_mode: Option<crate::config::RerankMode>,
    /// Optional length normalization mode (`"current_v04" | "legacy_v032" | "intent_gated"`).
    /// When omitted (`None`), falls back to env/config default (`current_v04`).
    #[serde(default)]
    pub length_penalty_mode: Option<LengthPenaltyMode>,
    /// Optional SHA-256 hex hashes (full 64-char or >= 8-char prefixes) of normalized
    /// active-tail turn text to exclude before MMR packing.
    #[serde(default)]
    pub exclude_hashes: Vec<String>,
    /// Optional raw active-tail turn texts to exclude before MMR packing via exact
    /// normalized text match or Jaccard >= 0.80 token overlap.
    #[serde(default)]
    pub exclude_texts: Vec<String>,
    /// Optional explicit token budget cap for pinned `memory_blocks` (`W2-A4`).
    /// When `None`, preserves the default 75% core-block cap (or 100% if no MMR items exist).
    #[serde(default)]
    pub max_core_block_tokens: Option<usize>,
}

impl CompileRequest {
    /// Resolve effective packing options from `reader_profile` / `reader_model`,
    /// letting explicit request fields always override profile defaults.
    pub fn resolve_options(&self) -> Result<ResolvedCompileOptions> {
        let defaults = resolve_reader_profile(
            self.reader_profile.as_deref(),
            self.reader_model.as_deref(),
        )?;
        Ok(ResolvedCompileOptions {
            profile: defaults.profile,
            min_score_ratio: self.min_score_ratio.unwrap_or(defaults.min_score_ratio),
            episode_decay: self.episode_decay.unwrap_or(defaults.episode_decay),
            min_items: self.min_items.unwrap_or(DEFAULT_MIN_ITEMS),
            pack_format: self.pack_format,
            length_penalty_mode: self.length_penalty_mode.unwrap_or_default(),
        })
    }

    /// Resolve effective packing options with `Config` and environment variable defaults
    /// (`THALADEX_LENGTH_PENALTY_MODE`, `THALADEX_DEFAULT_EPISODE_DECAY`), always letting
    /// explicit request fields win.
    pub fn resolve_options_with_config(&self, config: &Config) -> Result<ResolvedCompileOptions> {
        let mut resolved = self.resolve_options()?;
        if self.episode_decay.is_none()
            && let Some(cfg_decay) = config.effective_default_episode_decay()
        {
            resolved.episode_decay = cfg_decay;
        }
        resolved.length_penalty_mode = self
            .length_penalty_mode
            .unwrap_or_else(|| config.effective_length_penalty_mode());
        Ok(resolved)
    }
}

impl Default for CompileRequest {
    fn default() -> Self {
        let budget = DEFAULT_TOKEN_BUDGET;
        Self {
            query: String::new(),
            token_budget: budget,
            diversity_lambda: DEFAULT_DIVERSITY_LAMBDA,
            as_of: None,
            layer: None,
            corpus: None,
            include_core_blocks: true,
            include_vault: true,
            include_foresight: true,
            include_scenes: true,
            include_trajectories: true,
            expand_neighbors: true,
            reader_profile: None,
            reader_model: None,
            max_per_episode: None,
            episode_decay: None,
            min_score_ratio: None,
            min_items: Some(DEFAULT_MIN_ITEMS),
            max_candidates: DEFAULT_MAX_CANDIDATES,
            pack_format: PackFormat::Compact,
            rerank_mode: None,
            length_penalty_mode: None,
            exclude_hashes: Vec::new(),
            exclude_texts: Vec::new(),
            max_core_block_tokens: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectedItem {
    pub id: String,
    pub kind: String,
    pub citation: String,
    pub score: f64,
    pub marginal_gain: f64,
    pub tokens: usize,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DroppedItem {
    pub id: String,
    pub kind: String,
    pub citation: String,
    pub score: f64,
    pub tokens: usize,
    pub why_dropped: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileResponse {
    pub query: String,
    pub pack_format: PackFormat,
    pub compiled_text: String,
    pub selected: Vec<SelectedItem>,
    pub dropped: Vec<DroppedItem>,
    pub tokens_used: usize,
    pub token_budget: usize,
    pub budget_utilization: f64,
    pub diversity_score: f64,
    pub why_empty: Option<String>,
    #[serde(default)]
    pub sessions_used: usize,
    #[serde(default)]
    pub sessions_total: usize,
    #[serde(default)]
    pub corpus_tokens_est: usize,
    #[serde(default)]
    pub tokens_saved_pct: f64,
}

/// Deterministic, calibrated token estimator for pure-Rust budget enforcement.
///
/// Calibration rationale:
/// - Empty or whitespace-only text returns `0`.
/// - Word-based estimate counts whitespace-delimited words plus extra subword chunks
///   for long compound tokens (> 12 chars, +1 unit per 8 extra chars), scaled by 1.3x
///   (`(word_units * 13 + 5) / 10`), matching English BPE (~1.3 tokens/word).
/// - Character-based estimate uses `ceil(char_count / 4)`, preventing underestimation
///   on CJK text, minified JSON, code identifiers, or dense punctuation.
/// - Returns `max(word_est, char_est, 1)` for non-empty text so token budgets are
///   conservatively respected across prose and structured payloads.
pub fn estimate_tokens(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let char_count = trimmed.chars().count();
    let char_est = char_count.div_ceil(4);

    let mut word_units = 0usize;
    for word in trimmed.split_whitespace() {
        let wlen = word.chars().count();
        word_units += 1;
        if wlen > 12 {
            word_units += (wlen - 12).div_ceil(8);
        }
    }
    let word_est = (word_units.saturating_mul(13) + 5) / 10;
    word_est.max(char_est).max(1)
}

/// Tokenizes text into normalized lowercase alphanumeric terms for Jaccard similarity.
pub fn tokenize_terms(text: &str) -> HashSet<String> {
    let mut terms = HashSet::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for low in ch.to_lowercase() {
                current.push(low);
            }
        } else if !current.is_empty() {
            if current.chars().count() >= 2 {
                terms.insert(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
    }
    if !current.is_empty() && current.chars().count() >= 2 {
        terms.insert(current);
    }
    if terms.is_empty() {
        // Fallback for very short 1-char tokens so distinct tiny strings remain distinguishable.
        for word in text.split_whitespace() {
            let norm: String = word
                .chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect();
            if !norm.is_empty() {
                terms.insert(norm);
            }
        }
    }
    terms
}

/// Exact token-set Jaccard similarity in `[0.0, 1.0]`.
pub fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let inter = small.iter().filter(|t| large.contains(*t)).count();
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

#[derive(Debug, Clone)]
pub struct CandidateItem {
    pub id: String,
    pub kind: String,
    pub citation: String,
    pub text: String,
    pub raw_score: f64,
    pub source_group: &'static str,
    pub pinned: bool,
    pub superseded: bool,
}

#[derive(Debug, Clone)]
struct PreparedCandidate {
    id: String,
    kind: String,
    citation: String,
    text: String,
    norm_text: String,
    tokens: usize,
    terms: HashSet<String>,
    score: f64,
    max_sim: f64,
    pinned: bool,
    episode_key: Option<String>,
}

/// Optional packing controls for [`compile_candidates_with_options`].
#[derive(Debug, Clone, Default)]
pub struct PackOptions {
    /// Optional explicit soft cap on selected items sharing one episode key
    /// (`None` or `0` = no hard deferral cap).
    pub max_per_episode: Option<usize>,
    /// Smooth multiplicative per-episode decay (`decay^count`, defaults to
    /// `DEFAULT_EPISODE_DECAY = 0.88`; set `Some(1.0)` to disable decay).
    pub episode_decay: Option<f64>,
    /// Optional relative relevance floor in `(0.0, 1.0]`: once at least `min_items`
    /// non-pinned items are selected, candidates with `score < top_score * min_score_ratio`
    /// are dropped with `why_dropped == "below_relevance_floor"`.
    pub min_score_ratio: Option<f64>,
    /// Safety minimum number of MMR items selected before `min_score_ratio` prunes
    /// remaining candidates (defaults to `DEFAULT_MIN_ITEMS = 5`).
    pub min_items: Option<usize>,
    /// Optional length normalization mode (`None` defaults to `LengthPenaltyMode::CurrentV04`).
    pub length_penalty_mode: Option<LengthPenaltyMode>,
    /// Candidate id to episode key mapping used by episode decay and optional cap.
    /// Candidates without an entry are unaffected.
    pub episode_keys: HashMap<String, String>,
    /// Optional active-tail normalized SHA-256 hex hashes or prefixes (>= 8 hex chars) to exclude.
    pub exclude_hashes: Vec<String>,
    /// Optional active-tail raw texts to exclude via normalized match or Jaccard >= 0.80.
    pub exclude_texts: Vec<String>,
    /// Optional explicit token budget cap for pinned `memory_blocks` (`None` = default 75% cap).
    pub max_core_block_tokens: Option<usize>,
}

/// Compute length normalization penalty for `tokens` under a concrete or intent-gated mode.
pub fn length_penalty_for_mode(tokens: usize, mode: LengthPenaltyMode, query: &str) -> f64 {
    match resolve_length_penalty_mode(mode, query) {
        LengthPenaltyMode::CurrentV04 => (1.0 + (tokens as f64) / 256.0).powf(0.25),
        LengthPenaltyMode::LegacyV032 => (1.0 + (tokens as f64) / 64.0).sqrt(),
        LengthPenaltyMode::IntentGated => unreachable!("resolved above"),
    }
}

pub fn normalize_for_exact_dedup(text: &str) -> String {
    text.split_whitespace()
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Lowercase 64-char SHA-256 hex digest of `normalize_for_exact_dedup(text)`.
pub fn normalized_text_sha256_hex(text: &str) -> String {
    let norm = normalize_for_exact_dedup(text);
    sha256_hex_bytes(norm.as_bytes())
}

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn strip_resolved_date_suffix(text: &str) -> &str {
    if let Some(idx) = text.rfind(" [resolved dates: ")
        && text.ends_with(']')
    {
        return text[..idx].trim_end();
    }
    text
}

fn validate_exclude_inputs(exclude_hashes: &[String], exclude_texts: &[String]) -> Result<()> {
    ensure!(
        exclude_hashes.len() <= MAX_EXCLUDE_ITEMS,
        "exclude_hashes must have <= {MAX_EXCLUDE_ITEMS} entries"
    );
    ensure!(
        exclude_texts.len() <= MAX_EXCLUDE_ITEMS,
        "exclude_texts must have <= {MAX_EXCLUDE_ITEMS} entries"
    );
    for h in exclude_hashes {
        let trimmed = h.trim();
        if trimmed.is_empty() {
            continue;
        }
        ensure!(
            (MIN_EXCLUDE_HASH_PREFIX_LEN..=64).contains(&trimmed.len())
                && trimmed.bytes().all(|b| b.is_ascii_hexdigit()),
            "exclude_hashes entries must be {MIN_EXCLUDE_HASH_PREFIX_LEN}..=64 ASCII hex chars"
        );
    }
    for t in exclude_texts {
        ensure!(
            t.chars().count() <= MAX_EXCLUDE_TEXT_CHARS,
            "exclude_texts entries must be <= {MAX_EXCLUDE_TEXT_CHARS} chars"
        );
    }
    Ok(())
}

fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn format_compiled_text(
    query: &str,
    pack_format: PackFormat,
    selected: &[SelectedItem],
    tokens_used: usize,
    budget: usize,
) -> String {
    match pack_format {
        PackFormat::Markdown => {
            let mut out = String::new();
            out.push_str("# Compiled Context\n");
            out.push_str(&format!(
                "<!-- query: {} | tokens: {}/{} | items: {} -->\n",
                query.replace("-->", "-- >").replace('\n', " "),
                tokens_used,
                budget,
                selected.len()
            ));
            if selected.is_empty() {
                out.push_str("\n(empty)\n");
                return out;
            }
            for (idx, item) in selected.iter().enumerate() {
                out.push_str(&format!(
                    "\n## [{}] {} ({})\n{}\n",
                    idx + 1,
                    item.citation,
                    item.kind,
                    item.text
                ));
            }
            out
        }
        PackFormat::Xml => {
            let mut out = String::new();
            out.push_str(&format!(
                "<compiled_context query=\"{}\" tokens_used=\"{}\" token_budget=\"{}\">\n",
                xml_escape(query),
                tokens_used,
                budget
            ));
            for item in selected {
                out.push_str(&format!(
                    "  <item id=\"{}\" kind=\"{}\" citation=\"{}\" score=\"{:.4}\" marginal_gain=\"{:.4}\" tokens=\"{}\">{}</item>\n",
                    xml_escape(&item.id),
                    xml_escape(&item.kind),
                    xml_escape(&item.citation),
                    item.score,
                    item.marginal_gain,
                    item.tokens,
                    xml_escape(&item.text)
                ));
            }
            out.push_str("</compiled_context>\n");
            out
        }
        PackFormat::Json => {
            let payload = json!({
                "query": query,
                "tokens_used": tokens_used,
                "token_budget": budget,
                "items": selected,
            });
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string())
        }
        PackFormat::Compact => {
            if selected.is_empty() {
                return "(empty)\n".to_string();
            }
            let mut out = String::new();
            for (idx, item) in selected.iter().enumerate() {
                out.push_str(&format!("[{}] {}\n", idx + 1, item.text.trim()));
            }
            out
        }
    }
}

fn compute_diversity_score(selected_terms: &[HashSet<String>]) -> f64 {
    let n = selected_terms.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return 1.0;
    }
    let mut sum_dissim = 0.0;
    let mut pairs = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let sim = jaccard_similarity(&selected_terms[i], &selected_terms[j]);
            sum_dissim += (1.0 - sim).clamp(0.0, 1.0);
            pairs += 1;
        }
    }
    if pairs == 0 {
        1.0
    } else {
        (sum_dissim / pairs as f64).clamp(0.0, 1.0)
    }
}

/// Pure, deterministic Submodular / MMR token-budget selector over harvested candidates.
pub fn compile_candidates(
    query: &str,
    candidates: Vec<CandidateItem>,
    token_budget: usize,
    diversity_lambda: f64,
    pack_format: PackFormat,
) -> CompileResponse {
    compile_candidates_with_options(
        query,
        candidates,
        token_budget,
        diversity_lambda,
        pack_format,
        &PackOptions::default(),
    )
}

/// [`compile_candidates`] with optional packing controls (soft per-episode cap).
pub fn compile_candidates_with_options(
    query: &str,
    candidates: Vec<CandidateItem>,
    token_budget: usize,
    diversity_lambda: f64,
    pack_format: PackFormat,
    opts: &PackOptions,
) -> CompileResponse {
    let episode_cap = opts.max_per_episode.filter(|c| *c > 0);
    let episode_decay = opts
        .episode_decay
        .filter(|d| d.is_finite() && *d > 0.0)
        .map(|d| d.clamp(0.01, 1.0))
        .unwrap_or(DEFAULT_EPISODE_DECAY);
    let min_score_ratio = opts
        .min_score_ratio
        .filter(|r| r.is_finite() && *r > 0.0)
        .map(|r| r.clamp(0.0, 1.0));
    let min_items = opts.min_items.unwrap_or(DEFAULT_MIN_ITEMS);
    let effective_lp_mode =
        resolve_length_penalty_mode(opts.length_penalty_mode.unwrap_or_default(), query);
    let budget = token_budget.clamp(MIN_TOKEN_BUDGET, MAX_TOKEN_BUDGET);
    let lambda = if diversity_lambda.is_finite() {
        diversity_lambda.clamp(0.0, 1.0)
    } else {
        DEFAULT_DIVERSITY_LAMBDA
    };

    let mut dropped: Vec<DroppedItem> = Vec::new();
    let mut active: Vec<(CandidateItem, usize)> = Vec::with_capacity(candidates.len());

    // Stage 1: Partition out empty and superseded items cleanly before scoring.
    for cand in candidates {
        let trimmed = cand.text.trim();
        let est = estimate_tokens(trimmed);
        if cand.superseded {
            dropped.push(DroppedItem {
                id: cand.id,
                kind: cand.kind,
                citation: cand.citation,
                score: cand.raw_score.max(0.0),
                tokens: est,
                why_dropped: "superseded".to_string(),
            });
            continue;
        }
        if trimmed.is_empty() || est == 0 {
            dropped.push(DroppedItem {
                id: cand.id,
                kind: cand.kind,
                citation: cand.citation,
                score: cand.raw_score.max(0.0),
                tokens: 0,
                why_dropped: "empty".to_string(),
            });
            continue;
        }
        active.push((
            CandidateItem {
                text: trimmed.to_string(),
                ..cand
            },
            est,
        ));
    }

    // Stage 1.5 (W2-A2a): Drop non-pinned candidates matching caller-supplied active-tail
    // exclusions (normalized exact match, SHA-256 full/prefix match, or Jaccard >= 0.80)
    // BEFORE source-group score normalization and MMR packing.
    let excl_hash_prefixes: Vec<String> = opts
        .exclude_hashes
        .iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| {
            (MIN_EXCLUDE_HASH_PREFIX_LEN..=64).contains(&h.len())
                && h.bytes().all(|b| b.is_ascii_hexdigit())
        })
        .collect();
    let mut excl_norm_texts: HashSet<String> = HashSet::new();
    let mut excl_term_sets: Vec<HashSet<String>> = Vec::new();
    for raw in &opts.exclude_texts {
        let norm = normalize_for_exact_dedup(raw);
        if norm.is_empty() {
            continue;
        }
        excl_norm_texts.insert(norm);
        let ts = tokenize_terms(raw);
        if !ts.is_empty() {
            excl_term_sets.push(ts);
        }
    }
    if !excl_hash_prefixes.is_empty() || !excl_norm_texts.is_empty() {
        let mut kept: Vec<(CandidateItem, usize)> = Vec::with_capacity(active.len());
        for (cand, est) in active {
            if cand.pinned {
                kept.push((cand, est));
                continue;
            }
            let base_text = strip_resolved_date_suffix(&cand.text);
            let norm_full = normalize_for_exact_dedup(&cand.text);
            let norm_base = if base_text.len() != cand.text.len() {
                Some(normalize_for_exact_dedup(base_text))
            } else {
                None
            };
            let mut excluded = excl_norm_texts.contains(&norm_full)
                || norm_base
                    .as_ref()
                    .is_some_and(|nb| excl_norm_texts.contains(nb));
            if !excluded && !excl_hash_prefixes.is_empty() {
                let h_full = sha256_hex_bytes(norm_full.as_bytes());
                let h_base = norm_base
                    .as_ref()
                    .map(|nb| sha256_hex_bytes(nb.as_bytes()));
                excluded = excl_hash_prefixes.iter().any(|p| {
                    h_full.starts_with(p)
                        || h_base.as_ref().is_some_and(|hb| hb.starts_with(p))
                });
            }
            if !excluded && !excl_term_sets.is_empty() {
                let cand_terms = tokenize_terms(base_text);
                if !cand_terms.is_empty()
                    && excl_term_sets
                        .iter()
                        .any(|et| jaccard_similarity(&cand_terms, et) >= EXCLUDE_JACCARD_THRESHOLD)
                {
                    excluded = true;
                }
            }
            if excluded {
                dropped.push(DroppedItem {
                    id: cand.id,
                    kind: cand.kind,
                    citation: cand.citation,
                    score: cand.raw_score.max(0.0),
                    tokens: est,
                    why_dropped: "excluded_active_tail".to_string(),
                });
            } else {
                kept.push((cand, est));
            }
        }
        active = kept;
    }

    // Stage 2: Normalize scores per source group into [0.0, 1.0] so heterogeneous sources
    // (hybrid memory RRF, reranker logits, vault RRF, core blocks) share the same scale
    // as token Jaccard similarity in MMR. Proactive signals (foresight, scenes,
    // trajectories) arrive pre-calibrated in [0.0, 1.0] and are only clamped.
    let mut max_memory_raw = 0.0_f64;
    let mut max_vault_raw = 0.0_f64;
    for (cand, _) in &active {
        let s = if cand.raw_score.is_finite() && cand.raw_score > 0.0 {
            cand.raw_score
        } else {
            0.0
        };
        if !cand.pinned && cand.source_group != PROACTIVE_SOURCE_GROUP {
            if cand.source_group == "vault" {
                max_vault_raw = max_vault_raw.max(s);
            } else {
                max_memory_raw = max_memory_raw.max(s);
            }
        }
    }

    let query_terms = tokenize_terms(query);
    let mut pinned_pool: Vec<PreparedCandidate> = Vec::new();
    let mut mmr_pool: Vec<PreparedCandidate> = Vec::new();

    for (cand, est) in active {
        let terms = tokenize_terms(&cand.text);
        let norm_text = normalize_for_exact_dedup(&cand.text);
        let episode_key = if cand.pinned {
            None
        } else {
            opts.episode_keys.get(&cand.id).cloned()
        };
        let score = if cand.pinned {
            let overlap = jaccard_similarity(&terms, &query_terms);
            (0.90 + 0.10 * overlap).clamp(0.0, 1.0)
        } else if cand.source_group == PROACTIVE_SOURCE_GROUP {
            if cand.raw_score.is_finite() {
                cand.raw_score.clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            let denom = if cand.source_group == "vault" {
                max_vault_raw
            } else {
                max_memory_raw
            };
            if denom > 0.0 && cand.raw_score.is_finite() && cand.raw_score > 0.0 {
                (cand.raw_score / denom).clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let prep = PreparedCandidate {
            id: cand.id,
            kind: cand.kind,
            citation: cand.citation,
            text: cand.text,
            norm_text,
            tokens: est,
            terms,
            score,
            max_sim: 0.0,
            pinned: cand.pinned,
            episode_key,
        };
        if prep.pinned {
            pinned_pool.push(prep);
        } else {
            mmr_pool.push(prep);
        }
    }

    // Deterministic ordering for pinned core blocks (highest score then lexicographical id).
    pinned_pool.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.id.cmp(&b.id))
            .then_with(|| a.citation.cmp(&b.citation))
    });

    let mut selected: Vec<SelectedItem> = Vec::new();
    let mut selected_terms: Vec<HashSet<String>> = Vec::new();
    let mut selected_ids: HashSet<String> = HashSet::new();
    let mut selected_citations: HashSet<String> = HashSet::new();
    let mut selected_norm_texts: HashSet<String> = HashSet::new();
    let mut tokens_used = 0usize;

    // Stage 3: Pack pinned Core Memory Blocks first under a priority budget cap.
    // Default (`None`): 75% of budget when query candidates also exist, 100% if only core blocks exist.
    // Explicit (`Some(cap)`): deterministically bounded to `cap.min(budget)` so working-state
    // slots never starve MMR retrieval.
    let default_core_cap = if mmr_pool.is_empty() {
        budget
    } else {
        (budget.saturating_mul(3) / 4).max(1)
    };
    let core_budget_cap = match opts.max_core_block_tokens {
        Some(explicit) => explicit.min(budget),
        None => default_core_cap,
    };
    let mut core_tokens_used = 0usize;

    for blk in pinned_pool {
        let dup_id = selected_ids.contains(&blk.id)
            || selected_citations.contains(&blk.citation)
            || selected_norm_texts.contains(&blk.norm_text);
        let max_sim = selected_terms
            .iter()
            .map(|st| jaccard_similarity(&blk.terms, st))
            .fold(0.0_f64, f64::max);
        if dup_id || max_sim >= REDUNDANCY_JACCARD_THRESHOLD {
            dropped.push(DroppedItem {
                id: blk.id,
                kind: blk.kind,
                citation: blk.citation,
                score: blk.score,
                tokens: blk.tokens,
                why_dropped: "redundant".to_string(),
            });
            continue;
        }
        let remaining = budget.saturating_sub(tokens_used);
        let core_remaining = core_budget_cap.saturating_sub(core_tokens_used);
        if blk.tokens > remaining || blk.tokens > core_remaining {
            dropped.push(DroppedItem {
                id: blk.id,
                kind: blk.kind,
                citation: blk.citation,
                score: blk.score,
                tokens: blk.tokens,
                why_dropped: "budget_exceeded".to_string(),
            });
            continue;
        }
        let penalty = length_penalty_for_mode(blk.tokens, effective_lp_mode, query);
        let marginal_gain = (lambda * blk.score - (1.0 - lambda) * max_sim) / penalty;
        tokens_used += blk.tokens;
        core_tokens_used += blk.tokens;
        selected_ids.insert(blk.id.clone());
        selected_citations.insert(blk.citation.clone());
        selected_norm_texts.insert(blk.norm_text);
        selected_terms.push(blk.terms);
        selected.push(SelectedItem {
            id: blk.id,
            kind: blk.kind,
            citation: blk.citation,
            score: blk.score,
            marginal_gain,
            tokens: blk.tokens,
            text: blk.text,
        });
    }

    // Stage 4: Greedy Submodular MMR selection over remaining candidates.
    // Seed each candidate's incremental `max_sim` against already-selected pinned blocks once,
    // then update only against the single newly selected item on each iteration (O(K * N)).
    if !selected_terms.is_empty() {
        for cand in &mut mmr_pool {
            cand.max_sim = selected_terms
                .iter()
                .map(|st| jaccard_similarity(&cand.terms, st))
                .fold(0.0_f64, f64::max);
        }
    }

    let top_mmr_score = mmr_pool.iter().map(|c| c.score).fold(0.0_f64, f64::max);
    let relevance_floor = min_score_ratio
        .filter(|_| top_mmr_score > 0.0)
        .map(|ratio| top_mmr_score * ratio);
    let mut episode_counts: HashMap<String, usize> = HashMap::new();
    let mut mmr_selected_count = 0usize;
    let mut remaining_pool = mmr_pool;
    let mut next_pool: Vec<PreparedCandidate> = Vec::with_capacity(remaining_pool.len());
    let mut synced_selected_len = selected_terms.len();
    while !remaining_pool.is_empty() {
        let remaining_budget = budget.saturating_sub(tokens_used);
        let enforce_floor = relevance_floor.filter(|_| mmr_selected_count >= min_items);
        let newly_selected = if selected_terms.len() > synced_selected_len {
            synced_selected_len = selected_terms.len();
            selected_terms.last()
        } else {
            None
        };

        // First prune duplicates / near-duplicates and low-relevance tail items.
        next_pool.clear();
        for mut cand in remaining_pool.drain(..) {
            if let Some(last_terms) = newly_selected {
                let sim = jaccard_similarity(&cand.terms, last_terms);
                if sim > cand.max_sim {
                    cand.max_sim = sim;
                }
            }
            let dup_exact = selected_ids.contains(&cand.id)
                || selected_citations.contains(&cand.citation)
                || selected_norm_texts.contains(&cand.norm_text);
            let max_sim = cand.max_sim;
            let mmr_raw = lambda * cand.score - (1.0 - lambda) * max_sim;
            let mmr_redundant = lambda < 1.0 && max_sim >= 0.55 && mmr_raw <= 0.0;

            if dup_exact || max_sim >= REDUNDANCY_JACCARD_THRESHOLD || mmr_redundant {
                dropped.push(DroppedItem {
                    id: cand.id,
                    kind: cand.kind,
                    citation: cand.citation,
                    score: cand.score,
                    tokens: cand.tokens,
                    why_dropped: "redundant".to_string(),
                });
            } else if let Some(floor) = enforce_floor
                && cand.score < floor
            {
                dropped.push(DroppedItem {
                    id: cand.id,
                    kind: cand.kind,
                    citation: cand.citation,
                    score: cand.score,
                    tokens: cand.tokens,
                    why_dropped: "below_relevance_floor".to_string(),
                });
            } else {
                next_pool.push(cand);
            }
        }

        if next_pool.is_empty() {
            break;
        }

        // Find the candidate fitting in `remaining_budget` that maximizes MMR marginal utility
        // with smooth multiplicative per-episode decay (`episode_decay^count`) and gentle
        // sublinear length normalization. An explicit `max_per_episode` cap is only applied
        // when requested by the caller.
        let over_cap = |cand: &PreparedCandidate| -> bool {
            match (episode_cap, cand.episode_key.as_ref()) {
                (Some(cap), Some(key)) => episode_counts.get(key).copied().unwrap_or(0) >= cap,
                _ => false,
            }
        };
        let mut best_idx: Option<usize> = None;
        let mut best_gain = f64::NEG_INFINITY;

        for allow_over_cap in [false, true] {
            if allow_over_cap && (best_idx.is_some() || episode_cap.is_none()) {
                break;
            }
            for (idx, cand) in next_pool.iter().enumerate() {
                if cand.tokens > remaining_budget || (!allow_over_cap && over_cap(cand)) {
                    continue;
                }
                let ep_count = cand
                    .episode_key
                    .as_ref()
                    .and_then(|key| episode_counts.get(key))
                    .copied()
                    .unwrap_or(0);
                let ep_factor = if ep_count == 0 {
                    1.0
                } else {
                    episode_decay.powi(ep_count.min(64) as i32)
                };
                let mmr_eff = lambda * (cand.score * ep_factor) - (1.0 - lambda) * cand.max_sim;
                let gain = mmr_eff / length_penalty_for_mode(cand.tokens, effective_lp_mode, query);
                let is_better = match best_idx {
                    None => true,
                    Some(cur) => {
                        let cur_cand = &next_pool[cur];
                        match gain.total_cmp(&best_gain) {
                            std::cmp::Ordering::Greater => true,
                            std::cmp::Ordering::Less => false,
                            std::cmp::Ordering::Equal => cand
                                .score
                                .total_cmp(&cur_cand.score)
                                .then_with(|| cur_cand.tokens.cmp(&cand.tokens))
                                .then_with(|| cur_cand.id.cmp(&cand.id))
                                .is_gt(),
                        }
                    }
                };
                if is_better {
                    best_idx = Some(idx);
                    best_gain = gain;
                }
            }
        }

        let Some(chosen_idx) = best_idx else {
            // No remaining non-redundant item fits inside the remaining token budget.
            for cand in next_pool.drain(..) {
                dropped.push(DroppedItem {
                    id: cand.id,
                    kind: cand.kind,
                    citation: cand.citation,
                    score: cand.score,
                    tokens: cand.tokens,
                    why_dropped: "budget_exceeded".to_string(),
                });
            }
            break;
        };

        let pick = next_pool.swap_remove(chosen_idx);
        if let Some(key) = pick.episode_key.as_ref() {
            *episode_counts.entry(key.clone()).or_insert(0) += 1;
        }
        mmr_selected_count += 1;
        tokens_used += pick.tokens;
        selected_ids.insert(pick.id.clone());
        selected_citations.insert(pick.citation.clone());
        selected_norm_texts.insert(pick.norm_text);
        selected_terms.push(pick.terms);
        selected.push(SelectedItem {
            id: pick.id,
            kind: pick.kind,
            citation: pick.citation,
            score: pick.score,
            marginal_gain: best_gain,
            tokens: pick.tokens,
            text: pick.text,
        });

        std::mem::swap(&mut remaining_pool, &mut next_pool);
    }

    let why_empty = if !selected.is_empty() {
        None
    } else if dropped.is_empty() {
        Some("no_candidates".to_string())
    } else if dropped.iter().all(|d| d.why_dropped == "superseded") {
        Some("all_superseded".to_string())
    } else if dropped.iter().all(|d| d.why_dropped == "budget_exceeded") {
        Some("budget_too_small".to_string())
    } else if dropped.iter().all(|d| d.why_dropped == "empty") {
        Some("all_empty".to_string())
    } else {
        Some("no_matching_context".to_string())
    };

    let budget_utilization = (tokens_used as f64 / budget as f64).clamp(0.0, 1.0);
    let diversity_score = compute_diversity_score(&selected_terms);
    let compiled_text =
        format_compiled_text(query, pack_format, &selected, tokens_used, budget);

    CompileResponse {
        query: query.to_string(),
        pack_format,
        compiled_text,
        selected,
        dropped,
        tokens_used,
        token_budget: budget,
        budget_utilization,
        diversity_score,
        why_empty,
        sessions_used: 0,
        sessions_total: 0,
        corpus_tokens_est: 0,
        tokens_saved_pct: 0.0,
    }
}

/// Collapses internal whitespace (including newlines) into single spaces so proactive
/// signal text renders cleanly as one paragraph in markdown, xml, and json packs.
fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Deterministic relative strength in `[0.0, 1.0]` of `score` against the per-kind max.
fn relative_strength(score: f64, max: f64) -> f64 {
    if max.is_finite() && max > 0.0 && score.is_finite() && score > 0.0 {
        (score / max).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn max_finite(scores: impl Iterator<Item = f64>) -> f64 {
    scores
        .filter(|s| s.is_finite() && *s > 0.0)
        .fold(0.0_f64, f64::max)
}

/// Converts proactive retrieval signals (Foresight States, Memory Scenes, Procedural
/// Agent Trajectories) into typed, pre-calibrated compiler candidates.
///
/// Score calibration (deterministic, always within `[0.0, 1.0]`):
/// - `foresight`: `0.50 + 0.30 * rel + 0.15 * priority_norm + 0.05 * due_soon`, where
///   `priority_norm = (priority - 1) / 4`. A top-matched priority-5 open foresight due
///   within the horizon reaches `1.0`, on par with the strongest fact.
/// - `scene`: `0.35 + 0.50 * rel` (at most `0.85`).
/// - `trajectory`: `0.35 + 0.40 * rel + 0.10 * success_rate` (at most `0.85`).
///
/// `rel` is the signal's own score divided by the maximum score of its kind, so the
/// heterogeneous raw scales of the scenes engine never leak into fact/episode scoring.
pub fn proactive_candidates(
    signals: &ProactiveContextSignals,
    include_foresight: bool,
    include_scenes: bool,
    include_trajectories: bool,
) -> Vec<CandidateItem> {
    let mut out = Vec::new();

    if include_foresight {
        let max_score = max_finite(signals.foresight.iter().map(|m| m.score));
        for m in &signals.foresight {
            let f = &m.foresight;
            let rel = relative_strength(m.score, max_score);
            let priority_norm = ((f.priority.clamp(1, 5) - 1) as f64) / 4.0;
            let due_soon = m.match_reasons.iter().any(|r| r == "due_within_horizon");
            let due_bonus = if due_soon { 0.05 } else { 0.0 };
            let score = (0.50 + 0.30 * rel + 0.15 * priority_norm + due_bonus).clamp(0.0, 1.0);

            let mut header = format!("{}, priority {}/5", f.status, f.priority.clamp(1, 5));
            if let Some(due) = f.due_at.as_deref().filter(|d| !d.trim().is_empty()) {
                header.push_str(&format!(", due {}", due.trim()));
            }
            let mut text = format!("Foresight ({header}): {}", collapse_ws(&f.title));
            let desc = collapse_ws(&f.description);
            if !desc.is_empty() {
                text.push_str(&format!(". {desc}"));
            }
            if !f.trigger_entities.is_empty() {
                text.push_str(&format!(
                    ". Triggers: {}",
                    collapse_ws(&f.trigger_entities.join(", "))
                ));
            }
            out.push(CandidateItem {
                id: format!("foresight:{}", f.id),
                kind: "foresight".to_string(),
                citation: format!("foresight:{}", f.id),
                text,
                raw_score: score,
                source_group: PROACTIVE_SOURCE_GROUP,
                pinned: false,
                superseded: false,
            });
        }
    }

    if include_scenes {
        let max_score = max_finite(signals.scenes.iter().map(|m| m.score));
        for m in &signals.scenes {
            let s = &m.scene;
            let rel = relative_strength(m.score, max_score);
            let score = (0.35 + 0.50 * rel).clamp(0.0, 1.0);

            let span = if s.start_at == s.end_at || s.end_at.trim().is_empty() {
                format!("at {}", s.start_at)
            } else {
                format!("from {} to {}", s.start_at, s.end_at)
            };
            let mut text = format!(
                "Scene ({} memories, {span}): {}",
                s.member_count.max(0),
                collapse_ws(&s.title)
            );
            let summary = collapse_ws(&s.summary);
            if !summary.is_empty() && summary != collapse_ws(&s.title) {
                text.push_str(&format!(". {summary}"));
            }
            if !s.centroid_entities.is_empty() {
                text.push_str(&format!(
                    ". Entities: {}",
                    collapse_ws(&s.centroid_entities.join(", "))
                ));
            }
            out.push(CandidateItem {
                id: format!("scene:{}", s.id),
                kind: "scene".to_string(),
                citation: format!("scene:{}", s.id),
                text,
                raw_score: score,
                source_group: PROACTIVE_SOURCE_GROUP,
                pinned: false,
                superseded: false,
            });
        }
    }

    if include_trajectories {
        let max_score = max_finite(signals.trajectories.iter().map(|m| m.score));
        for m in &signals.trajectories {
            let t = &m.trajectory;
            let rel = relative_strength(m.score, max_score);
            let success_rate = if m.success_rate.is_finite() {
                m.success_rate.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let score = (0.35 + 0.40 * rel + 0.10 * success_rate).clamp(0.0, 1.0);

            let trials = t.success_count.max(0) + t.failure_count.max(0);
            let mut text = format!(
                "Trajectory ({}, {}/{} successful, confidence {:.2}): {}",
                t.outcome,
                t.success_count.max(0),
                trials,
                t.confidence.clamp(0.0, 1.0),
                collapse_ws(&t.task_pattern)
            );
            let steps: Vec<String> = t
                .steps
                .iter()
                .map(|s| collapse_ws(s))
                .filter(|s| !s.is_empty())
                .collect();
            if !steps.is_empty() {
                let rendered: Vec<String> = steps
                    .iter()
                    .take(MAX_TRAJECTORY_STEPS_RENDERED)
                    .enumerate()
                    .map(|(i, s)| format!("{}) {s}", i + 1))
                    .collect();
                text.push_str(&format!(". Steps: {}", rendered.join("; ")));
                if steps.len() > MAX_TRAJECTORY_STEPS_RENDERED {
                    text.push_str(&format!(
                        "; (+{} more)",
                        steps.len() - MAX_TRAJECTORY_STEPS_RENDERED
                    ));
                }
            }
            let lesson = collapse_ws(&t.lesson);
            if !lesson.is_empty() {
                text.push_str(&format!(". Lesson: {lesson}"));
            }
            out.push(CandidateItem {
                id: format!("trajectory:{}", t.id),
                kind: "trajectory".to_string(),
                citation: format!("trajectory:{}", t.id),
                text,
                raw_score: score,
                source_group: PROACTIVE_SOURCE_GROUP,
                pinned: false,
                superseded: false,
            });
        }
    }

    out
}

struct CompileCacheEntry {
    last_used: u64,
    response: CompileResponse,
}

#[derive(Default)]
struct CompileLruCache {
    clock: u64,
    entries: HashMap<[u8; 32], CompileCacheEntry>,
}

impl CompileLruCache {
    fn get(&mut self, key: &[u8; 32]) -> Option<CompileResponse> {
        let next_clock = self.clock.saturating_add(1);
        let entry = self.entries.get_mut(key)?;
        entry.last_used = next_clock;
        self.clock = next_clock;
        Some(entry.response.clone())
    }

    fn insert(&mut self, key: [u8; 32], response: CompileResponse, max_entries: usize) {
        if max_entries == 0 {
            self.entries.clear();
            return;
        }
        let next_clock = self.clock.saturating_add(1);
        self.clock = next_clock;
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.last_used = next_clock;
            existing.response = response;
            return;
        }
        while self.entries.len() >= max_entries {
            let oldest_key = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| *k);
            if let Some(ok) = oldest_key {
                self.entries.remove(&ok);
            } else {
                break;
            }
        }
        self.entries.insert(
            key,
            CompileCacheEntry {
                last_used: next_clock,
                response,
            },
        );
    }
}

fn compile_lru_cache() -> &'static Mutex<CompileLruCache> {
    static CACHE: OnceLock<Mutex<CompileLruCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(CompileLruCache::default()))
}

/// Clear the process-local compile LRU cache (primarily for deterministic tests).
pub fn clear_compile_cache() {
    let mut guard = compile_lru_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.entries.clear();
}

#[allow(clippy::too_many_arguments)]
fn build_compile_cache_key(
    config: &Config,
    req: &CompileRequest,
    resolved: &ResolvedCompileOptions,
    layer: Option<&str>,
    corpus: Option<&str>,
    as_of: Option<&str>,
    max_candidates: usize,
    store_gen: i64,
    vault_fp: Option<(i64, i64, u64, u64)>,
) -> [u8; 32] {
    let canonical_state = std::fs::canonicalize(&config.state_root)
        .unwrap_or_else(|_| config.state_root.clone());
    let rerank_mode = config.effective_rerank_mode(req.rerank_mode);
    let cond_margin = config.effective_rerank_conditional_margin();
    let payload = serde_json::json!({
        "state_root": canonical_state.to_string_lossy(),
        "store_gen": store_gen,
        "vault_fp": vault_fp,
        "model": config.model,
        "rerank_mode": rerank_mode,
        "rerank_endpoint": config.rerank_endpoint,
        "rerank_model": config.rerank_model,
        "rerank_candidates": config.rerank_candidates,
        "rerank_blend_weight": config.rerank_blend_weight.map(f64::to_bits),
        "rerank_conditional_margin": cond_margin.map(f64::to_bits),
        "query": req.query,
        "token_budget": req.token_budget,
        "diversity_lambda": req.diversity_lambda.to_bits(),
        "as_of": as_of,
        "layer": layer,
        "corpus": corpus,
        "include_core_blocks": req.include_core_blocks,
        "include_vault": req.include_vault,
        "include_foresight": req.include_foresight,
        "include_scenes": req.include_scenes,
        "include_trajectories": req.include_trajectories,
        "expand_neighbors": req.expand_neighbors,
        "max_per_episode": req.max_per_episode,
        "max_candidates": max_candidates,
        "max_core_block_tokens": req.max_core_block_tokens,
        "exclude_hashes": req.exclude_hashes,
        "exclude_texts": req.exclude_texts,
        "resolved_pack_format": resolved.pack_format,
        "resolved_lp_mode": resolved.length_penalty_mode,
        "resolved_episode_decay": resolved.episode_decay.to_bits(),
        "resolved_min_score_ratio": resolved.min_score_ratio.to_bits(),
        "resolved_min_items": resolved.min_items,
    });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    let digest = Sha256::digest(&bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

pub fn compile_context(config: &Config, req: &CompileRequest) -> Result<CompileResponse> {
    compile_context_with_build(config, req, index::build)
}

pub(crate) fn compile_context_with_build(
    config: &Config,
    req: &CompileRequest,
    build: fn(&Config) -> Result<index::Index>,
) -> Result<CompileResponse> {
    config.validate()?;
    search::validate_query(&req.query)?;
    let resolved = req.resolve_options_with_config(config)?;
    validate_exclude_inputs(&req.exclude_hashes, &req.exclude_texts)?;

    let layer = req.layer.as_deref().filter(|s| !s.is_empty());
    let corpus = req.corpus.as_deref().filter(|s| !s.is_empty());
    if let Some(l) = layer {
        memory::validate_label(l, "layer")?;
    }
    if let Some(c) = corpus {
        memory::validate_label(c, "corpus")?;
    }
    let as_of_canon = match req.as_of.as_deref().filter(|s| !s.is_empty()) {
        Some(ts) => Some(memory::validate_timestamp(ts, "as_of")?),
        None => None,
    };
    let as_of = as_of_canon.as_deref();

    let max_candidates = req.max_candidates.clamp(1, MAX_CANDIDATES_CAP);
    let store = MemoryStore::open(&config.state_root)?;

    let cache_cap = config.effective_compile_cache_entries();
    let cache_lookup = if cache_cap > 0 {
        let store_gen = store.store_gen()?;
        let vault_fp = if req.include_vault {
            index::vault_index_fingerprint(config)
        } else {
            Some((0, 0, 0, 0))
        };
        if let Some(vfp) = vault_fp {
            let key = build_compile_cache_key(
                config,
                req,
                &resolved,
                layer,
                corpus,
                as_of,
                max_candidates,
                store_gen,
                if req.include_vault { Some(vfp) } else { None },
            );
            let hit = compile_lru_cache()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&key);
            if let Some(cached) = hit {
                return Ok(cached);
            }
            Some((key, store_gen))
        } else {
            None
        }
    } else {
        None
    };
    let embedder = Embedder::new(config)?;
    let mut candidates: Vec<CandidateItem> = Vec::new();

    // 1. Harvest pinned Core Memory Blocks.
    if req.include_core_blocks {
        let blocks = store.list_memory_blocks(corpus, None)?;
        for blk in blocks {
            candidates.push(CandidateItem {
                id: format!("block:{}:{}", blk.namespace, blk.block_key),
                kind: "core_block".to_string(),
                citation: format!("block:{}:{}@v{}", blk.namespace, blk.block_key, blk.version),
                text: blk.content,
                raw_score: 1.0,
                source_group: "core_block",
                pinned: true,
                superseded: false,
            });
        }
    }

    // 2. Harvest hybrid cognitive memory candidates (facts & episodes) + optional Stage-2 rerank.
    let query_vector = if store.has_vectors()? {
        if let Some(cached) = embedder.cached_query_vector(&req.query) {
            Some(cached)
        } else if embedder.has_endpoints() {
            embedder.embed_query(&req.query, None).ok().flatten()
        } else {
            None
        }
    } else {
        None
    };

    let mut mem_hits = store.search_records_hybrid(
        &req.query,
        query_vector.as_deref(),
        layer,
        corpus,
        as_of,
        max_candidates,
    )?;

    rerank::prune_episode_stubs_with_facts(&mut mem_hits, as_of);
    let (mem_hits, _) = rerank::rerank_and_blend_memory_hits_with_mode(
        config,
        &req.query,
        mem_hits,
        req.rerank_mode,
    );

    let mut seen_neighbor_fact_ids: HashSet<i64> = HashSet::new();
    for h in &mem_hits {
        if h.get("record_type").and_then(Value::as_str) == Some("fact")
            && let Some(fid) = h.get("id").and_then(Value::as_i64)
        {
            seen_neighbor_fact_ids.insert(fid);
        }
    }

    // Selective neighbor expansion: pick the top-N highest-scoring active fact hits
    // (blended score when reranked, else Stage-1 score; ties keep retrieval rank).
    let hit_score = |h: &Value| -> f64 {
        h.get("blended_score")
            .and_then(Value::as_f64)
            .or_else(|| h.get("score").and_then(Value::as_f64))
            .filter(|s| s.is_finite())
            .unwrap_or(0.0)
    };
    let mut expand_targets: HashSet<usize> = HashSet::new();
    if req.expand_neighbors {
        let mut eligible: Vec<(usize, f64)> = mem_hits
            .iter()
            .enumerate()
            .filter(|(_, h)| {
                let is_fact = h.get("record_type").and_then(Value::as_str) == Some("fact");
                let superseded = h.get("status").and_then(Value::as_str) == Some("superseded")
                    && as_of.is_none();
                is_fact && !superseded && h.get("episode_id").and_then(Value::as_i64).is_some()
            })
            .map(|(i, h)| (i, hit_score(h)))
            .collect();
        eligible.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        expand_targets.extend(eligible.into_iter().take(MAX_NEIGHBOR_EXPANSIONS).map(|(i, _)| i));
    }

    let mut episode_keys: HashMap<String, String> = HashMap::new();
    for (hit_idx, h) in mem_hits.into_iter().enumerate() {
        let rtype = h
            .get("record_type")
            .and_then(Value::as_str)
            .unwrap_or("fact");
        let rec_id = h.get("id").and_then(Value::as_i64).unwrap_or(0);
        let citation = h
            .get("citation")
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("{rtype}:{rec_id}"));
        let excerpt = h.get("excerpt").and_then(Value::as_str).unwrap_or("");
        let mut text = if rtype == "episode" {
            match h
                .get("title")
                .and_then(Value::as_str)
                .filter(|t| !t.trim().is_empty())
            {
                Some(title) if !excerpt.starts_with(title) => format!("{title}: {excerpt}"),
                _ => excerpt.to_string(),
            }
        } else {
            let mut body = excerpt.to_string();
            if let Some(note) = h.get("resolved_date_note").and_then(Value::as_str)
                && !note.is_empty()
            {
                body.push(' ');
                body.push_str(note);
            }
            body
        };

        let status = h.get("status").and_then(Value::as_str).unwrap_or("active");
        let superseded = rtype == "fact" && status == "superseded" && as_of.is_none();

        // Expand top active matched facts with immediate +-1 sibling turns from
        // the same episode so conversational pronouns retain context.
        if expand_targets.contains(&hit_idx)
            && rtype == "fact"
            && !superseded
            && let Some(ep_id) = h.get("episode_id").and_then(Value::as_i64)
            && let Ok((prev, next)) =
                store.episode_neighbor_facts(ep_id, rec_id, layer, corpus, as_of)
        {
            let mut lines: Vec<String> = Vec::with_capacity(3);
            if let Some(p) = prev
                && seen_neighbor_fact_ids.insert(p.id)
            {
                let mut line = p.statement.clone();
                if let Some(note) = crate::cognitive::format_resolved_date_note_opt(
                    &p.statement,
                    crate::cognitive::explicit_valid_from(&p.valid_from, &p.ingested_at),
                )
                {
                    line.push(' ');
                    line.push_str(&note);
                }
                lines.push(line);
            }
            lines.push(text);
            if let Some(n) = next
                && seen_neighbor_fact_ids.insert(n.id)
            {
                let mut line = n.statement.clone();
                if let Some(note) = crate::cognitive::format_resolved_date_note_opt(
                    &n.statement,
                    crate::cognitive::explicit_valid_from(&n.valid_from, &n.ingested_at),
                )
                {
                    line.push(' ');
                    line.push_str(&note);
                }
                lines.push(line);
            }
            text = lines.join("\n");
        }

        let raw_score = hit_score(&h);

        let episode_key = match rtype {
            "episode" => Some(rec_id),
            "fact" => h.get("episode_id").and_then(Value::as_i64),
            _ => None,
        };
        if let Some(eid) = episode_key {
            episode_keys.insert(format!("{rtype}:{rec_id}"), format!("episode:{eid}"));
        }

        candidates.push(CandidateItem {
            id: format!("{rtype}:{rec_id}"),
            kind: rtype.to_string(),
            citation,
            text,
            raw_score,
            source_group: "memory",
            pinned: false,
            superseded,
        });
    }

    // 3. Harvest proactive cognitive signals: open Foresight States, thematic Memory
    //    Scenes, and Procedural Agent Trajectories. The scenes schema is created on demand,
    //    so empty tables simply yield no candidates (and never mask `why_empty`).
    if req.include_foresight || req.include_scenes || req.include_trajectories {
        let signal_limit = max_candidates.clamp(1, MAX_PROACTIVE_SIGNALS_PER_KIND);
        let signals = store.proactive_context_signals(&req.query, corpus, as_of, signal_limit)?;
        candidates.extend(proactive_candidates(
            &signals,
            req.include_foresight,
            req.include_scenes,
            req.include_trajectories,
        ));
    }

    // 4. Harvest optional Vault & Code chunks via existing search engine.
    if req.include_vault && !index::vault_is_empty_without_index(config) {
        let idx = index::load_shared(config).or_else(|_| build(config).map(std::sync::Arc::new))?;
        if !idx.chunks.is_empty() {
            let opts = search::SearchOptions {
                kind: search::KindFilter::All,
                layer: layer.map(ToString::to_string),
                corpus: corpus.map(ToString::to_string),
                rerank_mode: req.rerank_mode,
            };
            let vault_resp = search::search_with_config(
                &idx,
                config,
                &embedder,
                &req.query,
                max_candidates,
                &opts,
            )?;
            if let Some(results) = vault_resp.get("results").and_then(Value::as_array) {
                for r in results {
                    let kind = r.get("kind").and_then(Value::as_str).unwrap_or("vault");
                    let citation = r
                        .get("citation")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let excerpt = r.get("excerpt").and_then(Value::as_str).unwrap_or("");
                    // Prefer normalized blended_score over raw cross-encoder logits so negative
                    // logits never clamp to 0.0 during compiler source-group normalization.
                    let raw_score = r
                        .get("blended_score")
                        .and_then(Value::as_f64)
                        .or_else(|| r.get("score").and_then(Value::as_f64))
                        .filter(|s| s.is_finite())
                        .unwrap_or(0.0);
                let meta_status = r
                    .get("metadata")
                    .and_then(|m| m.get("status"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let superseded =
                    matches!(meta_status, "superseded" | "retired") && as_of.is_none();

                    candidates.push(CandidateItem {
                        id: format!("{kind}:{citation}"),
                        kind: kind.to_string(),
                        citation,
                        text: excerpt.to_string(),
                        raw_score,
                        source_group: "vault",
                        pinned: false,
                        superseded,
                    });
                }
            }
        }
    }

    let ep_keys_for_stats = episode_keys.clone();
    let mut response = compile_candidates_with_options(
        &req.query,
        candidates,
        req.token_budget,
        req.diversity_lambda,
        resolved.pack_format,
        &PackOptions {
            max_per_episode: req.max_per_episode,
            episode_decay: Some(resolved.episode_decay),
            min_score_ratio: Some(resolved.min_score_ratio),
            min_items: Some(resolved.min_items),
            length_penalty_mode: Some(resolved.length_penalty_mode),
            episode_keys,
            exclude_hashes: req.exclude_hashes.clone(),
            exclude_texts: req.exclude_texts.clone(),
            max_core_block_tokens: req.max_core_block_tokens,
        },
    );

    let (sessions_total, est_tok) = store
        .corpus_footprint(layer, corpus)
        .unwrap_or((0, 0));
    let used_eps: HashSet<&str> = response
        .selected
        .iter()
        .filter_map(|item| ep_keys_for_stats.get(&item.id).map(String::as_str))
        .collect();
    let sessions_used = if sessions_total > 0 {
        used_eps.len().min(sessions_total)
    } else {
        used_eps.len()
    };
    let saved_pct = if est_tok > 0 {
        (((est_tok.saturating_sub(response.tokens_used)) as f64 / est_tok as f64) * 10000.0)
            .round()
            / 100.0
    } else {
        0.0
    };
    response.sessions_used = sessions_used;
    response.sessions_total = sessions_total;
    response.corpus_tokens_est = est_tok;
    response.tokens_saved_pct = saved_pct;

    let audit_query = if redaction::check_secrets(&req.query).is_err() {
        "[REDACTED QUERY]"
    } else {
        req.query.as_str()
    };
    let _ = store.record_audit(
        "context_compile",
        layer.unwrap_or("all"),
        corpus.unwrap_or("all"),
        "compile",
        &format!(
            "Compile '{}' ({} selected, {}/{} tokens)",
            audit_query,
            response.selected.len(),
            response.tokens_used,
            response.token_budget
        ),
    );

    if let Some((cache_key, gen_before)) = cache_lookup
        && store.store_gen().ok() == Some(gen_before)
    {
        compile_lru_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(cache_key, response.clone(), cache_cap);
    }

    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_reader_profile_covers_explicit_profiles_and_default() {
        let default_p = resolve_reader_profile(None, None).unwrap();
        assert_eq!(default_p.profile, ReaderProfile::Standard);
        assert_eq!(default_p.min_score_ratio, 0.0);
        assert_eq!(default_p.episode_decay, 0.88);
        assert_eq!(default_p.pack_format, PackFormat::Compact);

        let blank_p = resolve_reader_profile(Some("   "), None).unwrap();
        assert_eq!(blank_p, default_p);

        let std_p = resolve_reader_profile(Some("STANDARD"), None).unwrap();
        assert_eq!(std_p.profile, ReaderProfile::Standard);
        assert_eq!(std_p.min_score_ratio, 0.0);
        assert_eq!(std_p.episode_decay, 0.88);
        assert_eq!(std_p.pack_format, PackFormat::Compact);

        let think_p = resolve_reader_profile(Some("thinking"), None).unwrap();
        assert_eq!(think_p.profile, ReaderProfile::Thinking);
        assert_eq!(think_p.min_score_ratio, 0.28);
        assert_eq!(think_p.episode_decay, 0.88);
        assert_eq!(think_p.pack_format, PackFormat::Compact);

        let small_p = resolve_reader_profile(Some("Small"), None).unwrap();
        assert_eq!(small_p.profile, ReaderProfile::Small);
        assert_eq!(small_p.min_score_ratio, 0.25);
        assert_eq!(small_p.episode_decay, 0.88);
        assert_eq!(small_p.pack_format, PackFormat::Compact);

        assert!(resolve_reader_profile(Some("turbo"), None).is_err());
        let huge_model = "a".repeat(MAX_READER_MODEL_CHARS + 1);
        assert!(resolve_reader_profile(Some("auto"), Some(&huge_model)).is_err());
    }

    #[test]
    fn resolve_reader_profile_auto_classifies_models_without_false_positives() {
        for model in [
            "Qwen3-30B-A3B-Thinking-2507",
            "DeepSeek-R1",
            "deepseek-r1-distill-qwen-7b",
            "Qwen/QwQ-32B",
            "openai/o1-mini",
            "o3-mini-high",
        ] {
            let p = resolve_reader_profile(Some("auto"), Some(model)).unwrap();
            assert_eq!(
                p.profile,
                ReaderProfile::Thinking,
                "expected thinking for {model}"
            );
            assert_eq!(p.min_score_ratio, THINKING_MIN_SCORE_RATIO);
        }

        for model in [
            "Llama-3.2-3B-Instruct",
            "Qwen3-4B-Instruct",
            "Qwen2.5-7B-Instruct",
            "Meta-Llama-3.1-8B-Instruct",
            "gemma-2-9b-it",
            "Mistral-Nemo-12B",
            "qwen3:14b-instruct-q4_K_M",
        ] {
            let p = resolve_reader_profile(Some("auto"), Some(model)).unwrap();
            assert_eq!(
                p.profile,
                ReaderProfile::Small,
                "expected small for {model}"
            );
            assert_eq!(p.min_score_ratio, SMALL_MIN_SCORE_RATIO);
        }

        for model in [
            "Qwen3-30B-A3B-Instruct-2507",
            "Qwen2.5-32B-Instruct",
            "Mistral-Small-24B-Instruct",
            "Gemma-3-27B-IT",
            "Llama-3.3-70B-Instruct",
            "gpt-4o",
            "claude-sonnet-4",
            "",
        ] {
            let p = resolve_reader_profile(Some("auto"), Some(model)).unwrap();
            assert_eq!(
                p.profile,
                ReaderProfile::Standard,
                "expected standard for {model}"
            );
            assert_eq!(p.min_score_ratio, DEFAULT_MIN_SCORE_RATIO);
        }

        let no_model = resolve_reader_profile(Some("auto"), None).unwrap();
        assert_eq!(no_model.profile, ReaderProfile::Standard);
    }

    #[test]
    fn explicit_request_fields_override_profile_defaults() {
        let req: CompileRequest = serde_json::from_value(json!({
            "query": "override check",
            "reader_profile": "thinking",
            "min_score_ratio": 0.0,
            "episode_decay": 1.0,
            "min_items": 3,
            "pack_format": "markdown"
        }))
        .unwrap();
        let resolved = req.resolve_options().unwrap();
        assert_eq!(resolved.profile, ReaderProfile::Thinking);
        assert_eq!(resolved.min_score_ratio, 0.0);
        assert_eq!(resolved.episode_decay, 1.0);
        assert_eq!(resolved.min_items, 3);
        assert_eq!(resolved.pack_format, PackFormat::Markdown);

        let std_override: CompileRequest = serde_json::from_value(json!({
            "query": "override standard",
            "reader_profile": "standard",
            "min_score_ratio": 0.33,
            "pack_format": "xml"
        }))
        .unwrap();
        let resolved_std = std_override.resolve_options().unwrap();
        assert_eq!(resolved_std.profile, ReaderProfile::Standard);
        assert_eq!(resolved_std.min_score_ratio, 0.33);
        assert_eq!(resolved_std.episode_decay, DEFAULT_EPISODE_DECAY);
        assert_eq!(resolved_std.pack_format, PackFormat::Xml);
    }
}
