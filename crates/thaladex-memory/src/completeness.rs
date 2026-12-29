//! Structured memory-completeness diagnostics for retrieval and context compilation.
//!
//! Exposes machine-readable indicators distinguishing complete knowledge packs from
//! missing, scope/temporally/withdrawn excluded, partially retrieved multi-span sources,
//! contradictory or superseded candidate claims, budget/limit-displaced evidence, and
//! degraded backend fallbacks without mutating rendered `compiled_text`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use serde::{Deserialize, Serialize};

/// Maximum number of per-container partial-span entries emitted in a single response.
pub const MAX_PARTIAL_CONTAINERS: usize = 16;

/// One cleanly resolved explicit `supersedes_fact_id` link present in the retrieval pack.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResolvedSupersession {
    pub active_fact_id: i64,
    pub superseded_fact_id: i64,
    pub active_citation: String,
    pub superseded_citation: String,
}

/// True when the query likely asks about replacement, prior values, or change history.
pub fn query_signals_replacement_history(query: &str) -> bool {
    let lower = query.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    const PHRASES: &[&str] = &[
        "changed from",
        "what changed",
        "handover",
    ];
    if PHRASES.iter().any(|p| lower.contains(p)) {
        return true;
    }
    const TOKENS: &[&str] = &[
        "replaced",
        "replace",
        "previous",
        "prior",
        "former",
        "earlier",
        "old",
        "history",
        "before",
        "supersede",
        "superseded",
        "audit",
    ];
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| TOKENS.contains(&w))
}

/// Non-leaking summary of query matches in a `(corpus, layer)` scope outside the caller filter.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MatchingScope {
    pub corpus: String,
    pub layer: String,
    pub match_count: usize,
}

/// Summary of a multi-part container (episode, chunked fact series, multi-episode source,
/// multi-chunk vault/code file, or structured aggregate series) where some spans were
/// selected/returned and sibling spans in authorized scope remain unretrieved.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PartialSourceSpan {
    pub container_id: String,
    pub container_kind: String,
    pub retrieved_spans: usize,
    pub total_spans: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus: Option<String>,
}

pub(crate) fn partial_source_call_key(
    layer: Option<&str>,
    corpus: Option<&str>,
    container_id: &str,
) -> String {
    match (layer, corpus) {
        (Some(layer), Some(corpus)) => format!("{layer}\u{1e}{corpus}\u{1e}{container_id}"),
        _ => container_id.to_string(),
    }
}

/// Keep public container IDs stable and retain the scoped call only until
/// finalize has deduplicated and bounded the partial containers.
#[derive(Default)]
pub(crate) struct PartialDiagnostics {
    pub spans: Vec<PartialSourceSpan>,
    pub source_calls: BTreeMap<String, String>,
}

/// Backward-compatible structured completeness diagnostic block attached to
/// `/v1/context/compile`, `/v1/search`, and MCP compile/search responses.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompletenessReport {
    /// True only when at least one item/result was returned and no incompleteness
    /// or degradation flag is active.
    pub is_complete: bool,
    /// Primary summary classification:
    /// `"complete" | "missing" | "excluded" | "partially_retrieved" | "contradictory" | "budget_displaced" | "degraded"`.
    pub completeness_status: String,
    /// All active incompleteness dimensions in canonical order.
    #[serde(default)]
    pub flags: Vec<String>,
    /// True when no matching evidence exists anywhere in the store or vault.
    pub missing: bool,
    /// True when matching evidence was filtered out by `layer`/`corpus`, `as_of`,
    /// durable source withdrawal, or caller active-tail exclusions.
    pub excluded: bool,
    /// Distinct exclusion categories observed (`"scope_filter"`, `"temporal_filter"`,
    /// `"withdrawn"`, `"active_tail"`). Never leaks excluded text, titles, or IDs.
    #[serde(default)]
    pub exclusion_reasons: Vec<String>,
    /// Count of excluded matching records/candidates observed across active categories.
    #[serde(default)]
    pub excluded_count: usize,
    /// True when a selected chunked/multi-part episode, source, vault page, or aggregate
    /// series has unretrieved sibling spans in authorized scope.
    pub partially_retrieved: bool,
    /// Total count of partially retrieved multi-part containers detected.
    #[serde(default)]
    pub partial_container_count: usize,
    /// Bounded list (up to [`MAX_PARTIAL_CONTAINERS`]) of partially retrieved containers.
    #[serde(default)]
    pub partial_containers: Vec<PartialSourceSpan>,
    /// True when conflicting active claims, explicit page conflicts, or superseded claims
    /// were detected among candidates or matching records.
    pub contradictory: bool,
    /// Distinct contradiction/supersession categories observed (`"conflicting_active_triples"`,
    /// `"superseded_candidates"`, `"superseded_in_store"`, `"role_supersession_blocked"`,
    /// `"explicit_page_conflict"`).
    #[serde(default)]
    pub contradiction_reasons: Vec<String>,
    /// Count of conflicting claim groups and superseded candidates detected.
    #[serde(default)]
    pub contradiction_count: usize,
    /// True when eligible above-floor evidence was dropped due to token budget,
    /// whole-item reader capacity, or search/stage-1 candidate limit.
    pub budget_displaced: bool,
    /// Count of eligible above-floor items dropped due to budget, capacity, or limit.
    #[serde(default)]
    pub budget_displaced_count: usize,
    /// Estimated token sum of budget-displaced compile candidates (`0` for search limit truncation).
    #[serde(default)]
    pub budget_displaced_tokens: usize,
    /// True when embedding or external rerank sidecars fell back during retrieval.
    #[serde(default)]
    pub degraded: bool,
    /// True when at least one clean explicit supersession chain touches returned evidence.
    #[serde(default)]
    pub has_superseded_history: bool,
    /// Clean supersession pairs (active successor plus non-withdrawn superseded predecessor).
    #[serde(default)]
    pub resolved_supersessions: Vec<ResolvedSupersession>,
    /// Suggested recovery action: `"retry_increase_budget"`, `"retry_broaden_scope"`, or absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_action: Option<String>,
    /// Suggested `token_budget` for a follow-up `memory_compile_context` retry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_token_budget: Option<usize>,
    /// Human-readable retry guidance safe to surface to agents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_hint: Option<String>,
    /// Other active scopes with FTS matches (counts only; no titles, text, or IDs).
    #[serde(default)]
    pub other_matching_scopes: Vec<MatchingScope>,
}

impl Default for CompletenessReport {
    fn default() -> Self {
        Self {
            is_complete: false,
            completeness_status: "missing".to_string(),
            flags: vec!["missing".to_string()],
            missing: true,
            excluded: false,
            exclusion_reasons: Vec::new(),
            excluded_count: 0,
            partially_retrieved: false,
            partial_container_count: 0,
            partial_containers: Vec::new(),
            contradictory: false,
            contradiction_reasons: Vec::new(),
            contradiction_count: 0,
            budget_displaced: false,
            budget_displaced_count: 0,
            budget_displaced_tokens: 0,
            degraded: false,
            has_superseded_history: false,
            resolved_supersessions: Vec::new(),
            recommended_action: None,
            recommended_token_budget: None,
            recovery_hint: None,
            other_matching_scopes: Vec::new(),
        }
    }
}

impl CompletenessReport {
    /// Normalize derived booleans, deduplicate reason lists, enforce canonical flag ordering,
    /// and compute `is_complete` + `completeness_status` deterministically.
    pub fn finalize(&mut self, has_returned_items: bool) {
        dedup_preserve_order(&mut self.exclusion_reasons);
        dedup_preserve_order(&mut self.contradiction_reasons);

        self.excluded = !self.exclusion_reasons.is_empty() || self.excluded_count > 0;
        if self.excluded && self.excluded_count == 0 {
            self.excluded_count = self.exclusion_reasons.len();
        }

        // Deduplicate partial_containers by scoped key, keeping minimal ratio.
        let mut by_key: BTreeMap<(String, String, Option<String>, Option<String>), PartialSourceSpan> =
            BTreeMap::new();
        for span in self.partial_containers.drain(..) {
            let min_spans = if is_cold_payload_partial(&span) { 1 } else { 2 };
            if span.total_spans < min_spans || span.retrieved_spans >= span.total_spans {
                continue;
            }
            let key = (
                span.container_kind.clone(),
                span.container_id.clone(),
                span.layer.clone(),
                span.corpus.clone(),
            );
            match by_key.get_mut(&key) {
                Some(existing) => {
                    existing.retrieved_spans = existing.retrieved_spans.min(span.retrieved_spans);
                    existing.total_spans = existing.total_spans.max(span.total_spans);
                }
                None => {
                    by_key.insert(key, span);
                }
            }
        }
        let all_partials: Vec<PartialSourceSpan> = by_key.into_values().collect();
        self.partial_container_count = all_partials.len();
        self.partial_containers = all_partials.into_iter().take(MAX_PARTIAL_CONTAINERS).collect();
        self.partially_retrieved = self.partial_container_count > 0;

        self.contradictory = !self.contradiction_reasons.is_empty() || self.contradiction_count > 0;
        if self.contradictory && self.contradiction_count == 0 {
            self.contradiction_count = self.contradiction_reasons.len();
        }

        self.budget_displaced = self.budget_displaced_count > 0;

        // Evidence is genuinely missing only when nothing was returned AND no matching
        // evidence was excluded, budget-displaced, or superseded/contradictory.
        self.missing = !has_returned_items
            && !self.excluded
            && !self.budget_displaced
            && !self.contradictory;

        let mut flags = Vec::new();
        if self.missing {
            flags.push("missing".to_string());
        }
        if self.excluded {
            flags.push("excluded".to_string());
        }
        if self.partially_retrieved {
            flags.push("partially_retrieved".to_string());
        }
        if self.contradictory {
            flags.push("contradictory".to_string());
        }
        if self.budget_displaced {
            flags.push("budget_displaced".to_string());
        }
        if self.degraded {
            flags.push("degraded".to_string());
        }
        self.flags = flags;

        self.is_complete = has_returned_items && self.flags.is_empty();
        let scope_excluded = self
            .exclusion_reasons
            .iter()
            .any(|r| r == "excluded_by_scope");
        let excluded_status = if scope_excluded {
            "excluded_by_scope".to_string()
        } else if self.excluded {
            "excluded".to_string()
        } else {
            String::new()
        };
        self.completeness_status = if self.is_complete {
            "complete".to_string()
        } else if !has_returned_items {
            if self.budget_displaced {
                "budget_displaced".to_string()
            } else if self.excluded {
                excluded_status
            } else if self.contradictory {
                "contradictory".to_string()
            } else if self.degraded {
                "degraded".to_string()
            } else {
                "missing".to_string()
            }
        } else if self.contradictory {
            "contradictory".to_string()
        } else if self.budget_displaced {
            "budget_displaced".to_string()
        } else if self.partially_retrieved {
            "partially_retrieved".to_string()
        } else if self.excluded {
            excluded_status
        } else if self.degraded {
            "degraded".to_string()
        } else {
            "missing".to_string()
        };
    }

    pub fn add_exclusion(&mut self, reason: &str, count: usize) {
        if count > 0 {
            self.exclusion_reasons.push(reason.to_string());
            self.excluded_count = self.excluded_count.saturating_add(count);
        }
    }

    pub fn add_contradiction(&mut self, reason: &str, count: usize) {
        if count > 0 {
            self.contradiction_reasons.push(reason.to_string());
            self.contradiction_count = self.contradiction_count.saturating_add(count);
        }
    }

    /// Attach resolved chains and strip false-positive supersession contradiction flags.
    pub fn apply_resolved_supersessions(&mut self, resolved: Vec<ResolvedSupersession>, has_items: bool) {
        self.has_superseded_history = !resolved.is_empty();
        self.resolved_supersessions = resolved;
        if !has_items || self.resolved_supersessions.is_empty() {
            return;
        }
        if self
            .contradiction_reasons
            .iter()
            .any(|r| r == "superseded_in_store" || r == "superseded_candidates")
        {
            self.contradiction_reasons.retain(|r| {
                r != "superseded_in_store" && r != "superseded_candidates"
            });
            dedup_preserve_order(&mut self.contradiction_reasons);
            if self.contradiction_reasons.is_empty() {
                self.contradiction_count = 0;
                self.contradictory = false;
            } else if self.contradiction_count <= self.contradiction_reasons.len() {
                self.contradiction_count = self.contradiction_reasons.len();
                self.contradictory = true;
            } else {
                self.contradictory = true;
            }
        }
    }
}

/// Build per-item line prefixes for supersession rendering. Empty when no superseded
/// fact is present in `selected`, preserving legacy `compiled_text` byte identity.
pub fn build_supersession_line_prefixes(
    selected_ids: &HashSet<String>,
    resolved: &[ResolvedSupersession],
) -> HashMap<String, String> {
    let superseded_in_pack = resolved.iter().any(|r| {
        selected_ids.contains(&format!("fact:{}", r.superseded_fact_id))
    });
    if !superseded_in_pack {
        return HashMap::new();
    }
    let mut out = HashMap::new();
    for link in resolved {
        let active_id = format!("fact:{}", link.active_fact_id);
        let pred_id = format!("fact:{}", link.superseded_fact_id);
        let active_selected = selected_ids.contains(&active_id);
        let pred_selected = selected_ids.contains(&pred_id);
        if active_selected {
            out.insert(
                active_id.clone(),
                format!(
                    "[CURRENT, supersedes {}] ",
                    link.superseded_citation
                ),
            );
        }
        if pred_selected {
            let pfx = if active_selected {
                format!("[SUPERSEDED by {}] ", link.active_citation)
            } else {
                "[SUPERSEDED] ".to_string()
            };
            out.insert(pred_id, pfx);
        }
    }
    out
}

/// Tokenize lowercase alphanumeric terms for overlap checks (non-stopword when possible).
pub fn tokenize_lexical_terms(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|t| t.len() >= 2)
        .map(|t| t.to_ascii_lowercase())
        .collect()
}

/// True when any non-stopword query token appears in the selected item bodies.
pub fn selected_covers_query_terms(query: &str, selected_texts: impl IntoIterator<Item = impl AsRef<str>>) -> bool {
    let mut terms: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|t| t.len() >= 2)
        .map(|t| t.to_ascii_lowercase())
        .filter(|t| !crate::memory::is_fts5_stop_word(t))
        .collect();
    if terms.is_empty() {
        terms = query
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
            .filter(|t| t.len() >= 2)
            .map(|t| t.to_ascii_lowercase())
            .collect();
    }
    if terms.is_empty() {
        return true;
    }
    let hay: HashSet<String> = selected_texts
        .into_iter()
        .flat_map(|t| tokenize_lexical_terms(t.as_ref()))
        .collect();
    terms.iter().any(|qt| hay.contains(qt))
}

/// Apply cross-corpus scope exclusion metadata without leaking foreign-scope content.
pub fn apply_cross_scope_exclusion(
    report: &mut CompletenessReport,
    scopes: Vec<MatchingScope>,
    total_other_matches: usize,
) {
    if total_other_matches == 0 || scopes.is_empty() {
        return;
    }
    let mut sorted = scopes;
    sorted.sort_by(|a, b| {
        b.match_count
            .cmp(&a.match_count)
            .then_with(|| a.corpus.cmp(&b.corpus))
            .then_with(|| a.layer.cmp(&b.layer))
    });
    sorted.truncate(5);
    report.exclusion_reasons.retain(|r| r != "scope_filter");
    report.excluded_count = total_other_matches;
    if !report
        .exclusion_reasons
        .iter()
        .any(|r| r == "excluded_by_scope")
    {
        report.exclusion_reasons.push("excluded_by_scope".to_string());
    }
    report.other_matching_scopes = sorted;
    report.excluded = true;
    report.recommended_action = Some("retry_broaden_scope".to_string());
    let example = report
        .other_matching_scopes
        .first()
        .map(|s| format!("corpus={}, layer={}", s.corpus, s.layer))
        .unwrap_or_else(|| "another scope".to_string());
    report.recovery_hint = Some(format!(
        "{} matching record(s) exist outside the requested scope (e.g. {}). Retry without restricting corpus/layer or query that scope.",
        total_other_matches, example
    ));
}

/// Distinctive lexical query terms (len >= 3, lowercase, excluding FTS stopwords).
pub fn distinctive_query_terms(query: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for t in query
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|t| t.len() >= 3)
        .map(|t| t.to_ascii_lowercase())
        .filter(|t| !crate::memory::is_fts5_stop_word(t))
    {
        if seen.insert(t.clone()) {
            out.push(t);
        }
    }
    out
}

/// Count how many distinctive terms appear in `text`.
pub fn count_distinctive_term_overlap(terms: &[String], text: &str) -> usize {
    if terms.is_empty() {
        return 0;
    }
    let hay = tokenize_lexical_terms(text);
    terms.iter().filter(|t| hay.contains(*t)).count()
}

/// Max distinctive-term overlap across a set of item bodies.
pub fn best_distinctive_overlap<'a>(
    terms: &[String],
    selected_texts: impl IntoIterator<Item = &'a str>,
) -> usize {
    selected_texts
        .into_iter()
        .map(|t| count_distinctive_term_overlap(terms, t))
        .max()
        .unwrap_or(0)
}

/// Whether a low-overlap or empty in-scope result should trigger the cross-scope FTS probe.
pub fn should_run_cross_scope_probe(
    layer: Option<&str>,
    corpus: Option<&str>,
    query: &str,
    selected_texts: impl IntoIterator<Item = impl AsRef<str>>,
    selected_empty: bool,
) -> bool {
    if layer.is_none() && corpus.is_none() {
        return false;
    }
    let terms = distinctive_query_terms(query);
    if terms.is_empty() {
        return selected_empty;
    }
    let selected_owned: Vec<String> = selected_texts
        .into_iter()
        .map(|t| t.as_ref().to_string())
        .collect();
    let best = if selected_empty {
        0
    } else {
        best_distinctive_overlap(
            &terms,
            selected_owned.iter().map(|s| s.as_str()),
        )
    };
    let ratio = best as f64 / terms.len() as f64;
    selected_empty || ratio < 0.35 || best <= 1
}

/// Whether another scope's best overlap beats in-scope overlap enough to emit `excluded_by_scope`.
pub fn other_scope_beats_in_scope(
    best_in_scope_overlap: usize,
    other_best_overlap: usize,
    selected_empty: bool,
) -> bool {
    if other_best_overlap <= best_in_scope_overlap {
        return false;
    }
    if selected_empty {
        other_best_overlap >= 1
    } else {
        other_best_overlap >= 2
    }
}

/// Populate actionable budget / partial-container recovery hints (structured JSON only).
pub fn apply_actionable_recovery_hints(
    report: &mut CompletenessReport,
    token_budget: usize,
    tokens_used: usize,
) {
    apply_scoped_recovery_hints(report, token_budget, tokens_used, &BTreeMap::new());
}

fn is_cold_payload_partial(p: &PartialSourceSpan) -> bool {
    p.container_kind == "source_ref"
        && p.retrieved_spans == 0
        && !p.container_id.starts_with("source_episode_group:")
}

pub(crate) fn apply_scoped_recovery_hints(
    report: &mut CompletenessReport,
    token_budget: usize,
    tokens_used: usize,
    source_calls: &BTreeMap<String, String>,
) {
    apply_base_recovery_hints(report, token_budget, tokens_used);
    if !report.budget_displaced
        && let Some(p) = report
            .partial_containers
            .iter()
            .find(|p| is_cold_payload_partial(p))
    {
        let max_pos = p.total_spans.saturating_sub(1);
        let call_key = partial_source_call_key(
            p.layer.as_deref(),
            p.corpus.as_deref(),
            &p.container_id,
        );
        if let Some(call) = source_calls
            .get(&call_key)
            .or_else(|| source_calls.get(&p.container_id))
            .cloned()
            .or_else(|| {
                span_call(
                    &p.container_id,
                    0,
                    0,
                    p.layer
                        .as_deref()
                        .zip(p.corpus.as_deref()),
                )
            })
        {
            report.recovery_hint = Some(format!(
                "Cold payload stub only; valid chunk_start is 0..{max_pos} (chunk indices are NOT line numbers). Pick only the needed chunk range from the Chunk index, e.g. {call}."
            ));
            return;
        }
    }
    if let Some(hint) = &mut report.recovery_hint
        && let Some(call) = report.partial_containers.iter()
            .filter(|p| p.container_kind == "source_ref")
            .find_map(|p| {
                let call_key = partial_source_call_key(
                    p.layer.as_deref(),
                    p.corpus.as_deref(),
                    &p.container_id,
                );
                if let Some(call) = source_calls
                    .get(&call_key)
                    .or_else(|| source_calls.get(&p.container_id))
                {
                    return Some(call.clone());
                }
                // Direct callers can supply the source reference as the ID.
                if p.container_id.starts_with("source_episode_group:") {
                    return None;
                }
                span_call(
                    &p.container_id,
                    0,
                    p.total_spans.saturating_sub(1) as i64,
                    p.layer.as_deref().zip(p.corpus.as_deref()),
                )
            })
    {
        hint.push_str(&format!(" Retrieve omitted chunks with {call}."));
    }
}

pub(crate) fn span_call(source: &str, start: i64, last: i64, scope: Option<(&str, &str)>) -> Option<String> {
    if source.trim().is_empty()
        || source.chars().count() > crate::memory::MAX_SOURCE_REF_CHARS
        || source.chars().any(char::is_control)
        || source.contains(['\u{2028}', '\u{2029}'])
        || crate::redaction::check_secrets(source).is_err()
    {
        return None;
    }
    let source = serde_json::to_string(source).ok()?;
    let end = last.min(start.saturating_add(crate::memory::MAX_SPAN_CHUNKS as i64 - 1));
    let filters = scope.map_or_else(String::new, |(layer, corpus)| {
        format!(", layer=\"{layer}\", corpus=\"{corpus}\"")
    });
    let call = format!(
        "memory_expand_span(source_ref={source}, chunk_start={start}, chunk_end={end}{filters})"
    );
    Some(call.replace(']', ""))
}

fn apply_base_recovery_hints(report: &mut CompletenessReport, token_budget: usize, tokens_used: usize) {
    let preserve_broaden_scope =
        report.recommended_action.as_deref() == Some("retry_broaden_scope");

    if report.budget_displaced && report.budget_displaced_count > 0 {
        let mut missing_tokens = report.budget_displaced_tokens;
        if report.partially_retrieved {
            let partial_est: usize = report
                .partial_containers
                .iter()
                .map(|p| {
                    let miss = p.total_spans.saturating_sub(p.retrieved_spans);
                    miss.saturating_mul(64)
                })
                .sum();
            missing_tokens = missing_tokens.max(partial_est);
        }
        let rec = (((tokens_used.saturating_add(missing_tokens)) as f64 * 1.15).ceil() as usize)
            .max(token_budget.saturating_add(missing_tokens).saturating_add(64))
            .min(65_536);
        report.recommended_token_budget = Some(rec);
        report.recommended_action = Some("retry_increase_budget".to_string());
        let partial_note = if report.partially_retrieved {
            let missing_spans: usize = report
                .partial_containers
                .iter()
                .map(|p| p.total_spans.saturating_sub(p.retrieved_spans))
                .sum();
            format!(" (including {missing_spans} partial container span(s) omitted)")
        } else {
            String::new()
        };
        report.recovery_hint = Some(format!(
            "{} matching item(s) (~{} tokens) were omitted by token_budget={}. Retry memory_compile_context with token_budget={}.{}",
            report.budget_displaced_count,
            missing_tokens,
            token_budget,
            rec,
            partial_note
        ));
        return;
    }
    if report.partially_retrieved {
        report.recommended_action = Some("retry_refine_query".to_string());
        report.recovery_hint = Some(
            "Multi-part content remains unretrieved; raising token_budget will not add more spans. Refine the query, broaden scope, or retrieve sibling spans explicitly.".to_string(),
        );
        return;
    }
    if !preserve_broaden_scope {
        report.recommended_action = None;
        report.recommended_token_budget = None;
        report.recovery_hint = None;
    }
}

/// Whether `THALADEX_INCOMPLETE_INLINE_NOTICE=1` enables the L2b trailing notice line.
pub fn incomplete_inline_notice_enabled() -> bool {
    std::env::var("THALADEX_INCOMPLETE_INLINE_NOTICE")
        .map(|v| v.trim() == "1")
        .unwrap_or(false)
}

/// L2b: append one compact trailing incompleteness line without altering leading HTML comment.
pub fn maybe_append_incomplete_inline_notice(compiled_text: &mut String, report: &CompletenessReport) {
    if !incomplete_inline_notice_enabled() {
        return;
    }
    if report.is_complete {
        return;
    }
    if !(report.budget_displaced || report.partially_retrieved || report.excluded) {
        return;
    }
    let Some(hint) = report.recovery_hint.as_ref() else {
        return;
    };
    compiled_text.push_str(&format!(
        "\n[INCOMPLETE_MEMORY: {} - {}]",
        report.completeness_status, hint
    ));
}

fn dedup_preserve_order(items: &mut Vec<String>) {
    let mut seen = HashSet::new();
    items.retain(|s| seen.insert(s.clone()));
}

/// Parse leading or embedded `[Chunk k/N]` frames inside item text and return `(k, N)`.
pub fn extract_chunk_frames(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    while pos + 9 < bytes.len() {
        let Some(rel) = text[pos..].find("[Chunk ") else {
            break;
        };
        let start = pos + rel + 7;
        let rest = &text[start..];
        let Some(close_rel) = rest.find(']') else {
            break;
        };
        let spec = &rest[..close_rel];
        if let Some((k_str, n_str)) = spec.split_once('/')
            && let (Ok(k), Ok(n)) = (k_str.trim().parse::<usize>(), n_str.trim().parse::<usize>())
            && k >= 1
            && n > 1
            && k <= n
        {
            out.push((k, n));
        }
        pos = start + close_rel + 1;
    }
    out
}

/// Derive container key for in-memory `[Chunk k/N]` detection (`episode:<id>` when present,
/// else citation prefix before `#`, else item id).
pub fn derive_chunk_container_id(
    item_id: &str,
    citation: &str,
    episode_key: Option<&str>,
) -> String {
    if let Some(ep) = episode_key.filter(|s| !s.is_empty()) {
        return ep.to_string();
    }
    if let Some((prefix, _)) = citation.split_once('#')
        && prefix.starts_with("episode:")
    {
        return prefix.to_string();
    }
    item_id.to_string()
}

/// Detect partial `[Chunk k/N]` series and partial structured aggregate warnings from
/// selected items (`(id, kind, citation, text, episode_key, corpus, layer)`) and `joined_refs`.
pub fn detect_in_memory_partial_spans<'a, I>(
    selected_items: I,
    joined_refs: &BTreeMap<String, Vec<String>>,
) -> Vec<PartialSourceSpan>
where
    I: IntoIterator<Item = (
        &'a str,
        &'a str,
        &'a str,
        &'a str,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
    )>,
{
    struct ChunkRow {
        ep_id: String,
        corpus: Option<String>,
        layer: Option<String>,
        k: usize,
        n: usize,
        joined_bonus: usize,
    }

    let mut agg_partials: Vec<PartialSourceSpan> = Vec::new();
    let mut rows: Vec<ChunkRow> = Vec::new();

    for (id, kind, citation, text, ep_key, corpus, layer) in selected_items {
        if kind == "computed_aggregate"
            && (text.contains("WARNING: Partial series") || text.contains("WARNING: Cap reached"))
        {
            agg_partials.push(PartialSourceSpan {
                container_id: id.to_string(),
                container_kind: "aggregate_series".to_string(),
                retrieved_spans: 1,
                total_spans: 2,
                layer: None,
                corpus: None,
            });
        }
        let frames = extract_chunk_frames(text);
        if frames.is_empty() {
            continue;
        }
        let ep_id = derive_chunk_container_id(id, citation, ep_key);
        let joined_fact_bonus = if frames.len() == 1 {
            joined_refs
                .get(id)
                .map(|refs| refs.iter().filter(|r| r.starts_with("fact:")).count())
                .unwrap_or(0)
        } else {
            0
        };
        let corpus_s = corpus.filter(|s| !s.is_empty()).map(str::to_string);
        let layer_s = layer.filter(|s| !s.is_empty()).map(str::to_string);
        for (k, n) in frames {
            rows.push(ChunkRow {
                ep_id: ep_id.clone(),
                corpus: corpus_s.clone(),
                layer: layer_s.clone(),
                k,
                n,
                joined_bonus: joined_fact_bonus,
            });
        }
    }

    let mut cross_handled: HashSet<(String, String, usize)> = HashSet::new();
    let mut series_chunks: BTreeMap<String, (BTreeSet<usize>, usize, usize)> = BTreeMap::new();

    // Cross-episode union when each episode has at most one distinct k for a shared (corpus, layer, N).
    let mut scope_n_eps: BTreeMap<(String, String, usize), BTreeMap<String, BTreeSet<usize>>> =
        BTreeMap::new();
    for row in &rows {
        if let (Some(corpus), Some(layer)) = (&row.corpus, &row.layer) {
            scope_n_eps
                .entry((corpus.clone(), layer.clone(), row.n))
                .or_default()
                .entry(row.ep_id.clone())
                .or_default()
                .insert(row.k);
        }
    }
    for ((corpus, layer, total_n), ep_ks) in scope_n_eps {
        let multi_k_episode = ep_ks.values().any(|ks| ks.len() > 1);
        if multi_k_episode || total_n <= 1 {
            continue;
        }
        let mut union_k: BTreeSet<usize> = BTreeSet::new();
        let mut joined_bonus = 0usize;
        for row in &rows {
            if row.corpus.as_deref() == Some(corpus.as_str())
                && row.layer.as_deref() == Some(layer.as_str())
                && row.n == total_n
            {
                union_k.insert(row.k);
                joined_bonus = joined_bonus.max(row.joined_bonus);
            }
        }
        cross_handled.insert((corpus.clone(), layer.clone(), total_n));
        let cid = format!("series:{corpus}:{layer}:N={total_n}");
        let entry = series_chunks
            .entry(cid)
            .or_insert_with(|| (BTreeSet::new(), 0, 0));
        entry.0.extend(union_k);
        entry.2 = entry.2.max(total_n);
        entry.1 = entry.1.max(joined_bonus);
    }

    // Per-episode grouping for rows not covered by cross-episode series merge.
    for row in &rows {
        if let (Some(corpus), Some(layer)) = (&row.corpus, &row.layer)
            && cross_handled.contains(&(corpus.clone(), layer.clone(), row.n))
        {
            continue;
        }
        let cid = row.ep_id.clone();
        let entry = series_chunks
            .entry(cid)
            .or_insert_with(|| (BTreeSet::new(), 0, 0));
        entry.0.insert(row.k);
        entry.2 = entry.2.max(row.n);
        entry.1 = entry.1.max(row.joined_bonus);
    }

    let mut partials = agg_partials;
    for (cid, (seen_k, joined_bonus, total_n)) in series_chunks {
        if total_n > 1 {
            let covered = seen_k.len().saturating_add(joined_bonus);
            if covered < total_n {
                partials.push(PartialSourceSpan {
                    container_id: cid,
                    container_kind: "chunked_fact_series".to_string(),
                    retrieved_spans: covered.max(1),
                    total_spans: total_n,
                    layer: None,
                    corpus: None,
                });
            }
        }
    }
    partials
}
