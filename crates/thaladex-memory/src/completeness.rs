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

/// Summary of a multi-part container (episode, chunked fact series, multi-episode source,
/// multi-chunk vault/code file, or structured aggregate series) where some spans were
/// selected/returned and sibling spans in authorized scope remain unretrieved.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PartialSourceSpan {
    pub container_id: String,
    pub container_kind: String,
    pub retrieved_spans: usize,
    pub total_spans: usize,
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

        // Deduplicate partial_containers by (container_kind, container_id), keeping minimal ratio.
        let mut by_key: BTreeMap<(String, String), PartialSourceSpan> = BTreeMap::new();
        for span in self.partial_containers.drain(..) {
            if span.total_spans <= 1 || span.retrieved_spans >= span.total_spans {
                continue;
            }
            let key = (span.container_kind.clone(), span.container_id.clone());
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
        self.completeness_status = if self.is_complete {
            "complete".to_string()
        } else if !has_returned_items {
            if self.budget_displaced {
                "budget_displaced".to_string()
            } else if self.excluded {
                "excluded".to_string()
            } else if self.contradictory {
                "contradictory".to_string()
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
            "excluded".to_string()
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
/// selected items (`(id, kind, citation, text, episode_key)`) and `joined_refs`.
pub fn detect_in_memory_partial_spans<'a, I>(
    selected_items: I,
    joined_refs: &BTreeMap<String, Vec<String>>,
) -> Vec<PartialSourceSpan>
where
    I: IntoIterator<Item = (&'a str, &'a str, &'a str, &'a str, Option<&'a str>)>,
{
    let mut series_chunks: BTreeMap<String, (BTreeSet<usize>, usize, usize)> = BTreeMap::new();
    let mut agg_partials: Vec<PartialSourceSpan> = Vec::new();

    for (id, kind, citation, text, ep_key) in selected_items {
        if kind == "computed_aggregate"
            && (text.contains("WARNING: Partial series") || text.contains("WARNING: Cap reached"))
        {
            agg_partials.push(PartialSourceSpan {
                container_id: id.to_string(),
                container_kind: "aggregate_series".to_string(),
                retrieved_spans: 1,
                total_spans: 2,
            });
        }
        let frames = extract_chunk_frames(text);
        if frames.is_empty() {
            continue;
        }
        let cid = derive_chunk_container_id(id, citation, ep_key);
        let joined_fact_bonus = if frames.len() == 1 {
            joined_refs
                .get(id)
                .map(|refs| refs.iter().filter(|r| r.starts_with("fact:")).count())
                .unwrap_or(0)
        } else {
            0
        };
        let entry = series_chunks
            .entry(cid)
            .or_insert_with(|| (BTreeSet::new(), 0, 0));
        for (k, n) in frames {
            entry.0.insert(k);
            entry.2 = entry.2.max(n);
        }
        entry.1 = entry.1.saturating_add(joined_fact_bonus);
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
                });
            }
        }
    }
    partials
}
