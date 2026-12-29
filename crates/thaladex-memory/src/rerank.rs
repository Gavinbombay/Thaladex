pub use crate::config::RerankMode;
use crate::config::Config;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

static RERANK_CONDITIONAL_SKIPPED: AtomicU64 = AtomicU64::new(0);
static RERANK_CONDITIONAL_INVOKED: AtomicU64 = AtomicU64::new(0);

/// Return `(skipped_count, invoked_count)` for `Combined` mode conditional-margin gating.
pub fn rerank_conditional_stats() -> (u64, u64) {
    (
        RERANK_CONDITIONAL_SKIPPED.load(Ordering::Relaxed),
        RERANK_CONDITIONAL_INVOKED.load(Ordering::Relaxed),
    )
}

/// Reset conditional-margin skip/invoke counters (primarily for deterministic tests).
pub fn reset_rerank_conditional_stats() {
    RERANK_CONDITIONAL_SKIPPED.store(0, Ordering::Relaxed);
    RERANK_CONDITIONAL_INVOKED.store(0, Ordering::Relaxed);
}

/// Upper bound on Stage-2 rerank candidates enforced uniformly across memory,
/// compiler, and vault search call sites.
pub const MAX_RERANK_CANDIDATES: usize = 60;

/// Default Stage-2 rerank candidate fetch target for `/v1/search` memory hits.
pub const DEFAULT_SEARCH_RERANK_CANDIDATES: usize = 24;

/// Resolve the effective candidate window sent to Stage-2 reranking, respecting
/// `config.rerank_candidates` (clamped to `1..=MAX_RERANK_CANDIDATES`) and the
/// available candidate pool length.
pub fn effective_rerank_limit(config: &Config, pool_len: usize, default_cap: usize) -> usize {
    let cap = config
        .rerank_candidates
        .unwrap_or(default_cap)
        .clamp(1, MAX_RERANK_CANDIDATES);
    cap.min(pool_len)
}

/// Stage-1 hybrid fetch width before Stage-2 reranking in compile search.
///
/// Combined and External modes widen the retrieval pool to match the effective
/// Stage-2 rerank window (`config.rerank_candidates`, defaulting to
/// [`MAX_RERANK_CANDIDATES`], clamped to `1..=MAX_RERANK_CANDIDATES`) so every
/// widened Stage-1 hit is scored by Stage-2 with zero un-reranked overflow.
/// Rust-heuristic and Off modes keep the caller `max_candidates` limit unchanged.
pub fn effective_stage1_pool_limit(
    config: &Config,
    max_candidates: usize,
    mode: RerankMode,
) -> usize {
    match mode {
        RerankMode::Combined | RerankMode::External => {
            let rerank_cap = config
                .rerank_candidates
                .unwrap_or(MAX_RERANK_CANDIDATES)
                .clamp(1, MAX_RERANK_CANDIDATES);
            max_candidates.max(rerank_cap)
        }
        RerankMode::RustHeuristic | RerankMode::Off => max_candidates,
    }
}

/// Remove episode metadata wrappers whenever at least one active non-empty child
/// fact from the same episode is already present in Stage-1 hits so wrappers
/// neither waste rerank slots nor consume per-episode packing budget.
fn clause_has_exception_cue(clause: &str) -> bool {
    let lower = clause.to_ascii_lowercase();
    const PHRASES: &[&str] = &[
        "only if",
        "only when",
        "only for",
        "do not",
        "don't",
        "does not",
        "doesn't",
        "carve-out",
        "carve out",
        "other than",
        "apart from",
        "subject to",
    ];
    if PHRASES.iter().any(|p| lower.contains(p)) {
        return true;
    }
    const WORDS: &[&str] = &[
        "except",
        "unless",
        "excluding",
        "exclude",
        "excluded",
        "not",
        "never",
        "without",
        "however",
        "but",
        "caveat",
        "override",
        "exempt", "exemption", "exemptions",
        "prohibited",
        "forbidden",
        "cannot",
        "cant",
        "no",
        "non",
    ];
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| WORDS.contains(&w))
}

/// Strip a leading synthetic `[Chunk k/N]` framing marker if present.
fn strip_chunk_framing(text: &str) -> (bool, &str) {
    let trimmed = text.trim_start();
    if let Some(rest) = trimmed.strip_prefix("[Chunk ")
        && let Some(end) = rest.find(']') {
            let inner = &rest[..end];
            if let Some((k, n)) = inner.split_once('/')
                && !k.is_empty()
                    && !n.is_empty()
                    && k.bytes().all(|b| b.is_ascii_digit())
                    && n.bytes().all(|b| b.is_ascii_digit())
                {
                    return (true, rest[end + 1..].trim_start());
                }
        }
    (false, text)
}

/// Guard speaker-prefix cue extraction against mid-sentence or metadata date fragments.
fn extract_genuine_speaker_cue(body: &str) -> Option<String> {
    let first_line = body.lines().next()?.trim();
    let (raw_prefix, _) = first_line.split_once(": ")?;
    let prefix = raw_prefix.trim();
    if prefix.is_empty() || prefix.len() > 48 || prefix.contains('\n') {
        return None;
    }
    // Reject obvious date/metadata fragments that end with a preposition.
    let lower = prefix.to_ascii_lowercase();
    const PREP_TAILS: &[&str] = &[
        " on", " at", " by", " in", " to", " of", " for", " from", " with",
    ];
    if PREP_TAILS.iter().any(|p| lower.ends_with(p)) {
        return None;
    }
    // Reject multi-word lowercase fragments produced by mid-word sliding-window cuts.
    let starts_lower = prefix.chars().next().is_some_and(|c| c.is_ascii_lowercase());
    if starts_lower && prefix.split_whitespace().count() >= 2 {
        return None;
    }
    Some(lower)
}

fn token_jaccard_alnum(a: &str, b: &str) -> f64 {
    let ta: HashSet<String> = a
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(str::to_string)
        .collect();
    let tb: HashSet<String> = b
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(str::to_string)
        .collect();
    let union = ta.union(&tb).count();
    if union == 0 {
        return 1.0;
    }
    ta.intersection(&tb).count() as f64 / union as f64
}

fn extract_discriminators(text: &str) -> (HashSet<String>, HashSet<String>) {
    let (_, body) = strip_chunk_framing(text);
    let lower = body.to_ascii_lowercase();
    let mut nums: HashSet<String> = HashSet::new();
    let mut cues: HashSet<String> = HashSet::new();
    const CUE_WORDS: &[&str] = &[
        "except", "unless", "excluding", "exclude", "excluded", "not", "never",
        "without", "only", "no", "non", "prohibited", "forbidden", "cannot",
        "exempt", "however", "but", "before", "after", "until", "from",
    ];
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.is_empty() {
            continue;
        }
        if tok.chars().any(|c| c.is_ascii_digit()) {
            nums.insert(tok.to_string());
        }
        if CUE_WORDS.contains(&tok) {
            cues.insert(tok.to_string());
        }
    }
    // Preserve signs, units, single-letter identifiers, flags and explicit speakers.
    let mut after_number = false;
    for t in lower.split_whitespace() {
        let token = t.trim_matches(['.',',',';',':']);
        if token.chars().any(|c| c.is_ascii_digit()) {
            nums.insert(token.to_string());
            after_number = true;
        } else {
            if (after_number && matches!(token, "s"|"ms"|"us"|"h"|"g"|"kg"|"mb"|"mib"|"gb"|"gib"|"kb"|"kib"|"km"|"m"|"cm"))
                || (token.len()==1 && token!="a" && token!="i") || token.starts_with("--") {
                cues.insert(token.to_string());
            }
            after_number = false;
        }
    }
    if let Some(speaker) = extract_genuine_speaker_cue(body) {
        cues.insert(speaker);
    }
    (nums, cues)
}

/// D5: Return true when two non-identical texts carry distinct numeric, unit,
/// or polarity/exception discriminators so Jaccard dedup will not collapse them.
pub fn has_distinct_discriminator(a: &str, b: &str) -> bool {
    let (is_chunk_a, body_a) = strip_chunk_framing(a);
    let (is_chunk_b, body_b) = strip_chunk_framing(b);
    let (na, ca) = extract_discriminators(body_a);
    let (nb, cb) = extract_discriminators(body_b);
    if na == nb && ca == cb {
        return false;
    }
    // For pairs of sliding-window `[Chunk k/N]` segments with >= 3 non-empty lines,
    // skip truncated first/last boundary lines ONLY when interior similarity >= 0.85.
    if is_chunk_a && is_chunk_b {
        let la: Vec<&str> = body_a.lines().filter(|l| !l.trim().is_empty()).collect();
        let lb: Vec<&str> = body_b.lines().filter(|l| !l.trim().is_empty()).collect();
        if la.len() >= 3 && lb.len() >= 3 {
            let int_a = la[1..la.len() - 1].join("\n");
            let int_b = lb[1..lb.len() - 1].join("\n");
            if token_jaccard_alnum(&int_a, &int_b) >= 0.85 {
                let (ina, ica) = extract_discriminators(&int_a);
                let (inb, icb) = extract_discriminators(&int_b);
                return ina != inb || ica != icb;
            }
        }
    }
    true
}

fn clause_has_header_or_digit_cue(clause: &str) -> bool {
    let trimmed = clause.trim();
    if (trimmed.starts_with('[') && trimmed.ends_with(']')) || trimmed.starts_with('#') {
        return true;
    }
    trimmed
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| !tok.is_empty() && tok.chars().any(|c| c.is_ascii_digit()))
}

fn is_uuid_or_hex_id_token(raw: &str) -> bool {
    let trimmed = raw.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-');
    let parts: Vec<&str> = trimmed.split('-').collect();
    if parts.len() == 5
        && parts.iter().map(|s| s.len()).eq([8, 4, 4, 4, 12])
        && parts
            .iter()
            .all(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
        && trimmed.bytes().any(|b| b.is_ascii_digit())
    {
        return true;
    }
    trimmed.len() >= 8
        && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
        && trimmed.bytes().any(|b| b.is_ascii_digit())
        && trimmed.bytes().any(|b| b.is_ascii_alphabetic())
}

fn is_bare_index_range_or_fraction(tok: &str) -> bool {
    if tok.is_empty() {
        return false;
    }
    if tok.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    if let Some((a, b)) = tok.split_once('-').or_else(|| tok.split_once('/')) {
        return !a.is_empty()
            && !b.is_empty()
            && a.bytes().all(|c| c.is_ascii_digit())
            && b.bytes().all(|c| c.is_ascii_digit());
    }
    false
}

/// Return true strictly for detached opaque-ID container wrapper clauses
/// (e.g. "Context partition 1-3 for task <uuid>." or "Batch 1 for job <hex>.")
/// so genuine numeric policy clauses, dates, decimals, durations, headers, and
/// exception clauses are preserved with zero regression versus 079e58b.
#[cfg(test)]
#[test]
fn opaque_wrapper_preserves_currency_and_percent() {
    let id = "a1b2c3d4e5f67890";
    assert!(is_opaque_id_wrapper_clause(&format!("batch {id} 1-3")));
    assert!(!is_opaque_id_wrapper_clause(&format!("batch {id} 5%")));
    assert!(!is_opaque_id_wrapper_clause(&format!("batch {id} $5")));
}

fn is_opaque_id_wrapper_clause(clause: &str) -> bool {
    let trimmed = clause.trim();
    if trimmed.contains(['%', '$']) {
        return false;
    }
    if trimmed.is_empty()
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || trimmed.starts_with('#')
    {
        return false;
    }
    let mut saw_opaque_id = false;
    let mut saw_label = false;
    for raw in trimmed.split_whitespace() {
        let tok = raw.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '/');
        if tok.is_empty() {
            return false;
        }
        if is_uuid_or_hex_id_token(tok) {
            saw_opaque_id = true;
            continue;
        }
        if is_bare_index_range_or_fraction(tok) {
            continue;
        }
        let lower = tok.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "context"
                | "partition"
                | "batch"
                | "part"
                | "shard"
                | "chunk"
                | "export"
                | "record"
                | "item"
                | "doc"
                | "document"
                | "task"
                | "job"
                | "for"
                | "of"
                | "in"
                | "to"
                | "from"
                | "the"
                | "a"
                | "an"
                | "id"
                | "ref"
        ) {
            saw_label = true;
            continue;
        }
        // Any other token (date, unit, duration, currency, policy word, decimal, etc.)
        // prevents wrapper classification so real parent clauses stay intact.
        return false;
    }
    saw_opaque_id && saw_label
}

fn extract_uncovered_exception_clauses(parent_text: &str, child_texts: &[String]) -> Option<String> {
    let child_union = child_texts.join(" ").to_ascii_lowercase();
    let child_tokens: HashSet<String> = child_union
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty() && (t.len() >= 2 || t.chars().any(|c| c.is_ascii_digit())) && !is_heuristic_stopword(t))
        .map(str::to_string)
        .collect();
    let mut kept_clauses: Vec<String> = Vec::new();
    let first_line_hdr = if parent_text.contains('\n') {
        let fl = parent_text.lines().next().unwrap_or("").trim();
        let lower = fl.to_ascii_lowercase();
        if !fl.is_empty()
            && fl.len() <= 120
            && ((fl.starts_with('[') && fl.ends_with(']'))
                || fl.starts_with('#')
                || lower.starts_with("session ")
                || lower.starts_with("date:")
                || lower.starts_with("note "))
        {
            Some(fl)
        } else {
            None
        }
    } else {
        None
    };
    for raw_clause in parent_text.lines() {
        if let Some(hdr) = first_line_hdr
            && raw_clause.trim() == hdr
        {
            continue;
        }
        let clause = raw_clause.trim();
        if clause.is_empty() {
            continue;
        }
        let is_exc = clause_has_exception_cue(clause);
        let is_hdr_or_num =
            !is_opaque_id_wrapper_clause(clause) && clause_has_header_or_digit_cue(clause);
        if !is_exc && !is_hdr_or_num {
            continue;
        }
        let clause_lc = clause.to_ascii_lowercase();
        if child_union.contains(&clause_lc) {
            continue;
        }
        let clause_tokens: Vec<String> = clause_lc
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty() && (t.len() >= 2 || t.chars().any(|c| c.is_ascii_digit())) && !is_heuristic_stopword(t))
            .map(str::to_string)
            .collect();
        let has_uncovered_token = clause_tokens
            .iter()
            .any(|t| !child_tokens.contains(t));
        if has_uncovered_token {
            kept_clauses.push(clause.to_owned());
        }
    }
    if kept_clauses.is_empty() {
        None
    } else {
        Some(kept_clauses.join(" "))
    }
}

pub fn prune_episode_stubs_with_facts(mem_hits: &mut Vec<Value>, as_of: Option<&str>) {
    let blocked = mem_hits.iter().filter(|h| as_of.is_none()
        && h["record_type"]=="fact" && h["status"]=="superseded")
        .filter_map(|h| h["episode_id"].as_i64()).collect();
    prune_episode_stubs_with_facts_and_exceptions(mem_hits, as_of, &blocked);
}

pub fn prune_episode_stubs_with_facts_and_exceptions(
    mem_hits: &mut Vec<Value>,
    as_of: Option<&str>,
    blocked_episodes: &HashSet<i64>,
) {
    let mut episode_facts: std::collections::HashMap<i64, Vec<String>> =
        std::collections::HashMap::new();
    let mut max_child_score_by_ep: std::collections::HashMap<i64, f64> =
        std::collections::HashMap::new();
    for h in mem_hits.iter() {
        let is_fact = h.get("record_type").and_then(Value::as_str) == Some("fact");
        let superseded = h.get("status").and_then(Value::as_str) == Some("superseded")
            && as_of.is_none();
        if is_fact
            && !superseded
            && let Some(eid) = h.get("episode_id").and_then(Value::as_i64)
            && let Some(excerpt) = h.get("excerpt").and_then(Value::as_str)
            && !excerpt.trim().is_empty()
        {
            episode_facts
                .entry(eid)
                .or_default()
                .push(excerpt.to_string());
            if let Some(sc) = h.get("score").and_then(Value::as_f64) {
                let entry = max_child_score_by_ep.entry(eid).or_insert(0.0);
                if sc > *entry {
                    *entry = sc;
                }
            }
        }
    }
    if !episode_facts.is_empty() || !blocked_episodes.is_empty() {
        let mut kept: Vec<Value> = Vec::with_capacity(mem_hits.len());
        for mut h in mem_hits.drain(..) {
            if h.get("record_type").and_then(Value::as_str) == Some("episode")
                && let Some(eid) = h.get("id").and_then(Value::as_i64)
            {
                // Never revive a superseded/retired/retracted child via its raw parent.
                if blocked_episodes.contains(&eid) {
                    continue;
                }
                if let Some(children) = episode_facts.get(&eid) {
                    let parent_text = h
                        .get("excerpt")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if children.len()==1 && let Some(rest) = parent_text.strip_prefix(&children[0])
                        && rest.starts_with(char::is_whitespace) && !rest.trim().is_empty() {
                        h["excerpt"]=json!(rest.trim());
                        h["partial_parent_preserved"]=json!(true);
                        kept.push(h);
                    } else if let Some(exc_span) = extract_uncovered_exception_clauses(parent_text, children) {
                        if let Some(obj) = h.as_object_mut() {
                            obj.insert("excerpt".into(), Value::String(exc_span));
                            obj.insert("exception_preserved".into(), Value::Bool(true));
                            if let Some(&csc) = max_child_score_by_ep.get(&eid) {
                                let cur = obj.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                                if cur < csc * 0.95 {
                                    obj.insert("score".into(), serde_json::json!(csc * 0.95));
                                }
                            }
                        }
                        kept.push(h);
                    }
                    continue;
                }
            }
            kept.push(h);
        }
        *mem_hits = kept;
    }
}

fn is_heuristic_stopword(tok: &str) -> bool {
    matches!(
        tok,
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

fn is_month_token(tok: &str) -> bool {
    matches!(
        tok,
        "january" | "jan"
            | "february" | "feb"
            | "march" | "mar"
            | "april" | "apr"
            | "may"
            | "june" | "jun"
            | "july" | "jul"
            | "august" | "aug"
            | "september" | "sep" | "sept"
            | "october" | "oct"
            | "november" | "nov"
            | "december" | "dec"
    )
}

fn is_year_token(tok: &str) -> bool {
    tok.len() == 4
        && tok.bytes().all(|b| b.is_ascii_digit())
        && (tok.starts_with("19") || tok.starts_with("20"))
}

fn is_iso_date_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() >= 10
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
}

fn is_temporal_intent_token(tok: &str) -> bool {
    matches!(
        tok,
        "when" | "before" | "after" | "since" | "during" | "until" | "yesterday" | "today"
            | "tomorrow" | "recent" | "recently" | "latest" | "first" | "last" | "date"
            | "year" | "month" | "week" | "ago" | "earlier" | "later"
    )
}

fn normalize_ws_lower(text: &str) -> String {
    text.split_whitespace()
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

fn tokenize_with_identifiers(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '/'))) {
        let trimmed = raw.trim_matches(|c: char| matches!(c, '_' | '-' | '.' | '/'));
        if trimmed.is_empty() || !trimmed.chars().any(char::is_alphanumeric) {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        out.push(lower.clone());
        // Also emit sub-parts for compound identifiers and slash-delimited categories.
        if lower.contains(['_', '-', '.', '/']) {
            for part in lower.split(['_', '-', '.', '/']) {
                if part.len() >= 2 && part.chars().any(char::is_alphanumeric) {
                    out.push(part.to_owned());
                }
            }
        }
    }
    out
}

fn extract_quoted_phrases(query: &str) -> Vec<String> {
    let mut phrases = Vec::new();
    let mut in_quote = false;
    let mut current = String::new();
    for ch in query.chars() {
        if ch == '"' {
            if in_quote {
                let norm = normalize_ws_lower(&current);
                if norm.len() >= 2 {
                    phrases.push(norm);
                }
                current.clear();
                in_quote = false;
            } else {
                in_quote = true;
            }
        } else if in_quote {
            current.push(ch);
        }
    }
    phrases
}

fn extract_anchors(query: &str) -> Vec<String> {
    let mut anchors = Vec::new();
    let mut seen = HashSet::new();
    for (idx, raw) in query
        .split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ':')))
        .enumerate()
    {
        let trimmed = raw.trim_matches(|c: char| matches!(c, '_' | '-' | '.' | ':'));
        if trimmed.len() < 2 || !trimmed.chars().any(char::is_alphanumeric) {
            continue;
        }
        let upper_count = trimmed.chars().filter(|c| c.is_uppercase()).count();
        let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
        let is_compound = trimmed.contains(['_', '-', '.']) || trimmed.contains("::");
        let is_proper_noun =
            idx > 0 && trimmed.chars().next().is_some_and(char::is_uppercase) && trimmed.len() >= 2;
        let is_acronym_or_camel = upper_count >= 2;
        if is_proper_noun || is_acronym_or_camel || is_compound || has_digit {
            let norm = trimmed.to_ascii_lowercase();
            if !is_heuristic_stopword(&norm) && seen.insert(norm.clone()) {
                anchors.push(norm);
            }
        }
    }
    anchors
}

/// Linear-time position-indexed DP for longest contiguous token match between `q_terms` and `doc_terms`.
pub fn longest_contiguous_span(q_terms: &[String], doc_terms: &[String]) -> usize {
    if q_terms.is_empty() || doc_terms.is_empty() {
        return 0;
    }
    let mut q_positions: HashMap<&str, Vec<usize>> = HashMap::with_capacity(q_terms.len());
    for (qi, term) in q_terms.iter().enumerate() {
        q_positions.entry(term.as_str()).or_default().push(qi);
    }
    let mut prev: Vec<(usize, usize)> = Vec::new();
    let mut curr: Vec<(usize, usize)> = Vec::new();
    let mut best = 0usize;
    for dterm in doc_terms {
        curr.clear();
        if let Some(positions) = q_positions.get(dterm.as_str()) {
            let mut pi = 0usize;
            for &qi in positions {
                let mut len = 1usize;
                if qi > 0 {
                    while pi < prev.len() && prev[pi].0 < qi - 1 {
                        pi += 1;
                    }
                    if pi < prev.len() && prev[pi].0 == qi - 1 {
                        len = prev[pi].1 + 1;
                    }
                }
                if len > best {
                    best = len;
                }
                curr.push((qi, len));
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    best
}

/// Pure-Rust deterministic Stage-2 lexical/structural reranker (`< 2 ms` CPU, `0 B` VRAM).
///
/// Combines four complementary signals across the Stage-1 candidate pool:
/// 1. Rare-term BM25+ IDF and query coverage density across the candidate pool.
/// 2. Exact quoted phrase and contiguous multi-token span matching.
/// 3. Entity, code-identifier, uppercase/acronym, and numeric anchor overlap.
/// 4. Temporal/date anchor alignment when the query contains dates or temporal cues.
///
/// Scores lie in `[0.0, 1.0]` and sort deterministically with index tie-breaking.
pub fn rust_heuristic_rerank(
    query: &str,
    documents: &[String],
    top_n: usize,
) -> Vec<RerankCandidate> {
    if query.trim().is_empty() || documents.is_empty() || top_n == 0 {
        return Vec::new();
    }

    let q_all = tokenize_with_identifiers(query);
    if q_all.is_empty() {
        return Vec::new();
    }
    let q_content: Vec<String> = {
        let filtered: Vec<String> = q_all
            .iter()
            .filter(|t| !is_heuristic_stopword(t))
            .cloned()
            .collect();
        if filtered.is_empty() {
            q_all.clone()
        } else {
            filtered
        }
    };
    let mut q_unique: Vec<String> = Vec::new();
    let mut q_seen = HashSet::new();
    for t in &q_content {
        if q_seen.insert(t.clone()) {
            q_unique.push(t.clone());
        }
    }

    let quoted_phrases = extract_quoted_phrases(query);
    let anchors = extract_anchors(query);

    let q_temporal_anchors: Vec<String> = q_all
        .iter()
        .filter(|t| is_year_token(t) || is_month_token(t) || is_iso_date_token(t))
        .cloned()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    let q_has_temporal_intent = q_all.iter().any(|t| is_temporal_intent_token(t));
    let elig_spec = crate::eligibility::QueryEligibilitySpec::from_query(query, false);

    // Pre-tokenize documents once.
    let n_docs = documents.len();
    let mut doc_tokens: Vec<Vec<String>> = Vec::with_capacity(n_docs);
    let mut doc_norm_texts: Vec<String> = Vec::with_capacity(n_docs);
    let mut doc_tf: Vec<HashMap<String, usize>> = Vec::with_capacity(n_docs);
    let mut total_dl = 0usize;

    for doc in documents {
        let toks = tokenize_with_identifiers(doc);
        total_dl += toks.len();
        let mut tf: HashMap<String, usize> = HashMap::with_capacity(toks.len().min(64));
        for t in &toks {
            *tf.entry(t.clone()).or_insert(0) += 1;
        }
        doc_tokens.push(toks);
        doc_tf.push(tf);
        doc_norm_texts.push(normalize_ws_lower(doc));
    }
    let avgdl = (total_dl as f64 / n_docs as f64).max(1.0);

    // Pool-level BM25+ IDF over unique query content terms.
    let mut idf_map: HashMap<&str, f64> = HashMap::with_capacity(q_unique.len());
    let mut total_idf = 0.0_f64;
    for term in &q_unique {
        let df = doc_tf
            .iter()
            .filter(|tf| tf.contains_key(term.as_str()))
            .count() as f64;
        let idf = (((n_docs as f64 - df + 0.5) / (df + 0.5)) + 1.0)
            .ln()
            .max(0.1);
        idf_map.insert(term.as_str(), idf);
        total_idf += idf;
    }

    let q_bigrams: Vec<(&str, &str)> = q_content
        .windows(2)
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();
    let has_phrase_signal = !quoted_phrases.is_empty() || !q_bigrams.is_empty();
    let has_anchor_signal = !anchors.is_empty();
    let has_temporal_signal = !q_temporal_anchors.is_empty() || q_has_temporal_intent;

    const K1: f64 = 1.2;
    const B: f64 = 0.35;
    let max_bm25_per_term = K1 + 1.0;

    let mut scored: Vec<RerankCandidate> = Vec::with_capacity(n_docs);
    for idx in 0..n_docs {
        let tf = &doc_tf[idx];
        let toks = &doc_tokens[idx];
        let norm_text = &doc_norm_texts[idx];
        let dl = toks.len() as f64;

        // (b) Rare-term IDF / BM25+ + coverage density
        let mut bm25_sum = 0.0_f64;
        let mut matched_idf = 0.0_f64;
        for term in &q_unique {
            if let Some(&freq) = tf.get(term.as_str()) {
                let idf = idf_map[term.as_str()];
                matched_idf += idf;
                let f = freq as f64;
                let denom = f + K1 * (1.0 - B + B * (dl / avgdl));
                bm25_sum += idf * ((f * (K1 + 1.0)) / denom);
            }
        }
        let idf_bm25_score = if total_idf > 0.0 {
            let bm25_norm = (bm25_sum / (total_idf * max_bm25_per_term)).clamp(0.0, 1.0);
            let cov_norm = (matched_idf / total_idf).clamp(0.0, 1.0);
            0.55 * cov_norm + 0.45 * bm25_norm
        } else {
            0.0
        };

        // (a) Exact quoted phrases & contiguous multi-token span match
        let phrase_score = if has_phrase_signal {
            let mut quote_score = 0.0_f64;
            if !quoted_phrases.is_empty() {
                let hits = quoted_phrases
                    .iter()
                    .filter(|p| norm_text.contains(p.as_str()))
                    .count();
                quote_score = hits as f64 / quoted_phrases.len() as f64;
            }
            let span_score = if !q_bigrams.is_empty() {
                let doc_content: Vec<String> = toks
                    .iter()
                    .filter(|t| !is_heuristic_stopword(t))
                    .cloned()
                    .collect();
                let span = longest_contiguous_span(&q_content, &doc_content);
                let span_norm = if span >= 2 {
                    (span as f64 / q_content.len().clamp(2, 4) as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let bigram_hits = q_bigrams
                    .iter()
                    .filter(|(a, b)| {
                        doc_content
                            .windows(2)
                            .any(|w| w[0] == *a && w[1] == *b)
                    })
                    .count();
                let bigram_norm = bigram_hits as f64 / q_bigrams.len() as f64;
                0.6 * span_norm + 0.4 * bigram_norm
            } else {
                0.0
            };
            if !quoted_phrases.is_empty() && !q_bigrams.is_empty() {
                0.6 * quote_score + 0.4 * span_score
            } else if !quoted_phrases.is_empty() {
                quote_score
            } else {
                span_score
            }
        } else {
            0.0
        };

        // (c) Entity / code-identifier / uppercase / numeric anchor overlap
        let anchor_score = if has_anchor_signal {
            let hits = anchors
                .iter()
                .filter(|a| tf.contains_key(a.as_str()) || norm_text.contains(a.as_str()))
                .count();
            hits as f64 / anchors.len() as f64
        } else {
            0.0
        };

        // (d) Temporal / date anchor alignment
        let temporal_score = if !q_temporal_anchors.is_empty() {
            let hits = q_temporal_anchors
                .iter()
                .filter(|ta| tf.contains_key(ta.as_str()) || norm_text.contains(ta.as_str()))
                .count();
            hits as f64 / q_temporal_anchors.len() as f64
        } else if q_has_temporal_intent {
            let doc_has_date = toks
                .iter()
                .any(|t| is_year_token(t) || is_month_token(t) || is_iso_date_token(t))
                || norm_text.contains("[date:");
            if doc_has_date { 1.0 } else { 0.0 }
        } else {
            0.0
        };

        // Dynamic weight normalization across signals active for this query.
        let mut w_sum = 0.45_f64;
        let mut total = 0.45 * idf_bm25_score;
        if has_phrase_signal {
            w_sum += 0.25;
            total += 0.25 * phrase_score;
        }
        if has_anchor_signal {
            w_sum += 0.20;
            total += 0.20 * anchor_score;
        }
        if has_temporal_signal {
            w_sum += 0.10;
            total += 0.10 * temporal_score;
        }
        let mut final_score = (total / w_sum).clamp(0.0, 1.0);
        if !elig_spec.is_empty() {
            match crate::eligibility::evaluate_candidate_eligibility(
                &elig_spec,
                &documents[idx],
                None,
            ) {
                crate::eligibility::EligibilityVerdict::Verified => {
                    final_score = (final_score * 1.12 + 0.04).clamp(0.0, 1.0);
                }
                crate::eligibility::EligibilityVerdict::Disqualified(_) => {
                    final_score = (final_score * 0.25).clamp(0.0, 1.0);
                }
                crate::eligibility::EligibilityVerdict::Neutral => {}
            }
        }
        scored.push(RerankCandidate {
            index: idx,
            score: final_score,
        });
    }

    scored.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.index.cmp(&b.index)));
    scored.truncate(top_n.min(n_docs));
    scored
}

/// Fuse `RustHeuristic` and external neural rerank candidates using independent
/// min-max normalization (`0.65 * ext_norm + 0.35 * rust_norm`), damping external
/// leverage when raw external spread is below `0.05` so tie-line noise cannot dominate.
pub(crate) fn fuse_rust_and_external(
    doc_count: usize,
    rust_ranked: &[RerankCandidate],
    ext_ranked: &[RerankCandidate],
    top_n: usize,
) -> Vec<RerankCandidate> {
    let mut rust_raw = vec![f64::NAN; doc_count];
    for c in rust_ranked {
        if c.index < doc_count && c.score.is_finite() {
            rust_raw[c.index] = c.score;
        }
    }
    let rust_norm = crate::memory::min_max_normalize(&rust_raw);

    let mut ext_raw: Vec<Option<f64>> = vec![None; doc_count];
    for c in ext_ranked {
        if c.index < doc_count && c.score.is_finite() && ext_raw[c.index].is_none() {
            ext_raw[c.index] = Some(c.score);
        }
    }
    let ext_scored: Vec<f64> = ext_raw.iter().filter_map(|s| *s).collect();
    let ext_spread = if ext_scored.is_empty() {
        0.0
    } else {
        let lo = ext_scored.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = ext_scored.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        hi - lo
    };
    const MIN_EXT_SPREAD_FOR_FULL_LEVERAGE: f64 = 0.05;
    let ext_damp = if ext_spread < MIN_EXT_SPREAD_FOR_FULL_LEVERAGE {
        (ext_spread / MIN_EXT_SPREAD_FOR_FULL_LEVERAGE).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let w_ext = 0.65 * ext_damp;
    let w_rust = 0.35 + 0.65 * (1.0 - ext_damp);

    let ext_scored_norm = crate::memory::min_max_normalize(&ext_scored);
    let mut ext_norm = vec![0.0_f64; doc_count];
    let mut it = ext_scored_norm.into_iter();
    for (i, raw) in ext_raw.iter().enumerate() {
        if raw.is_some() {
            ext_norm[i] = it.next().unwrap_or(0.0);
        }
    }

    let mut out: Vec<RerankCandidate> = (0..doc_count)
        .map(|i| RerankCandidate {
            index: i,
            score: w_ext * ext_norm[i] + w_rust * rust_norm[i],
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.index.cmp(&b.index)));
    out.truncate(top_n.min(doc_count));
    out
}

/// Unified 4-arm Stage-2 reranker dispatch (`Off`, `RustHeuristic`, `External`, `Combined`).
///
/// Short-circuits with zero HTTP calls when `mode == Off` or `rerank_blend_weight == 0.0`.
/// In `Combined` mode, skips external HTTP when `rerank_conditional_margin` is configured
/// and `rust_heuristic` top-1 minus top-2 raw score meets the margin, and fails open to
/// `rust_heuristic` if the external endpoint is unavailable.
pub fn rerank_documents_with_mode(
    config: &Config,
    query: &str,
    documents: &[String],
    top_n: usize,
    mode_override: Option<RerankMode>,
) -> Option<Vec<RerankCandidate>> {
    dispatch_traced(config,query,documents,top_n,mode_override,&mut "not_requested")
}

fn dispatch_traced(config:&Config,query:&str,documents:&[String],top_n:usize,
    mode_override:Option<RerankMode>, external:&mut &'static str) -> Option<Vec<RerankCandidate>> {
    if query.trim().is_empty() || documents.is_empty() || top_n == 0 {
        return None;
    }
    let mode = config.effective_rerank_mode(mode_override);
    if mode == RerankMode::Off || config.rerank_blend_weight() <= 0.0 {
        return None;
    }
    let model = config
        .rerank_model
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("bge-reranker");

    match mode {
        RerankMode::Off => None,
        RerankMode::RustHeuristic => {
            let ranked = rust_heuristic_rerank(query, documents, top_n);
            (!ranked.is_empty()).then_some(ranked)
        }
        RerankMode::External => {
            *external="attempted";
            rerank_documents(
            config,
            config.rerank_endpoint.as_deref(),
            model,
            query,
            documents,
            top_n,
        )},
        RerankMode::Combined => {
            *external="attempted";
            let mut rust_ranked = rust_heuristic_rerank(query, documents, documents.len());
            if rust_ranked.is_empty() {
                return rerank_documents(
                    config,
                    config.rerank_endpoint.as_deref(),
                    model,
                    query,
                    documents,
                    top_n,
                );
            }
            if let Some(margin) = config.effective_rerank_conditional_margin()
                && rust_ranked.len() >= 2
            {
                let observed = rust_ranked[0].score - rust_ranked[1].score;
                if observed >= margin {
                    *external="skipped_margin";
                    RERANK_CONDITIONAL_SKIPPED.fetch_add(1, Ordering::Relaxed);
                    crate::log::info(
                        "rerank",
                        format_args!(
                            "conditional_margin action=skipped margin={observed:.4} threshold={margin:.4} docs={}",
                            documents.len()
                        ),
                    );
                    rust_ranked.truncate(top_n.min(documents.len()));
                    return Some(rust_ranked);
                }
                RERANK_CONDITIONAL_INVOKED.fetch_add(1, Ordering::Relaxed);
                crate::log::info(
                    "rerank",
                    format_args!(
                        "conditional_margin action=invoked margin={observed:.4} threshold={margin:.4} docs={}",
                        documents.len()
                    ),
                );
            }
            if let Some(ext_ranked) = rerank_documents(
                config,
                config.rerank_endpoint.as_deref(),
                model,
                query,
                documents,
                documents.len(),
            ) {
                let fused = fuse_rust_and_external(documents.len(), &rust_ranked, &ext_ranked, top_n);
                (!fused.is_empty()).then_some(fused)
            } else {
                *external="fallback";
                // Fail open to RustHeuristic when external reranker is unconfigured or offline.
                rust_ranked.truncate(top_n.min(documents.len()));
                Some(rust_ranked)
            }
        }
    }
}

/// Shared Stage-2 memory rerank and RRF score-blending pipeline used by both
/// `compiler::compile_context_with_build` and `mcp::attach_memory_search`.
/// Always fails open, returning `(original_hits, false)` on skip or error.
pub fn rerank_and_blend_memory_hits(
    config: &Config,
    query: &str,
    mem_hits: Vec<Value>,
) -> (Vec<Value>, bool) {
    rerank_and_blend_memory_hits_with_mode(config, query, mem_hits, None)
}

/// [`rerank_and_blend_memory_hits`] with an explicit optional per-request [`RerankMode`] override.
pub fn rerank_and_blend_memory_hits_with_mode(
    config: &Config,
    query: &str,
    mem_hits: Vec<Value>,
    mode_override: Option<RerankMode>,
) -> (Vec<Value>, bool) {
    blend_traced(config,query,mem_hits,mode_override,&mut "not_requested")
}

pub(crate) fn blend_traced(config:&Config,query:&str,mem_hits:Vec<Value>,
    mode_override:Option<RerankMode>,external:&mut &'static str) -> (Vec<Value>,bool) {
    let mode = config.effective_rerank_mode(mode_override);
    if mode == RerankMode::Off || config.rerank_blend_weight() <= 0.0 || mem_hits.len() <= 1 {
        return (mem_hits, false);
    }
    let rerank_limit = effective_rerank_limit(config, mem_hits.len(), MAX_RERANK_CANDIDATES);
    if rerank_limit == 0 {
        return (mem_hits, false);
    }
    let docs: Vec<String> = mem_hits
        .iter()
        .take(rerank_limit)
        .map(|h| {
            let excerpt = h.get("excerpt").and_then(Value::as_str).unwrap_or("");
            if let Some(title) = h
                .get("title")
                .and_then(Value::as_str)
                .filter(|t| !t.trim().is_empty())
            {
                format!("{title}: {excerpt}")
            } else {
                excerpt.to_string()
            }
        })
        .collect();
    let doc_count = docs.len();
    if let Some(ranked) =
        dispatch_traced(config, query, &docs, doc_count, mode_override, external)
    {
        if *external=="attempted" { *external="scored"; }
        let blended = crate::memory::blend_rerank_scores(
            mem_hits,
            &ranked,
            config.rerank_blend_weight(),
            rerank_limit,
        );
        (blended, true)
    } else {
        if *external=="attempted" { *external="fallback"; }
        (mem_hits, false)
    }
}
use std::io::Read;
use std::sync::OnceLock;

static RERANK_CLIENT: OnceLock<Option<reqwest::blocking::Client>> = OnceLock::new();

fn shared_client() -> Option<&'static reqwest::blocking::Client> {
    RERANK_CLIENT
        .get_or_init(|| {
            reqwest::blocking::Client::builder()
                .no_proxy()
                .tcp_nodelay(true)
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .ok()
        })
        .as_ref()
}

#[derive(Debug, Clone, Deserialize)]
struct RerankItem {
    index: usize,
    relevance_score: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RerankResponse {
    results: Vec<RerankItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankCandidate {
    pub index: usize,
    pub score: f64,
}

/// Optional Stage-2 Cross-Encoder reranker calling a Diffuser/OpenAI-style
/// POST /v1/rerank endpoint. Always fails open (returns None) if unconfigured,
/// blocked by host allowlist, busy, offline, non-2xx, or malformed, preserving
/// Stage-1 RRF order.
pub fn rerank_documents(
    config: &Config,
    endpoint: Option<&str>,
    model: &str,
    query: &str,
    documents: &[String],
    top_n: usize,
) -> Option<Vec<RerankCandidate>> {
    let ep = endpoint.filter(|s| !s.trim().is_empty())?;
    if query.trim().is_empty() || documents.is_empty() || top_n == 0 || config.validate_rerank_endpoint(ep).is_err() {
        return None;
    }
    let result = rerank_documents_inner(config, ep, model, query, documents, top_n);
    crate::embedding::record_sidecar_health(
        &config.state_root,
        crate::embedding::SidecarKind::Rerank,
        result.is_some(),
    );
    result
}

fn rerank_documents_inner(
    config: &Config,
    ep: &str,
    model: &str,
    query: &str,
    documents: &[String],
    top_n: usize,
) -> Option<Vec<RerankCandidate>> {
    let _permit = crate::embedding::try_query_permit(&config.state_root).ok()?;
    let client = shared_client()?;

    let mut req = client
        .post(ep)
        .timeout(std::time::Duration::from_millis(config.timeout_ms))
        .json(&json!({
            "model": model,
            "query": query,
            "documents": documents,
            "top_n": top_n.min(documents.len())
        }));
    if let Some(key) = config
        .api_key_env
        .as_ref()
        .and_then(|k| std::env::var(k).ok())
    {
        req = req.bearer_auth(key);
    }

    let resp = req.send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let mut bytes = Vec::new();
    if resp.take(4_000_001).read_to_end(&mut bytes).is_err() || bytes.len() > 4_000_000 {
        return None;
    }
    let parsed: RerankResponse = serde_json::from_slice(&bytes).ok()?;
    let mut out: Vec<RerankCandidate> = parsed
        .results
        .into_iter()
        .filter(|item| item.index < documents.len() && item.relevance_score.is_finite())
        .map(|item| RerankCandidate {
            index: item.index,
            score: item.relevance_score,
        })
        .collect();
    if out.is_empty() {
        return None;
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.index.cmp(&b.index)));
    let mut seen = HashSet::with_capacity(out.len());
    out.retain(|cand| seen.insert(cand.index));
    out.truncate(top_n.min(documents.len()));
    if out.is_empty() {
        return None;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    #[test]
    fn reranker_fails_open_when_unconfigured_or_untrusted() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config {
            state_root: dir.path().to_path_buf(),
            ..Config::default()
        };
        let docs = vec!["doc a".to_string(), "doc b".to_string()];
        assert!(rerank_documents(&cfg, None, "bge-reranker", "q", &docs, 2).is_none());
        assert!(
            rerank_documents(
                &cfg,
                Some("https://untrusted.example/v1/rerank"),
                "bge-reranker",
                "q",
                &docs,
                2
            )
            .is_none()
        );
        assert!(
            rerank_documents(
                &cfg,
                Some("http://127.0.0.1:1/v1/rerank"),
                "bge-reranker",
                "q",
                &docs,
                0
            )
            .is_none()
        );
    }

    #[test]
    fn reranker_deduplicates_sorts_and_truncates_from_loopback_server() {
        let dir = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut content_len = 0usize;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_len = rest.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0u8; content_len];
            reader.read_exact(&mut body).unwrap();
            let payload = json!({
                "results": [
                    {"index": 2, "relevance_score": 0.95},
                    {"index": 2, "relevance_score": 0.40},
                    {"index": 0, "relevance_score": 0.80},
                    {"index": 1, "relevance_score": 0.10},
                    {"index": 99, "relevance_score": 1.0}
                ]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let cfg = Config {
            state_root: dir.path().to_path_buf(),
            ..Config::default()
        };
        let docs = vec!["first".into(), "second".into(), "third".into()];
        let ep = format!("http://{addr}/v1/rerank");
        let ranked = rerank_documents(&cfg, Some(&ep), "bge-reranker", "query", &docs, 2)
            .expect("loopback reranker should succeed");
        handle.join().unwrap();
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].index, 2);
        assert_eq!(ranked[0].score, 0.95);
        assert_eq!(ranked[1].index, 0);
        assert_eq!(ranked[1].score, 0.80);
    }

    #[test]
    fn reranker_rejects_3xx_redirect_responses() {
        let dir = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut content_len = 0usize;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_len = rest.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0u8; content_len];
            let _ = reader.read_exact(&mut body);
            let payload = json!({"results": [{"index": 0, "relevance_score": 0.99}]}).to_string();
            let resp = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let cfg = Config {
            state_root: dir.path().to_path_buf(),
            ..Config::default()
        };
        let docs = vec!["doc a".into(), "doc b".into()];
        let ep = format!("http://{addr}/v1/rerank");
        assert!(rerank_documents(&cfg, Some(&ep), "bge-reranker", "query", &docs, 2).is_none());
        handle.join().unwrap();
    }

    #[test]
    fn fuse_damps_flat_external_scores_so_rust_order_persists() {
        let rust = vec![
            RerankCandidate { index: 0, score: 0.20 },
            RerankCandidate { index: 1, score: 0.90 },
        ];
        let ext = vec![
            RerankCandidate { index: 0, score: 0.5001 },
            RerankCandidate { index: 1, score: 0.5000 },
        ];
        let fused = fuse_rust_and_external(2, &rust, &ext, 2);
        assert_eq!(fused[0].index, 1, "rust winner must lead when external is flat");
        assert!(fused[0].score > fused[1].score);
    }

    #[test]
    fn rust_heuristic_applies_eligibility_prioritization() {
        let docs = [
            "The user purchased the Atlantis GPU in May 2025.".to_string(),
            "The assistant suggested considering the Atlantis GPU.".to_string(),
        ];
        let query = "Which products did the user actually purchase and own?";
        let ranked = rust_heuristic_rerank(query, &docs, 2);
        assert_eq!(ranked.len(), 2);
        let purchased_idx = docs
            .iter()
            .position(|d| d.contains("user purchased"))
            .unwrap();
        assert_eq!(ranked[0].index, purchased_idx);
        assert!(
            ranked[0].score > ranked[1].score * 2.0,
            "verified purchase should decisively outrank disqualified suggestion: {:?}",
            ranked
        );
    }

    #[test]
    fn stage1_pool_oversampling_only_for_combined_and_external() {
        let mut cfg = Config::default();
        assert_eq!(effective_stage1_pool_limit(&cfg, 24, RerankMode::Combined), 60);
        assert_eq!(effective_stage1_pool_limit(&cfg, 24, RerankMode::External), 60);
        assert_eq!(effective_stage1_pool_limit(&cfg, 24, RerankMode::RustHeuristic), 24);
        assert_eq!(effective_stage1_pool_limit(&cfg, 24, RerankMode::Off), 24);
        assert_eq!(effective_stage1_pool_limit(&cfg, 60, RerankMode::Combined), 60);
        assert_eq!(effective_stage1_pool_limit(&cfg, 72, RerankMode::Combined), 72);
        cfg.rerank_candidates = Some(32);
        assert_eq!(effective_stage1_pool_limit(&cfg, 24, RerankMode::Combined), 32);
        assert_eq!(effective_stage1_pool_limit(&cfg, 24, RerankMode::External), 32);
        assert_eq!(effective_stage1_pool_limit(&cfg, 24, RerankMode::RustHeuristic), 24);
        assert_eq!(effective_stage1_pool_limit(&cfg, 40, RerankMode::Combined), 40);
    }
}
