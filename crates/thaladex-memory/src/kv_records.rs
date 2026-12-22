//! General, schema-free repeating `[Key "Value"]` structured-record projector.
//!
//! When top authorized retrieval hits contain repeating bracketed key-value
//! lines (`[Key "Value"]`) rather than a delimited table, this module stitches
//! overlapping `[Chunk k/N]` segments under one read snapshot, filters excluded
//! records, computes exact group/outcome tallies when relevant, and emits a
//! compact complete record projection strictly within 35% of effective budget.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::compiler::estimate_tokens;
use crate::memory::Fact;
use crate::structured_agg::{
    self, AggregateInput, MAX_AGG_BUDGET_PCT, StructuredAggregate,
};

const TOP_HITS_KV_PROBE: usize = 12;
const MIN_KV_PROBE_LINES: usize = 1;
const MIN_KV_PROBE_KEYS: usize = 1;
const MIN_KV_RECORDS: usize = 3;
const MIN_KV_KEYS: usize = 3;
const MAX_AVG_VAL_LEN: usize = 64;

#[derive(Debug, Clone)]
struct KvRecord {
    fields: BTreeMap<String, String>,
}

#[derive(Debug)]
struct KvEpisode {
    episode_id: i64,
    records: Vec<KvRecord>,
    keys_order: Vec<String>,
    contributing_facts: Vec<(i64, i64)>,
    warnings: Vec<String>,
    chunks_seen: usize,
    chunks_expected: Option<usize>,
}

/// Strict parser for a single `[Key "Value"]` line.
fn parse_kv_line(line: &str) -> Option<(String, String)> {
    let t = line.trim();
    if !t.starts_with('[') || !t.ends_with(']') || t.len() < 6 {
        return None;
    }
    let inner = &t[1..t.len() - 1];
    let ws_pos = inner.find(|c: char| c.is_ascii_whitespace())?;
    let key = &inner[..ws_pos];
    if key.len() < 2 || key.len() > 32 {
        return None;
    }
    let mut kchars = key.chars();
    let first = kchars.next()?;
    if !first.is_ascii_alphabetic() {
        return None;
    }
    if !kchars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let rest = inner[ws_pos..].trim_start();
    if !rest.starts_with('"') || !rest.ends_with('"') || rest.len() < 2 {
        return None;
    }
    let val = &rest[1..rest.len() - 1];
    if val.contains('\n') || val.contains('\r') {
        return None;
    }
    Some((key.to_string(), val.to_string()))
}

/// Gate: top authorized retrieval hits must exhibit repeating `[Key "Value"]` lines.
pub(crate) fn has_kv_record_hits(mem_hits: &[Value]) -> bool {
    let mut lines = 0usize;
    let mut keys: HashSet<String> = HashSet::new();
    for hit in mem_hits.iter().take(TOP_HITS_KV_PROBE) {
        let rtype = hit.get("record_type").and_then(Value::as_str).unwrap_or("");
        if rtype != "fact" && rtype != "episode" {
            continue;
        }
        let Some(text) = hit.get("excerpt").and_then(Value::as_str) else {
            continue;
        };
        for ln in text.lines() {
            if let Some((k, _)) = parse_kv_line(ln) {
                lines += 1;
                keys.insert(k);
                if lines >= MIN_KV_PROBE_LINES && keys.len() >= MIN_KV_PROBE_KEYS {
                    return true;
                }
            }
        }
    }
    false
}

/// Main entry point for repeating `[Key "Value"]` record logs.
pub(crate) fn try_build_kv_record_aggregate(
    input: &AggregateInput<'_>,
) -> Option<StructuredAggregate> {
    if input.effective_budget < 80 {
        return None;
    }
    let agg_budget = input.effective_budget.saturating_mul(MAX_AGG_BUDGET_PCT) / 100;
    if agg_budget < 48 {
        return None;
    }
    if !has_kv_record_hits(input.mem_hits) {
        return None;
    }

    let (facts, fetch_truncated) = structured_agg::fetch_authorized_facts(input)?;
    if facts.is_empty() {
        return None;
    }
    let scanned_fact_count = facts.len();
    let filtered_facts: Vec<Fact> = facts
        .into_iter()
        .filter(|f| !input.exclusions.is_excluded(&f.statement))
        .collect();
    if filtered_facts.is_empty() {
        return None;
    }

    let mut episodes = assemble_kv_episodes(&filtered_facts);
    if episodes.is_empty() {
        return None;
    }
    let q_tokens = extract_query_content_tokens(input.query);
    if q_tokens.is_empty() {
        return None;
    }

    // Require query to connect to at least one key or distinct value.
    episodes.retain(|ep| query_connects_to_kv_episode(input.query, &q_tokens, ep));
    if episodes.is_empty() {
        return None;
    }

    let multi_ep_warning = episodes.len() > 1;
    episodes.sort_by(|a, b| {
        let sa = score_kv_episode(&q_tokens, a);
        let sb = score_kv_episode(&q_tokens, b);
        sb.cmp(&sa)
            .then_with(|| b.records.len().cmp(&a.records.len()))
            .then_with(|| b.episode_id.cmp(&a.episode_id))
    });
    let ep = episodes.into_iter().next()?;
    let total_records = ep.records.len();

    // Query-driven exclusions + narrow positive single-word scope filter.
    let mut raw_exclusions = structured_agg::extract_exclusion_terms(input.query);
    if raw_exclusions.is_empty() {
        let ql = input.query.to_ascii_lowercase();
        for trig in ["exclude any ", "excluding any ", "exclude ", "excluding "] {
            if let Some(pos) = ql.find(trig) {
                let tail = input.query[pos + trig.len()..].split(['.', ';', '?', '!', '\n']).next().unwrap_or("");
                for part in tail.split(" or ") {
                    let clean = part.trim().trim_matches(|c: char| !c.is_alphanumeric() && c != ' ' && c != '-' && c != '_');
                    if !clean.is_empty() {
                        raw_exclusions.push(clean.to_string());
                    }
                }
                break;
            }
        }
    }
    let mut excl_terms: Vec<String> = Vec::new();
    let mut seen_excl: HashSet<String> = HashSet::new();
    for t in raw_exclusions {
        let stripped = strip_generic_record_nouns(&t);
        let key = stripped.to_ascii_lowercase();
        if stripped.len() >= 3 && seen_excl.insert(key) {
            excl_terms.push(stripped);
        }
    }

    let mut active_indices: Vec<usize> = (0..total_records).collect();
    let mut excl_used: Vec<String> = Vec::new();
    let mut excl_removed = 0usize;
    if !excl_terms.is_empty() {
        let mut next: Vec<usize> = Vec::with_capacity(active_indices.len());
        let mut matched_terms: HashSet<String> = HashSet::new();
        for &ri in &active_indices {
            let rec = &ep.records[ri];
            let mut drop_it = false;
            for term in &excl_terms {
                if rec.fields.values().any(|v| value_matches_filter(v, term)) {
                    drop_it = true;
                    matched_terms.insert(term.clone());
                }
            }
            if drop_it {
                excl_removed += 1;
            } else {
                next.push(ri);
            }
        }
        if !next.is_empty() && excl_removed > 0 {
            for t in &excl_terms {
                if matched_terms.contains(t) {
                    excl_used.push(t.clone());
                }
            }
            active_indices = next;
        } else {
            excl_removed = 0;
        }
    }

    // Optional positive single-token scope filter ("only <word>" / "only for <word>").
    let scope_note = apply_positive_scope_filter(
        input.query,
        &ep,
        &mut active_indices,
        &excl_used,
    );
    if active_indices.is_empty() {
        return None;
    }

    // Build normalized column value stats for qualifying records.
    let col_info = analyze_columns(&ep, &active_indices, input.query, &q_tokens);
    let url_prefixes = detect_common_url_prefixes(&ep, &active_indices);

    // Core disclosure header (never dropped).
    let citation = structured_agg::build_citation(&ep.contributing_facts);
    let scope_desc = match input.corpus {
        Some(c) if !c.trim().is_empty() => {
            if let Some(exp) = ep.chunks_expected {
                format!("corpus={c}, ep:{}, {}/{exp} chunks", ep.episode_id, ep.chunks_seen)
            } else {
                format!("corpus={c}, ep:{}, {} facts", ep.episode_id, ep.chunks_seen)
            }
        }
        _ => {
            if let Some(exp) = ep.chunks_expected {
                format!("ep:{}, {}/{exp} chunks", ep.episode_id, ep.chunks_seen)
            } else {
                format!("ep:{}, {} facts", ep.episode_id, ep.chunks_seen)
            }
        }
    };

    let mut header_lines: Vec<String> = Vec::new();
    header_lines.push(format!(
        "Structured Records ({scope_desc}; records={total_records}, qualifying={}; {citation})",
        active_indices.len()
    ));
    if fetch_truncated {
        header_lines.push(format!(
            "WARNING: Partial series (resource cap reached after {scanned_fact_count} facts); records reflect scanned facts only."
        ));
    }
    if multi_ep_warning {
        header_lines.push(
            "Note: Multiple KV record episodes matched; displaying best-matching episode only."
                .to_string(),
        );
    }
    for w in &ep.warnings {
        header_lines.push(format!("WARNING: {w}"));
    }
    if let Some((k, w, m, before)) = &scope_note {
        header_lines.push(format!(
            "Scope filter: {k} contains \"{w}\" ({m}/{before} records)"
        ));
    }
    if excl_removed > 0 {
        let joined = excl_used
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(", ");
        header_lines.push(format!(
            "Excluded: {joined} ({excl_removed} removed -> {} qualifying)",
            active_indices.len()
        ));
    }

    // Build optional exact grouped tally lines (100% schema-free).
    let summary_lines = build_kv_summary_lines(&ep, &active_indices, &col_info, input.query, &q_tokens);

    // Build compact row table dropping lowest-priority unmentioned columns if needed
    // so qualifying records stay complete within agg_budget.
    let mut table_cols: Vec<String> = col_info
        .iter()
        .filter(|c| !c.is_constant && !c.is_duplicate && c.avg_len <= MAX_AVG_VAL_LEN)
        .map(|c| c.key.clone())
        .collect();
    if table_cols.is_empty() {
        table_cols = ep.keys_order.clone();
    }

    let mut chosen_lines: Option<Vec<String>> = None;
    let priority_order: Vec<String> = {
        let mut v: Vec<&ColMeta> = col_info
            .iter()
            .filter(|c| table_cols.iter().any(|k| k == &c.key))
            .collect();
        v.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.order.cmp(&b.order)));
        v.into_iter().map(|c| c.key.clone()).collect()
    };

    // Try progressively fewer columns (keeping at least 2 highest-priority keys)
    // with summary first, then without summary if rows fit only without it.
    let min_cols = 2.min(priority_order.len());
    for include_summary in [true, false] {
        let mut keep_n = priority_order.len();
        while keep_n >= min_cols {
            let keep_set: HashSet<&str> =
                priority_order[..keep_n].iter().map(String::as_str).collect();
            let ordered_cols: Vec<&str> = ep
                .keys_order
                .iter()
                .map(String::as_str)
                .filter(|k| keep_set.contains(k))
                .collect();
            let mut lines = header_lines.clone();
            if include_summary {
                lines.extend(summary_lines.iter().cloned());
            }
            lines.push(format!("Rows ({}):", active_indices.len()));
            lines.push(ordered_cols.join("|"));
            for &ri in &active_indices {
                let rec = &ep.records[ri];
                let row = ordered_cols
                    .iter()
                    .map(|k| {
                        let raw = rec.fields.get(*k).map(String::as_str).unwrap_or("");
                        compact_cell(raw, url_prefixes.get(*k).map(String::as_str))
                    })
                    .collect::<Vec<_>>()
                    .join("|");
                lines.push(row);
            }
            if estimate_tokens(&lines.join("\n")) <= agg_budget {
                chosen_lines = Some(lines);
                break;
            }
            if keep_n == min_cols {
                break;
            }
            keep_n -= 1;
        }
        if chosen_lines.is_some() {
            break;
        }
    }

    // Fallback: emit summary alone if row table still exceeds 35% cap.
    let final_lines = match chosen_lines {
        Some(lines) => lines,
        None => {
            if summary_lines.is_empty() {
                return None;
            }
            let mut lines = header_lines;
            lines.push("Note: compact row table omitted to fit 35% budget.".to_string());
            lines.extend(summary_lines);
            if estimate_tokens(&lines.join("\n")) > agg_budget {
                return None;
            }
            lines
        }
    };

    let text = final_lines.join("\n");
    let est = estimate_tokens(&text);
    if est > agg_budget {
        return None;
    }

    let mut hasher = Sha256::new();
    hasher.update(b"kv\0");
    hasher.update(input.query.as_bytes());
    hasher.update(b"\0");
    for (fid, _) in &ep.contributing_facts {
        hasher.update(fid.to_le_bytes());
    }
    hasher.update(b"\0");
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    let mut key_hash = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut key_hash, "{b:02x}");
    }

    let contributing_fact_ids = ep
        .contributing_facts
        .iter()
        .map(|(fid, _)| format!("fact:{fid}"))
        .collect();

    Some(StructuredAggregate {
        key_hash,
        citation,
        text,
        contributing_fact_ids,
        total_rows: total_records,
        scoped_rows: active_indices.len(),
        partial_series: fetch_truncated || !ep.warnings.is_empty(),
        estimated_tokens: est,
    })
}

fn assemble_kv_episodes(facts: &[Fact]) -> Vec<KvEpisode> {
    let mut by_ep: BTreeMap<i64, Vec<(Option<(usize, usize)>, i64, &str)>> = BTreeMap::new();
    for f in facts {
        let (marker, body) = structured_agg::strip_chunk_marker(&f.statement);
        by_ep
            .entry(f.episode_id)
            .or_default()
            .push((marker, f.id, body));
    }

    let mut out = Vec::new();
    for (ep_id, mut items) in by_ep {
        items.sort_by_key(|(m, fid, _)| (m.map(|(k, _)| k).unwrap_or(usize::MAX), *fid));

        // Stitch consecutive segments with overlap removal.
        let mut stitched = String::new();
        let mut seen_chunks: BTreeSet<usize> = BTreeSet::new();
        let mut expected_total: Option<usize> = None;
        let mut contrib: Vec<(i64, i64)> = Vec::new();
        let mut kv_line_count = 0usize;

        for (i, (marker, fid, body)) in items.iter().enumerate() {
            let mut has_kv = false;
            for ln in body.lines() {
                if parse_kv_line(ln).is_some() {
                    kv_line_count += 1;
                    has_kv = true;
                }
            }
            if has_kv || marker.is_some() {
                contrib.push((*fid, ep_id));
            }
            if let Some((k, n)) = *marker {
                seen_chunks.insert(k);
                expected_total = Some(expected_total.map_or(n, |cur| cur.max(n)));
            }
            if i == 0 {
                stitched.push_str(body);
            } else {
                let ov = structured_agg::longest_suffix_prefix_overlap_chars(&stitched, body);
                if ov > 0 {
                    stitched.push_str(&body[ov..]);
                } else {
                    if !stitched.ends_with('\n') {
                        stitched.push('\n');
                    }
                    stitched.push_str(body);
                }
            }
        }
        if kv_line_count < MIN_KV_RECORDS * MIN_KV_KEYS {
            continue;
        }

        let mut records: Vec<KvRecord> = Vec::new();
        let mut keys_order: Vec<String> = Vec::new();
        let mut seen_keys: HashSet<String> = HashSet::new();
        let mut cur: BTreeMap<String, String> = BTreeMap::new();

        for ln in stitched.lines() {
            if let Some((k, v)) = parse_kv_line(ln) {
                if cur.contains_key(&k) {
                    records.push(KvRecord { fields: cur });
                    cur = BTreeMap::new();
                }
                if seen_keys.insert(k.clone()) {
                    keys_order.push(k.clone());
                }
                cur.insert(k, v);
            }
        }
        if !cur.is_empty() {
            records.push(KvRecord { fields: cur });
        }
        if records.len() < MIN_KV_RECORDS || keys_order.len() < MIN_KV_KEYS {
            continue;
        }
        let avg_fields = records.iter().map(|r| r.fields.len()).sum::<usize>() / records.len();
        if avg_fields < 3 {
            continue;
        }

        let mut warnings = Vec::new();
        if let Some(exp) = expected_total {
            let missing: Vec<usize> = (1..=exp).filter(|k| !seen_chunks.contains(k)).collect();
            if !missing.is_empty() {
                warnings.push(format!(
                    "Partial series (missing {} of {exp} chunks); aggregates reflect available records only.",
                    missing.len()
                ));
            }
        }

        out.push(KvEpisode {
            episode_id: ep_id,
            records,
            keys_order,
            contributing_facts: contrib,
            warnings,
            chunks_seen: items.len(),
            chunks_expected: expected_total,
        });
    }
    out
}

fn extract_query_content_tokens(query: &str) -> HashSet<String> {
    let mut toks = HashSet::new();
    for w in structured_agg::split_words_lower(query) {
        if w.len() >= 3 && !structured_agg::is_generic_stopword(&w) {
            let s = structured_agg::singularize_word(&w);
            toks.insert(s);
            toks.insert(w);
        }
    }
    toks
}

fn query_connects_to_kv_episode(query: &str, q_tokens: &HashSet<String>, ep: &KvEpisode) -> bool {
    let q_lower = query.to_ascii_lowercase();
    let key_hit = ep.keys_order.iter().any(|k| {
        let kl = k.to_ascii_lowercase();
        q_tokens.contains(&kl) || (kl.len() >= 3 && contains_word(&q_lower, &kl))
    });
    if key_hit {
        return true;
    }
    let mut val_hits = 0usize;
    let mut seen_vals: HashSet<String> = HashSet::new();
    for rec in &ep.records {
        for v in rec.fields.values() {
            let vl = v.to_ascii_lowercase();
            if vl.len() >= 4 && seen_vals.insert(vl.clone()) && q_lower.contains(&vl) {
                val_hits += 1;
                if val_hits >= 1 {
                    return true;
                }
            }
        }
    }
    false
}

fn score_kv_episode(q_tokens: &HashSet<String>, ep: &KvEpisode) -> usize {
    let mut score = 0usize;
    for k in &ep.keys_order {
        if q_tokens.contains(&k.to_ascii_lowercase()) {
            score += 4;
        }
    }
    let mut matched_vals: HashSet<String> = HashSet::new();
    for rec in &ep.records {
        for v in rec.fields.values() {
            for w in structured_agg::split_words_lower(v) {
                if w.len() >= 4 && q_tokens.contains(&w) && matched_vals.insert(w) {
                    score += 1;
                }
            }
        }
    }
    score
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let mut from = 0usize;
    while let Some(rel) = haystack[from..].find(needle) {
        let pos = from + rel;
        let before_ok = pos == 0 || !haystack.as_bytes()[pos - 1].is_ascii_alphanumeric();
        let end = pos + needle.len();
        let after_ok = end == haystack.len() || !haystack.as_bytes()[end].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        from = pos + needle.len();
    }
    false
}

fn strip_generic_record_nouns(term: &str) -> String {
    const NOUNS: &[&str] = &[
        "game", "games", "variant", "variants", "record", "records",
        "entry", "entries", "row", "rows", "item", "items", "log", "logs",
        "event", "events", "match", "matches", "job", "jobs", "task", "tasks",
    ];
    let mut parts: Vec<&str> = term
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_'))
        .filter(|w| !w.is_empty())
        .collect();
    while parts.len() >= 2 {
        let last = parts[parts.len() - 1].to_ascii_lowercase();
        if NOUNS.contains(&last.as_str()) {
            parts.pop();
        } else {
            break;
        }
    }
    parts.join(" ")
}

fn value_matches_filter(val: &str, term: &str) -> bool {
    if structured_agg::cell_matches_term(val, term) {
        return true;
    }
    let vl = val.to_ascii_lowercase();
    let tl = term.trim().to_ascii_lowercase();
    !tl.is_empty() && (vl.contains(&tl) || contains_word(&vl, &tl))
}

fn apply_positive_scope_filter(
    query: &str,
    ep: &KvEpisode,
    active: &mut Vec<usize>,
    excl_used: &[String],
) -> Option<(String, String, usize, usize)> {
    const BLOCK_WORDS: &[&str] = &[
        "for", "the", "this", "that", "those", "these", "one", "two", "three",
        "more", "less", "with", "from", "when", "where", "which", "who", "what",
        "include", "list", "show", "give", "keep", "use", "play", "played",
        "over", "under", "above", "below", "between", "after", "before", "into",
        "each", "every", "same", "subgroups", "subgroup", "groups", "group",
    ];
    let q_lower = query.to_ascii_lowercase();
    let excl_low: HashSet<String> = excl_used.iter().map(|s| s.to_ascii_lowercase()).collect();
    let mut candidates: Vec<String> = Vec::new();
    for pat in ["only for ", "only "] {
        let mut from = 0usize;
        while let Some(rel) = q_lower[from..].find(pat) {
            let pos = from + rel;
            from = pos + pat.len();
            if pos > 0 && q_lower.as_bytes()[pos - 1].is_ascii_alphanumeric() {
                continue;
            }
            let prefix = q_lower[..pos].trim_end();
            if prefix.ends_with("not") || prefix.ends_with("no") {
                continue;
            }
            if let Some(tok) = q_lower[pos + pat.len()..].split_whitespace().next() {
                let clean = tok
                    .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
                    .to_string();
                if clean.len() >= 3
                    && !BLOCK_WORDS.contains(&clean.as_str())
                    && !excl_low.contains(&clean)
                    && !structured_agg::is_generic_stopword(&clean)
                {
                    candidates.push(clean);
                }
            }
        }
    }

    let before = active.len();
    for cand in candidates {
        let mut matching_keys: Vec<(String, Vec<usize>)> = Vec::new();
        for key in &ep.keys_order {
            let mut uniq: HashSet<&str> = HashSet::new();
            let mut matched: Vec<usize> = Vec::new();
            for &ri in active.iter() {
                if let Some(v) = ep.records[ri].fields.get(key) {
                    uniq.insert(v.as_str());
                    if contains_word(&v.to_ascii_lowercase(), &cand) {
                        matched.push(ri);
                    }
                }
            }
            if (2..=12).contains(&uniq.len()) && !matched.is_empty() && matched.len() < before {
                matching_keys.push((key.clone(), matched));
            }
        }
        if matching_keys.len() == 1 {
            let (k, kept) = matching_keys.into_iter().next().unwrap();
            let m = kept.len();
            *active = kept;
            return Some((k, cand, m, before));
        }
    }
    None
}

#[derive(Debug)]
struct ColMeta {
    key: String,
    order: usize,
    priority: i32,
    avg_len: usize,
    is_constant: bool,
    is_duplicate: bool,
    is_outcome: bool,
    is_date: bool,
    uniq_count: usize,
}

fn is_outcome_value(v: &str) -> bool {
    let t = v.trim();
    let Some(dash) = t.find('-') else {
        return false;
    };
    let left = &t[..dash];
    let right = &t[dash + 1..];
    if left.is_empty() || right.is_empty() || right.contains('-') {
        return false;
    }
    let ok_side = |s: &str| {
        s.chars()
            .all(|c| c.is_ascii_digit() || c == '/')
            && s.chars().any(|c| c.is_ascii_digit())
    };
    ok_side(left) && ok_side(right)
}

fn is_date_value(v: &str) -> bool {
    let b = v.trim().as_bytes();
    b.len() == 10
        && b[0..4].iter().all(u8::is_ascii_digit)
        && (b[4] == b'.' || b[4] == b'-' || b[4] == b'/')
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b[4]
        && b[8..10].iter().all(u8::is_ascii_digit)
}

fn detect_common_url_prefixes(ep: &KvEpisode, active: &[usize]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for key in &ep.keys_order {
        let mut common: Option<String> = None;
        let mut ok = true;
        for &ri in active {
            let Some(v) = ep.records[ri].fields.get(key) else {
                continue;
            };
            if v.is_empty() {
                continue;
            }
            if !(v.starts_with("https://") || v.starts_with("http://")) {
                ok = false;
                break;
            }
            let after_scheme = v.find("://").map(|i| i + 3).unwrap_or(0);
            let Some(slash_rel) = v[after_scheme..].find('/') else {
                ok = false;
                break;
            };
            let pref = v[..after_scheme + slash_rel + 1].to_string();
            match &common {
                None => common = Some(pref),
                Some(c) if c == &pref => {}
                Some(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            if let Some(p) = common {
                out.insert(key.clone(), p);
            }
        }
    }
    out
}

fn compact_cell(raw: &str, url_prefix: Option<&str>) -> String {
    let s = match url_prefix {
        Some(p) => raw.strip_prefix(p).unwrap_or(raw),
        None => raw,
    };
    s.replace('|', "/").replace('\n', " ").trim().to_string()
}

fn analyze_columns(
    ep: &KvEpisode,
    active: &[usize],
    query: &str,
    q_tokens: &HashSet<String>,
) -> Vec<ColMeta> {
    let q_lower = query.to_ascii_lowercase();
    let url_prefixes = detect_common_url_prefixes(ep, active);
    let mut seen_sigs: HashSet<Vec<String>> = HashSet::new();
    let mut out = Vec::new();

    for (order, key) in ep.keys_order.iter().enumerate() {
        let vals: Vec<String> = active
            .iter()
            .map(|&ri| {
                let raw = ep.records[ri]
                    .fields
                    .get(key)
                    .map(String::as_str)
                    .unwrap_or("");
                compact_cell(raw, url_prefixes.get(key).map(String::as_str))
            })
            .collect();
        let non_empty: Vec<&str> = vals
            .iter()
            .map(String::as_str)
            .filter(|v| !v.is_empty() && *v != "-" && *v != "?")
            .collect();
        let uniq: HashSet<&str> = non_empty.iter().copied().collect();
        let is_constant = uniq.len() <= 1;
        let avg_len = if non_empty.is_empty() {
            0
        } else {
            non_empty.iter().map(|s| s.len()).sum::<usize>() / non_empty.len()
        };
        let is_duplicate = !is_constant && !seen_sigs.insert(vals.clone());
        let outcome_hits = non_empty.iter().filter(|v| is_outcome_value(v)).count();
        let is_outcome = !non_empty.is_empty() && outcome_hits * 5 >= non_empty.len() * 4;
        let date_hits = non_empty.iter().filter(|v| is_date_value(v)).count();
        let is_date = !non_empty.is_empty() && date_hits * 5 >= non_empty.len() * 4;

        let kl = key.to_ascii_lowercase();
        let key_mentioned = q_tokens.contains(&kl) || (kl.len() >= 3 && contains_word(&q_lower, &kl));
        let mut val_mentioned = false;
        for u in &uniq {
            let ul = u.to_ascii_lowercase();
            if ul.len() >= 4 && q_lower.contains(&ul) {
                val_mentioned = true;
                break;
            }
            // Also check substring match on multi-word colon-delimited value prefixes.
            if let Some(colon) = ul.find(':') {
                let pref = ul[..colon].trim();
                if pref.len() >= 4 && q_lower.contains(pref) {
                    val_mentioned = true;
                    break;
                }
            }
        }
        let is_short_unique_id = uniq.len() == non_empty.len() && !non_empty.is_empty() && avg_len <= 16;

        let mut priority = 0i32;
        if key_mentioned {
            priority += 10;
        }
        let by_pat = format!("by {kl}");
        let per_pat = format!("per {kl}");
        if contains_word(&q_lower, &by_pat) || contains_word(&q_lower, &per_pat) {
            priority += 8;
        }
        if val_mentioned {
            priority += 8;
        }
        if is_outcome {
            priority += 7;
        }
        if is_short_unique_id {
            priority += 5;
        }
        if is_date {
            priority += 4;
        }
        if uniq.len() >= 2 && uniq.len() <= 20 {
            priority += 2;
        }
        // Penalize unmentioned purely numeric columns (e.g. ratings/diffs/times).
        let num_hits = non_empty
            .iter()
            .filter(|v| {
                v.trim_start_matches(['+', '-'])
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.')
            })
            .count();
        if !key_mentioned && !non_empty.is_empty() && num_hits * 5 >= non_empty.len() * 4 {
            priority -= 3;
        }

        out.push(ColMeta {
            key: key.clone(),
            order,
            priority,
            avg_len,
            is_constant,
            is_duplicate,
            is_outcome,
            is_date,
            uniq_count: uniq.len(),
        });
    }
    out
}

fn emit_prefix_tally(
    out: &mut Vec<String>,
    ep: &KvEpisode,
    indices: &[usize],
    group_key: &str,
    outcome_key: Option<&str>,
    query_lower: &str,
) {
    let mut colon_hits = 0usize;
    let mut non_empty = 0usize;
    for &ri in indices {
        if let Some(v) = ep.records[ri].fields.get(group_key) {
            if !v.is_empty() {
                non_empty += 1;
                if v.contains(':') {
                    colon_hits += 1;
                }
            }
        }
    }
    if non_empty == 0 || colon_hits * 2 < non_empty {
        return;
    }
    // Check which prefix families (before ':') are explicitly mentioned in query.
    let mut families: BTreeMap<String, Vec<(String, usize)>> = BTreeMap::new();
    for &ri in indices {
        let Some(v) = ep.records[ri].fields.get(group_key) else {
            continue;
        };
        let Some(ci) = v.find(':') else { continue };
        let fam = v[..ci].trim();
        let sub = v[ci + 1..].trim();
        let sub_base = sub.split(',').next().unwrap_or(sub).trim();
        if fam.len() >= 4 && query_lower.contains(&fam.to_ascii_lowercase()) {
            families
                .entry(fam.to_string())
                .or_default()
                .push((sub_base.to_string(), ri));
        }
    }
    for (fam, pairs) in families {
        let mut by_sub: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (sb, ri) in pairs {
            by_sub.entry(sb).or_default().push(ri);
        }
        let mut items: Vec<(String, Vec<usize>)> = by_sub.into_iter().collect();
        items.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
        let parts: Vec<String> = items
            .iter()
            .take(12)
            .map(|(sb, idxs)| {
                if let Some(ok) = outcome_key {
                    let mut oc: BTreeMap<&str, usize> = BTreeMap::new();
                    for &ri in idxs {
                        let ov = ep.records[ri].fields.get(ok).map(String::as_str).unwrap_or("?");
                        *oc.entry(ov).or_insert(0) += 1;
                    }
                    let ostr = oc.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(",");
                    format!("{sb}: n={} ({ostr})", idxs.len())
                } else {
                    format!("{sb}: n={}", idxs.len())
                }
            })
            .collect();
        if !parts.is_empty() {
            out.push(format!("{group_key} [{fam}] by sub-label: {}", parts.join("; ")));
        }
    }
}


fn emit_minority_flag_lines(
    out: &mut Vec<String>,
    ep: &KvEpisode,
    active: &[usize],
    col_info: &[ColMeta],
    focal: Option<&(String, String, String)>,
    group_key: Option<&str>,
    query_lower: &str,
) {
    let url_prefixes = detect_common_url_prefixes(ep, active);
    // Find best short unique ID column if present.
    let id_key = col_info
        .iter()
        .find(|c| {
            !c.is_constant
                && !c.is_date
                && !c.is_outcome
                && c.uniq_count == active.len()
                && c.avg_len <= 16
        })
        .map(|c| c.key.as_str());

    for cm in col_info {
        if cm.is_constant || cm.is_duplicate || cm.is_date || cm.is_outcome {
            continue;
        }
        if !(2..=4).contains(&cm.uniq_count) {
            continue;
        }
        if Some(cm.key.as_str()) == group_key {
            continue;
        }
        if let Some((_, k1, k2)) = focal {
            if cm.key == *k1 || cm.key == *k2 {
                continue;
            }
        }
        let mut counts: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for &ri in active {
            if let Some(v) = ep.records[ri].fields.get(&cm.key) {
                if !v.is_empty() {
                    counts.entry(v.clone()).or_default().push(ri);
                }
            }
        }
        for (val, idxs) in counts {
            let vl = val.to_ascii_lowercase();
            let v_sing = structured_agg::singularize_word(&vl);
            if idxs.len() * 2 >= active.len() || vl.len() < 4 {
                continue;
            }
            if !query_lower.contains(&vl) && !(v_sing.len() >= 4 && query_lower.contains(&v_sing)) {
                continue;
            }
            let items: Vec<String> = idxs
                .iter()
                .take(20)
                .map(|&ri| {
                    let rec = &ep.records[ri];
                    let mut parts: Vec<String> = Vec::new();
                    if let Some(ik) = id_key {
                        if let Some(raw) = rec.fields.get(ik) {
                            parts.push(compact_cell(raw, url_prefixes.get(ik).map(String::as_str)));
                        }
                    }
                    if let Some((entity, k1, k2)) = focal {
                        if rec.fields.get(k1).map(String::as_str) == Some(entity.as_str()) {
                            parts.push(k1.clone());
                        } else if rec.fields.get(k2).map(String::as_str) == Some(entity.as_str()) {
                            parts.push(k2.clone());
                        }
                    }
                    if let Some(gk) = group_key {
                        if let Some(gv) = rec.fields.get(gk) {
                            parts.push(gv.clone());
                        }
                    }
                    parts.join(" ")
                })
                .filter(|s| !s.is_empty())
                .collect();
            if !items.is_empty() {
                out.push(format!(
                    "Flagged {} = \"{val}\" (n={}): {}",
                    cm.key,
                    idxs.len(),
                    items.join(", ")
                ));
            }
        }
    }
}

fn build_kv_summary_lines(
    ep: &KvEpisode,
    active: &[usize],
    col_info: &[ColMeta],
    query: &str,
    q_tokens: &HashSet<String>,
) -> Vec<String> {
    let mut lines = Vec::new();
    let q_lower = query.to_ascii_lowercase();
    let outcome_key = col_info.iter().find(|c| c.is_outcome && !c.is_constant).map(|c| c.key.as_str());

    // Emit date span if a date column exists.
    if let Some(dc) = col_info.iter().find(|c| c.is_date) {
        let mut dates: Vec<&str> = active
            .iter()
            .filter_map(|&ri| ep.records[ri].fields.get(&dc.key).map(String::as_str))
            .filter(|s| is_date_value(s))
            .collect();
        dates.sort();
        if let (Some(first), Some(last)) = (dates.first(), dates.last()) {
            lines.push(format!("Date span ({}): {first} to {last}", dc.key));
        }
    }

    // Detect focal entity appearing in >= 80% of qualifying records across exactly
    // two role keys (e.g., two participant/actor keys).
    let mut val_key_counts: HashMap<String, HashMap<String, usize>> = HashMap::new();
    for &ri in active {
        for (k, v) in &ep.records[ri].fields {
            if !v.is_empty() && v != "-" && v != "?" && v.len() <= 40 {
                *val_key_counts
                    .entry(v.clone())
                    .or_default()
                    .entry(k.clone())
                    .or_insert(0) += 1;
            }
        }
    }
    let min_focal = (active.len() * 4 + 4) / 5; // ceil(0.8 * n)
    let focal: Option<(String, String, String)> = val_key_counts
        .into_iter()
        .filter_map(|(val, kmap)| {
            if kmap.len() != 2 || val.len() < 3 {
                return None;
            }
            let mut ks: Vec<String> = kmap.into_keys().collect();
            ks.sort();
            let (k1, k2) = (ks[0].clone(), ks[1].clone());
            // Count strictly exclusive (XOR) records so mirror tags never falsely dominate.
            let mut xor_count = 0usize;
            for &ri in active {
                let rec = &ep.records[ri];
                let m1 = rec.fields.get(&k1).map(String::as_str) == Some(val.as_str());
                let m2 = rec.fields.get(&k2).map(String::as_str) == Some(val.as_str());
                if m1 ^ m2 {
                    xor_count += 1;
                }
            }
            if xor_count < min_focal {
                return None;
            }
            let vl = val.to_ascii_lowercase();
            let score = if contains_word(&q_lower, &vl) { 10 } else { 1 };
            Some((score, xor_count, val, k1, k2))
        })
        .max_by_key(|(s, t, _, _, _)| (*s, *t))
        .map(|(_, _, val, k1, k2)| (val, k1, k2));

    // Helper to pick best query-mentioned grouping key (optionally excluding role keys).
    let pick_group_key = |skip_a: Option<&str>, skip_b: Option<&str>| -> Option<&str> {
        col_info
            .iter()
            .filter(|c| {
                !c.is_constant
                    && !c.is_duplicate
                    && !c.is_outcome
                    && !c.is_date
                    && c.uniq_count >= 2
                    && c.uniq_count <= active.len()
                    && Some(c.key.as_str()) != skip_a
                    && Some(c.key.as_str()) != skip_b
            })
            .filter(|c| {
                let kl = c.key.to_ascii_lowercase();
                q_tokens.contains(&kl) || (kl.len() >= 3 && contains_word(&q_lower, &kl))
            })
            .max_by_key(|c| c.priority)
            .map(|c| c.key.as_str())
    };

    if let Some((entity, k1, k2)) = &focal {
        let mut r1: Vec<usize> = Vec::new();
        let mut r2: Vec<usize> = Vec::new();
        for &ri in active {
            let rec = &ep.records[ri];
            let m1 = rec.fields.get(k1).map(String::as_str) == Some(entity.as_str());
            let m2 = rec.fields.get(k2).map(String::as_str) == Some(entity.as_str());
            if m1 && !m2 {
                r1.push(ri);
            } else if m2 && !m1 {
                r2.push(ri);
            }
        }
        if !r1.is_empty() && !r2.is_empty() {
            lines.push(format!(
                "Role split for \"{entity}\": {k1}={}, {k2}={}",
                r1.len(),
                r2.len()
            ));
            if let Some(gk) = pick_group_key(Some(k1.as_str()), Some(k2.as_str())) {
                // If prefix families are queried (colon-delimited labels), emit per-role prefix tallies.
                let before_len = lines.len();
                emit_prefix_tally(&mut lines, ep, active, gk, outcome_key, &q_lower);
                if lines.len() > before_len {
                    lines.truncate(before_len);
                    for (rlabel, ridxs) in [(k1.as_str(), &r1), (k2.as_str(), &r2)] {
                        let start_i = lines.len();
                        emit_prefix_tally(&mut lines, ep, ridxs, gk, outcome_key, &q_lower);
                        for idx_ln in start_i..lines.len() {
                            lines[idx_ln] = format!("{rlabel} {}", lines[idx_ln]);
                        }
                    }
                } else {
                    for (rlabel, ridxs) in [(k1.as_str(), &r1), (k2.as_str(), &r2)] {
                        emit_group_tally(&mut lines, ep, ridxs, &format!("{rlabel} by {gk}"), gk, outcome_key);
                    }
                }
            }
        }
    } else if let Some(gk) = pick_group_key(None, None) {
        emit_group_tally(&mut lines, ep, active, &format!("Counts by {gk}"), gk, outcome_key);
        emit_prefix_tally(&mut lines, ep, active, gk, outcome_key, &q_lower);
    }

    let flag_gk = match &focal {
        Some((_, k1, k2)) => pick_group_key(Some(k1.as_str()), Some(k2.as_str())),
        None => pick_group_key(None, None),
    };
    emit_minority_flag_lines(&mut lines, ep, active, col_info, focal.as_ref(), flag_gk, &q_lower);
    lines
}

fn emit_group_tally(
    out: &mut Vec<String>,
    ep: &KvEpisode,
    indices: &[usize],
    title: &str,
    group_key: &str,
    outcome_key: Option<&str>,
) {
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &ri in indices {
        let gv = ep.records[ri]
            .fields
            .get(group_key)
            .map(String::as_str)
            .unwrap_or("(missing)");
        groups.entry(gv.to_string()).or_default().push(ri);
    }
    let mut items: Vec<(String, Vec<usize>)> = groups.into_iter().collect();
    items.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
    let max_show = 16usize;
    let mut parts: Vec<String> = Vec::new();
    for (gv, idxs) in items.iter().take(max_show) {
        if let Some(ok) = outcome_key {
            let mut oc: BTreeMap<&str, usize> = BTreeMap::new();
            for &ri in idxs {
                let ov = ep.records[ri]
                    .fields
                    .get(ok)
                    .map(String::as_str)
                    .unwrap_or("?");
                *oc.entry(ov).or_insert(0) += 1;
            }
            let ostr = oc
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(",");
            parts.push(format!("{gv}: n={} ({ostr})", idxs.len()));
        } else {
            parts.push(format!("{gv}: n={}", idxs.len()));
        }
    }
    if items.len() > max_show {
        parts.push(format!("+{} more", items.len() - max_show));
    }
    out.push(format!("{title}: {}", parts.join("; ")));
}
