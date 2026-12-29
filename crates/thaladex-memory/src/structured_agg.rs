//! General, schema-free structured-history aggregate compiler.
//!
//! When a query expresses explicit numeric/statistical aggregate intent over
//! authorized delimited tabular records (TSV, CSV, or pipe-delimited), this
//! module reassembles the complete authorized table (stitching consecutive
//! overlapping `[Chunk k/N]` segments and preserving non-overlapping rows),
//! applies query-driven exclusions, single-value categorical scoping, quoted
//! slash-group comparisons, timezone-aware time-of-day bucketing, and derived
//! per-unit ratios, and emits a compact cited candidate capped at 35% of the
//! effective token budget.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use chrono::{Duration, NaiveDate, NaiveDateTime, NaiveTime, Timelike};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::compiler::{ExclusionMatcher, estimate_tokens};
use crate::memory::{Fact, MemoryStore};

/// Hard ceiling on total authorized facts scanned for aggregate compilation.
pub const MAX_AGG_FACTS_TOTAL: usize = 10_000;
/// Keyset page size used when scanning authorized facts.
pub const MAX_AGG_PAGE_SIZE: usize = 1_000;
/// Hard ceiling on total authorized fact statement bytes scanned (16 MiB).
pub const MAX_AGG_BYTES: usize = 16 * 1024 * 1024;
/// Backwards-compatible alias for `MAX_AGG_FACTS_TOTAL`.
pub const MAX_AGG_FACTS: usize = MAX_AGG_FACTS_TOTAL;
/// Maximum fraction of effective token budget allowed for the aggregate block.
pub const MAX_AGG_BUDGET_PCT: usize = 35;
/// Overlap character search window for consecutive `[Chunk k/N]` facts.
const MIN_OVERLAP_CHARS: usize = 16;
const MAX_OVERLAP_CHARS: usize = 512;
/// Minimum columns for a delimited record to count as tabular.
const MIN_TABLE_COLS: usize = 3;
/// Cardinality bounds for low-cardinality categorical scoping / entity summaries.
const MIN_CAT_CARDINALITY: usize = 2;
const MAX_CAT_CARDINALITY: usize = 40;
/// Number of top authorized retrieval hits inspected for tabular structure.
const TOP_HITS_TABULAR_PROBE: usize = 12;

/// Output of structured aggregate compilation.
#[derive(Debug, Clone)]
pub struct StructuredAggregate {
    pub key_hash: String,
    pub citation: String,
    pub text: String,
    pub contributing_fact_ids: Vec<String>,
    pub total_rows: usize,
    pub scoped_rows: usize,
    pub partial_series: bool,
    pub estimated_tokens: usize,
}

/// Request context passed from `compile_context_with_build`.
pub(crate) struct AggregateInput<'a> {
    pub store: &'a MemoryStore,
    pub query: &'a str,
    pub layer: Option<&'a str>,
    pub corpus: Option<&'a str>,
    pub as_of: Option<&'a str>,
    pub strict_valid_time: bool,
    pub effective_budget: usize,
    pub mem_hits: &'a [Value],
    pub exclusions: &'a ExclusionMatcher,
}

/// Main entry point invoked after authorized retrieval and before packing.
/// Returns `None` whenever the query or authorized evidence does not satisfy
/// the strict trigger gate or when even the minimal aggregate exceeds 35% of
/// `effective_budget`.
pub(crate) fn try_build_structured_aggregate(input: &AggregateInput<'_>) -> Option<StructuredAggregate> {
    if let Some(agg) = try_build_tabular_aggregate(input) {
        return Some(agg);
    }
    crate::kv_records::try_build_kv_record_aggregate(input)
}

fn try_build_tabular_aggregate(input: &AggregateInput<'_>) -> Option<StructuredAggregate> {
    if input.effective_budget < 80 {
        return None;
    }
    let agg_budget = input.effective_budget.saturating_mul(MAX_AGG_BUDGET_PCT) / 100;
    if agg_budget < 48 {
        return None;
    }

    // 1. Inspect top authorized retrieval hits for delimited tabular structure.
    let probe_delim = detect_tabular_delimiter_in_hits(input.mem_hits)?;

    // 2. Strict query intent gate (or period-over-period entity delta fallback).
    let intent = match parse_query_intent(input.query) {
        Some(it) => it,
        None => return try_build_period_entity_delta(input, probe_delim, agg_budget),
    };

    // 3. Fetch complete authorized facts in scope under one read snapshot.
    let (facts, fetch_truncated) = fetch_authorized_facts(input)?;
    if facts.is_empty() {
        return None;
    }
    let scanned_fact_count = facts.len();

    // 4. Filter exclusions using the compiler's shared ExclusionMatcher.
    let filtered_facts: Vec<Fact> = facts
        .into_iter()
        .filter(|f| !input.exclusions.is_excluded(&f.statement))
        .collect();
    if filtered_facts.is_empty() {
        return None;
    }

    // 5. Group by episode, detect chunk gaps, reassemble overlapping chunks,
    //    and parse tabular rows with consistent delimiter.
    let assembled = assemble_table(&filtered_facts, probe_delim, input.query)?;
    if assembled.rows.is_empty() || assembled.headers.len() < MIN_TABLE_COLS {
        return None;
    }

    // 6. Infer column types and units (purely from header + cell values).
    let schema = infer_schema(&assembled.headers, &assembled.rows);
    let numeric_cols: Vec<usize> = schema
        .iter()
        .enumerate()
        .filter_map(|(i, c)| matches!(c.kind, ColKind::Numeric).then_some(i))
        .collect();
    if numeric_cols.is_empty() {
        return None;
    }

    // Require at least one query term to match a column header, extracted ratio
    // metric, comparison group term, or categorical value so non-relevant
    // aggregate words over an unrelated table do not falsely trigger.
    if !query_connects_to_table(input.query, &intent, &schema, &assembled.rows) {
        return None;
    }

    // 7. Apply single-value low-cardinality categorical scope filters.
    let exclusion_clauses = extract_exclusion_terms(input.query);
    let (scoped_indices_0, scope_filters) =
        apply_categorical_scope(input.query, &intent, &schema, &assembled.rows);

    // 8. Apply explicit row exclusions (after scoping so counts reflect scope).
    let (scoped_indices, excl_note) = apply_row_exclusions(
        &scoped_indices_0,
        &exclusion_clauses,
        &schema,
        &assembled.rows,
    );
    if scoped_indices.is_empty() {
        return None;
    }

    // 9. Match quoted slash-separated comparison groups (if present).
    let group_stats = compute_group_stats(
        &intent,
        &schema,
        &assembled.rows,
        &scoped_indices,
        &numeric_cols,
        input.query,
    );

    // 10. Compute derived per-unit ratios (if requested).
    let ratio_spec = detect_ratio_spec(input.query, &schema, &numeric_cols);

    // 11. Compute timezone-aware time-of-day buckets (if requested and possible).
    let tod_stats = compute_time_of_day_stats(
        input.query,
        &intent,
        &schema,
        &assembled.rows,
        &scoped_indices,
        &numeric_cols,
    );

    // 12. Pick overall query-relevant numeric columns for summary if neither
    //     group comparison nor time-of-day buckets already cover them.
    let relevant_num_cols = select_relevant_numeric_cols(input.query, &schema, &numeric_cols, 4);

    // Ensure at least one concrete computation succeeded before emitting.
    let has_computation = group_stats.is_some()
        || ratio_spec.is_some()
        || tod_stats.is_some()
        || !relevant_num_cols.is_empty();
    if !has_computation {
        return None;
    }

    // If query lacked a quoted slash-group, ratio, and time-of-day breakdown,
    // require an explicit strong statistical operator AND a matched metric column
    // so prose questions over logs with numbers never hijack packing.
    if group_stats.is_none() && ratio_spec.is_none() && tod_stats.is_none()
        && (!intent.has_strong_stat_op || relevant_num_cols.is_empty()) {
            return None;
        }

    // 13. Build provenance citation string.
    let citation = build_citation(&assembled.contributing_facts);
    let scope_desc = build_scope_desc(input.corpus, &assembled);

    // 14. Render core aggregate lines (compact, plain ASCII, no em/en dashes).
    let mut core_lines: Vec<String> = Vec::new();
    core_lines.push(format!(
        "Structured Aggregate ({scope_desc}; rows={}; {citation})",
        assembled.rows.len()
    ));

    if fetch_truncated {
        core_lines.push(format!(
            "WARNING: Partial series (resource cap reached after {scanned_fact_count} facts; additional authorized facts exist beyond cap); aggregates reflect scanned rows only and are incomplete."
        ));
    }

    for warn in &assembled.warnings {
        core_lines.push(format!("WARNING: {warn}"));
    }

    if assembled.skipped_rows > 0 {
        core_lines.push(format!(
            "Note: {} malformed/partial line(s) skipped during parsing.",
            assembled.skipped_rows
        ));
    }

    // Index where optional incomplete-numeric-cell disclosure is inserted so
    // it stays grouped with mandatory warnings/notes at the top of the block.
    let disclosure_insert_idx = core_lines.len();
    let mut emitted_metric_cols: BTreeSet<usize> = BTreeSet::new();

    for sf in &scope_filters {
        core_lines.push(format!(
            "Scope filter: {} = \"{}\" ({}/{} rows)",
            sf.col_name, sf.value, sf.matched_rows, sf.before_rows
        ));
    }

    if let Some((used_terms, removed, after)) = &excl_note {
        let joined = used_terms
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(", ");
        core_lines.push(format!(
            "Excluded: {joined} ({removed} rows removed -> {after} qualifying)"
        ));
    }

    if let Some(gs) = &group_stats {
        core_lines.push(format!(
            "Groups (n={}; overlap={}, unclass={}{}; mean=per-rec, sum=total):",
            scoped_indices.len(),
            gs.overlap_count,
            gs.unclassified_count,
            if gs.overlap_count == 0 && gs.unclassified_count == 0 {
                ", exact partition"
            } else {
                ""
            }
        ));
        let mut emitted_ratio_legend = false;
        for g in &gs.groups {
            let mut parts: Vec<String> = vec![format!("n={}", g.indices.len())];
            for &(col_idx, valid_n, mean, sum) in &g.metric_stats {
                emitted_metric_cols.insert(col_idx);
                let mut m = if is_non_additive_metric_col(&schema[col_idx]) {
                    format!("{} mean={}", col_label(&schema[col_idx]), fmt_num(mean, 2))
                } else {
                    format!(
                        "{} mean={} sum={}",
                        col_label(&schema[col_idx]),
                        fmt_num(mean, 2),
                        fmt_num(sum, 2)
                    )
                };
                if valid_n != g.indices.len() {
                    m.push_str(&format!(" (valid n={valid_n})"));
                }
                parts.push(m);
            }
            core_lines.push(format!("- {} [{}]: {}", g.label, g.display_terms, parts.join("; ")));
            if let Some(rs) = &ratio_spec
                && let Some(rc) = compute_ratio(&assembled.rows, &g.indices, rs.num_col, rs.den_col)
            {
                emitted_metric_cols.insert(rs.num_col);
                emitted_metric_cols.insert(rs.den_col);
                let r_note = if !emitted_ratio_legend {
                    emitted_ratio_legend = true;
                    "; sum/sum vs avg/rec"
                } else {
                    ""
                };
                core_lines.push(format!(
                    "  {} ratio: total/total={}, mean_of_ratios={} (n={}{r_note})",
                    rs.label,
                    fmt_num(rc.ratio_of_totals, 3),
                    fmt_num(rc.mean_of_ratios, 3),
                    rc.n
                ));
            }
        }
        if gs.groups.len() == 2 {
            let g0 = &gs.groups[0];
            let g1 = &gs.groups[1];
            let n0 = g0.indices.len();
            let n1 = g1.indices.len();
            let mut delta_parts: Vec<String> = Vec::new();
            for &(col_idx, v0, m0, s0) in &g0.metric_stats {
                if let Some(&(_, v1, m1, s1)) =
                    g1.metric_stats.iter().find(|&&(c, _, _, _)| c == col_idx)
                {
                    let diff = m0 - m1;
                    if !diff.is_finite() {
                        continue;
                    }
                    let dir = if diff.abs() < 0.005 {
                        "equal (0.00/rec)".to_string()
                    } else if diff > 0.0 {
                        format!("{} +{:.2}/rec", g0.label, diff)
                    } else {
                        format!("{} +{:.2}/rec", g1.label, -diff)
                    };
                    let valid_note = if v0 != n0 || v1 != n1 {
                        format!(" [v={v0}/{v1}]")
                    } else {
                        String::new()
                    };
                    let sum_guard = if n0 != n1
                        && !is_non_additive_metric_col(&schema[col_idx])
                        && (s1 - s0).is_finite()
                        && (s1 - s0).abs() >= 0.01
                    {
                        format!(" (sum diff {:.2} is total across n={n0} vs {n1}, not avg)", (s1 - s0).abs())
                    } else {
                        String::new()
                    };
                    delta_parts.push(format!(
                        "{}: {dir}{valid_note}{sum_guard}",
                        col_label(&schema[col_idx])
                    ));
                }
            }
            if !delta_parts.is_empty() {
                let size_note = if n0 != n1 {
                    format!("n={n0} vs {n1}, unequal")
                } else {
                    format!("n={n0} vs {n1}")
                };
                core_lines.push(format!(
                    "Mean delta ({}-{}; {size_note}): {}",
                    g0.label,
                    g1.label,
                    delta_parts.join("; ")
                ));
            }
            if let Some(rs) = &ratio_spec
                && let (Some(r0), Some(r1)) = (
                    compute_ratio(&assembled.rows, &g0.indices, rs.num_col, rs.den_col),
                    compute_ratio(&assembled.rows, &g1.indices, rs.num_col, rs.den_col),
                )
            {
                let d_tot = r0.ratio_of_totals - r1.ratio_of_totals;
                let d_mor = r0.mean_of_ratios - r1.mean_of_ratios;
                if d_tot.is_finite() && d_mor.is_finite() {
                    let d_tot = if d_tot.abs() < 0.0005 { 0.0 } else { d_tot };
                    let d_mor = if d_mor.abs() < 0.0005 { 0.0 } else { d_mor };
                    core_lines.push(format!(
                        "Ratio delta ({}-{}): total/total={:+.3}, mean_of_ratios={:+.3}",
                        g0.label,
                        g1.label,
                        d_tot,
                        d_mor
                    ));
                }
            }
        }
    } else if let Some(rs) = &ratio_spec
        && let Some(rc) = compute_ratio(&assembled.rows, &scoped_indices, rs.num_col, rs.den_col)
    {
        emitted_metric_cols.insert(rs.num_col);
        emitted_metric_cols.insert(rs.den_col);
        core_lines.push(format!(
            "Derived ratio {} (scoped n={}): total/total={} (sum/sum) [{}/{}], mean_of_ratios={} (avg/rec, valid n={}) [per-row ratio avg, not sum/sum]",
            rs.label,
            scoped_indices.len(),
            fmt_num(rc.ratio_of_totals, 3),
            fmt_num(rc.sum_num, 2),
            fmt_num(rc.sum_den, 2),
            fmt_num(rc.mean_of_ratios, 3),
            rc.n
        ));
    }

    // Overall scoped metric summary (when no group comparison covers them, or for
    // explicit total/average queries without groups).
    if group_stats.is_none() && !relevant_num_cols.is_empty() {
        let mut parts: Vec<String> = Vec::new();
        for &col_idx in &relevant_num_cols {
            if let Some((n, sum, mean)) = col_stats(&assembled.rows, &scoped_indices, col_idx) {
                emitted_metric_cols.insert(col_idx);
                if is_non_additive_metric_col(&schema[col_idx]) {
                    parts.push(format!(
                        "{} mean={} (n={})",
                        col_label(&schema[col_idx]),
                        fmt_num(mean, 2),
                        n
                    ));
                } else {
                    parts.push(format!(
                        "{} mean={} sum={} (n={})",
                        col_label(&schema[col_idx]),
                        fmt_num(mean, 2),
                        fmt_num(sum, 2),
                        n
                    ));
                }
            }
        }
        if !parts.is_empty() {
            core_lines.push(format!(
                "Scoped totals/means (n={}) [mean=per-rec, sum=total]: {}",
                scoped_indices.len(),
                parts.join("; ")
            ));
        }
    }

    if let Some(tod) = &tod_stats {
        let tz_note = if let Some(ref tz_name) = tod.target_tz_label {
            format!("{} in {}", tod.ts_col_name, tz_name)
        } else {
            tod.ts_col_name.clone()
        };
        let mut hdr = format!("Time-of-day ({tz_note}, n={}", tod.parsed_rows);
        if tod.tz_unknown_rows > 0 {
            hdr.push_str(&format!(", tz_unconverted={}", tod.tz_unknown_rows));
        }
        if tod.unparsed_rows > 0 {
            hdr.push_str(&format!(", unparsed={}", tod.unparsed_rows));
        }
        if tod.emit_bucket_sums {
            hdr.push_str("; mean=per-rec, sum=bucket total):");
        } else {
            hdr.push_str("; mean=per-rec):");
        }
        core_lines.push(hdr);
        for b in &tod.buckets {
            let mut parts: Vec<String> = vec![format!("n={}", b.count)];
            for &(col_idx, valid_n, mean, sum) in &b.metric_stats {
                emitted_metric_cols.insert(col_idx);
                let mut m = if tod.emit_bucket_sums && !is_non_additive_metric_col(&schema[col_idx]) {
                    format!(
                        "{} mean={} sum={}",
                        col_label(&schema[col_idx]),
                        fmt_num(mean, 2),
                        fmt_num(sum, 2)
                    )
                } else {
                    format!("{} mean={}", col_label(&schema[col_idx]), fmt_num(mean, 2))
                };
                if valid_n != b.count {
                    m.push_str(&format!(" (valid n={valid_n})"));
                }
                parts.push(m);
            }
            core_lines.push(format!("- {} ({}): {}", b.name, b.window, parts.join("; ")));
        }
        if !tod.highest_mean.is_empty() {
            let hm = tod
                .highest_mean
                .iter()
                .map(|(col_idx, bname, val, vn)| {
                    format!(
                        "{}={} ({}, n={vn})",
                        col_label(&schema[*col_idx]),
                        bname,
                        fmt_num(*val, 2)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            core_lines.push(format!("  Highest mean: {hm}"));
        }
        if !tod.highest_sum.is_empty() {
            let hs = tod
                .highest_sum
                .iter()
                .map(|(col_idx, bname, val, vn)| {
                    format!(
                        "{}={} ({}, n={vn})",
                        col_label(&schema[*col_idx]),
                        bname,
                        fmt_num(*val, 2)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            core_lines.push(format!("  Highest sum: {hs}"));
        }
    }

    // Disclose missing/padded or invalid numeric cells across scoped rows for
    // every emitted numeric metric (never trimmed under tight budgets).
    let mut incomplete_metrics: Vec<String> = Vec::new();
    for &col_idx in &emitted_metric_cols {
        let counts = count_numeric_cells(&assembled.rows, &scoped_indices, col_idx);
        if counts.missing_n > 0 || counts.invalid_n > 0 {
            incomplete_metrics.push(format!(
                "{} missing/padded={}, invalid={} (valid n={})",
                col_label(&schema[col_idx]),
                counts.missing_n,
                counts.invalid_n,
                counts.valid_n
            ));
        }
    }
    if !incomplete_metrics.is_empty() {
        core_lines.insert(
            disclosure_insert_idx,
            format!(
                "Note: Incomplete numeric cells in scoped rows (n={}): {}.",
                scoped_indices.len(),
                incomplete_metrics.join("; ")
            ),
        );
    }

    // Check core block fits within 35% budget.
    let mut final_lines = core_lines.clone();
    let core_text = final_lines.join("\n");
    if estimate_tokens(&core_text) > agg_budget {
        // Attempt compact trim: drop only optional summary extras.
        // Never drop WARNING: or Note: disclosure lines; fail closed instead.
        final_lines.retain(|l| !l.starts_with("  Highest sum:"));
        if estimate_tokens(&final_lines.join("\n")) > agg_budget {
            return None;
        }
    }

    if group_stats.is_none()
        && let Some(cat_bd) = compute_explicit_categorical_breakdown(
            input.query,
            &schema,
            &assembled.rows,
            &scoped_indices,
            &scope_filters,
            &numeric_cols,
        )
    {
        let mut cat_lines = Vec::with_capacity(cat_bd.buckets.len() + 1);
        cat_lines.push(format!("Breakdown by {}:", cat_bd.col_name));
        for b in &cat_bd.buckets {
            let mut parts = vec![format!("n={}", b.count)];
            for &(mc, vn, mean, sum) in &b.metric_stats {
                let mut m = if is_non_additive_metric_col(&schema[mc]) {
                    format!("{} mean={}", col_label(&schema[mc]), fmt_num(mean, 2))
                } else {
                    format!(
                        "{} mean={} sum={}",
                        col_label(&schema[mc]),
                        fmt_num(mean, 2),
                        fmt_num(sum, 2)
                    )
                };
                if vn != b.count {
                    m.push_str(&format!(" (valid n={vn})"));
                }
                parts.push(m);
            }
            cat_lines.push(format!("- {}: {}", b.display_val, parts.join("; ")));
        }
        let mut trial = final_lines.clone();
        trial.extend(cat_lines.iter().cloned());
        if estimate_tokens(&trial.join("\n")) <= agg_budget {
            final_lines = trial;
        }
    }

    // 15. Optional compact detail preservation for multi-part selection/optimization
    //     queries (ONLY if strictly inside the 35% cap).
    if intent.has_selection_intent {
        let extra_lines = build_detail_preservation_lines(
            input.query,
            &schema,
            &assembled.rows,
            &scoped_indices,
            &scope_filters,
            &numeric_cols,
        );
        for line in extra_lines {
            final_lines.push(line);
            if estimate_tokens(&final_lines.join("\n")) > agg_budget {
                final_lines.pop();
                break;
            }
        }
    }

    let text = final_lines.join("\n");
    let est = estimate_tokens(&text);
    if est > agg_budget {
        return None;
    }

    // Deterministic key hash over query + contributing fact IDs + text.
    let mut hasher = Sha256::new();
    hasher.update(input.query.as_bytes());
    hasher.update(b"\0");
    for (fid, _) in &assembled.contributing_facts {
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

    let contributing_fact_ids = assembled
        .contributing_facts
        .iter()
        .map(|(fid, _)| format!("fact:{fid}"))
        .collect();

    Some(StructuredAggregate {
        key_hash,
        citation,
        text,
        contributing_fact_ids,
        total_rows: assembled.rows.len(),
        scoped_rows: scoped_indices.len(),
        partial_series: fetch_truncated || !assembled.warnings.is_empty(),
        estimated_tokens: est,
    })
}

// ---------- Query Intent & Text Normalization ----------

#[derive(Debug)]
struct QueryIntent {
    has_strong_stat_op: bool,
    has_tod_intent: bool,
    has_selection_intent: bool,
    quoted_groups: Vec<QuotedGroup>,
}

#[derive(Debug, Clone)]
struct QuotedGroup {
    raw_span: String,
    terms: Vec<String>,
}

fn parse_query_intent(query: &str) -> Option<QueryIntent> {
    let q_lower = query.to_ascii_lowercase();
    let tokens: Vec<String> = split_words_lower(&q_lower);
    if tokens.is_empty() {
        return None;
    }

    let has_stat_word = tokens.iter().any(|w| {
        matches!(
            w.as_str(),
            "average" | "avg" | "mean" | "median" | "sum" | "total" | "totals"
        )
    });
    let has_per_unit = has_per_unit_phrase(&tokens);
    let has_higher_lower = q_lower.contains("generally higher")
        || q_lower.contains("generally lower")
        || q_lower.contains("higher during")
        || q_lower.contains("lower during")
        || q_lower.contains("higher in")
        || q_lower.contains("lower in")
        || tokens.iter().any(|w| matches!(w.as_str(), "highest" | "lowest"));
    let has_how_many_analyzed =
        q_lower.contains("how many") && (q_lower.contains("analyz") || q_lower.contains("total"));
    let quoted_groups = extract_quoted_slash_groups(query);
    let has_compare_phrase = tokens
        .iter()
        .any(|w| matches!(w.as_str(), "compare" | "comparison" | "versus" | "vs"))
        && (!quoted_groups.is_empty()
            || has_per_unit
            || has_stat_word
            || has_higher_lower
            || tokens.iter().any(|w| matches!(w.as_str(), "to" | "vs" | "versus")));

    let tod_hits = ["morning", "afternoon", "evening"]
        .iter()
        .filter(|&&w| tokens.iter().any(|t| t == w))
        .count();
    let has_tod_intent = tod_hits >= 2 || q_lower.contains("time of day");

    let has_selection_intent = tokens.iter().any(|w| {
        matches!(
            w.as_str(),
            "recommend" | "maximize" | "minimizing" | "minimize" | "schedule" | "favorite"
        )
    }) || q_lower.contains("best combination")
        || q_lower.contains("combo of");

    let has_strong_stat_op = has_stat_word || has_per_unit || has_higher_lower || has_how_many_analyzed;
    let triggers = has_strong_stat_op
        || (!quoted_groups.is_empty() && (has_compare_phrase || q_lower.contains("analyz")))
        || (has_compare_phrase && has_tod_intent);

    if !triggers {
        return None;
    }

    Some(QueryIntent {
        has_strong_stat_op,
        has_tod_intent,
        has_selection_intent,
        quoted_groups,
    })
}

fn has_per_unit_phrase(tokens: &[String]) -> bool {
    const PER_STOP: &[&str] = &[
        "se", "the", "a", "an", "my", "your", "our", "his", "her", "its", "their", "this",
        "that", "each", "every", "post", "row", "column", "comment", "paragraph", "sentence",
        "person", "user", "character",
    ];
    for i in 0..tokens.len().saturating_sub(1) {
        if tokens[i] == "per" {
            let next = &tokens[i + 1];
            if next.len() >= 2 && next.chars().all(|c| c.is_ascii_alphabetic()) && !PER_STOP.contains(&next.as_str()) {
                return true;
            }
        }
    }
    false
}

pub(crate) fn split_words_lower(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

fn normalize_phrase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for c in s.chars() {
        if c.is_alphanumeric() {
            for lc in c.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn compact_alnum(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

pub(crate) fn singularize_word(w: &str) -> String {
    if w.len() >= 5 && w.ends_with("ies") {
        let mut s = w[..w.len() - 3].to_string();
        s.push('y');
        return s;
    }
    if w.len() >= 4
        && w.ends_with('s')
        && !w.ends_with("ss")
        && !w.ends_with("us")
        && !w.ends_with("is")
    {
        return w[..w.len() - 1].to_string();
    }
    w.to_string()
}

fn singularize_phrase(norm: &str) -> String {
    norm.split(' ')
        .filter(|w| !w.is_empty())
        .map(singularize_word)
        .collect::<Vec<_>>()
        .join(" ")
}

fn extract_quoted_slash_groups(query: &str) -> Vec<QuotedGroup> {
    let mut groups = Vec::new();
    let chars: Vec<char> = query.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let open = chars[i];
        let close = match open {
            '"' => '"',
            '\u{201c}' => '\u{201d}',
            _ => {
                i += 1;
                continue;
            }
        };
        let start = i;
        i += 1;
        let content_start = i;
        while i < chars.len() && chars[i] != close {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let inner: String = chars[content_start..i].iter().collect();
        let raw_span: String = chars[start..=i].iter().collect();
        i += 1;
        if !inner.contains('/') {
            continue;
        }
        let terms: Vec<String> = inner
            .split('/')
            .map(|t| t.trim().to_string())
            .filter(|t| t.chars().filter(|c| c.is_alphanumeric()).count() >= 2)
            .collect();
        if terms.len() >= 2 {
            groups.push(QuotedGroup { raw_span, terms });
        }
    }
    groups
}

/// Extract exclusion terms following explicit exclusion triggers in the query.
pub(crate) fn extract_exclusion_terms(query: &str) -> Vec<String> {
    const TRIGGERS: &[&str] = &[
        "do not include",
        "don't include",
        "excluding",
        "exclude",
        "ignore",
        "except",
        "without",
    ];
    const GERUND_SKIP: &[&str] = &[
        "repeating",
        "using",
        "changing",
        "exceeding",
        "modifying",
        "double",
        "doubling",
        "missing",
        "breaking",
        "losing",
        "leaving",
        "relying",
        "counting",
        "adding",
        "dropping",
        "having",
        "making",
        "overfitting",
        "creating",
    ];
    const LEADING_ARTICLES: &[&str] = &["the ", "a ", "an ", "any ", "all ", "my "];

    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for sentence in query.split(['.', ';', '?', '!', '\n']) {
        let lower = sentence.to_ascii_lowercase();
        for &trig in TRIGGERS {
            let mut search_from = 0usize;
            while let Some(rel_pos) = lower[search_from..].find(trig) {
                let pos = search_from + rel_pos;
                search_from = pos + trig.len();
                // Require word boundary before trigger.
                if pos > 0 && lower.as_bytes()[pos - 1].is_ascii_alphanumeric() {
                    continue;
                }
                let after_start = pos + trig.len();
                if after_start >= sentence.len() {
                    continue;
                }
                let after_char = sentence[after_start..].chars().next().unwrap_or(' ');
                if after_char.is_alphanumeric() {
                    continue;
                }
                let mut clause = sentence[after_start..].trim();
                // Trim at contrastive conjunctions that start a new instruction.
                let cl_lower = clause.to_ascii_lowercase();
                let mut cut = clause.len();
                for stop in [" but ", " however ", " ensure ", " then ", " please ", " during ", " in ", " over ", " between ", " from ", " when ", " where ", " while ", " across ", " with ", " for "] {
                    if let Some(si) = cl_lower.find(stop) {
                        cut = cut.min(si);
                    }
                }
                clause = clause[..cut].trim();
                let first_word = clause
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_ascii_lowercase();
                if trig == "without" && GERUND_SKIP.contains(&first_word.as_str()) {
                    continue;
                }
                // Split clause on commas, slashes, " and ", " or ".
                let replaced = clause
                    .replace(" and ", "\x1f")
                    .replace(" or ", "\x1f")
                    .replace(" AND ", "\x1f")
                    .replace(" OR ", "\x1f")
                    .replace([',', '/'], "\x1f");
                for raw_item in replaced.split('\x1f') {
                    let mut item = raw_item
                        .trim()
                        .trim_matches(|c: char| matches!(c, '"' | '\'' | '\u{201c}' | '\u{201d}' | '\u{2018}' | '\u{2019}' | '(' | ')' | ':'))
                        .trim();
                    let mut changed = true;
                    while changed {
                        changed = false;
                        let il = item.to_ascii_lowercase();
                        for art in LEADING_ARTICLES {
                            if il.starts_with(art) && item.len() > art.len() {
                                item = item[art.len()..].trim();
                                changed = true;
                                break;
                            }
                        }
                    }
                    let word_count = item.split_whitespace().count();
                    let norm = normalize_phrase(item);
                    if norm.len() < 3 || word_count == 0 || word_count > 4 {
                        continue;
                    }
                    let first_norm = norm.split(' ').next().unwrap_or("");
                    if GERUND_SKIP.contains(&first_norm) {
                        continue;
                    }
                    if seen.insert(norm) {
                        out.push(item.to_string());
                    }
                }
            }
        }
    }
    out
}

/// Match a term against a text value with case/hyphen/whitespace normalization
/// and word-boundary safety (plus singularized and compact forms).
pub(crate) fn cell_matches_term(cell: &str, term: &str) -> bool {
    let cell_norm = normalize_phrase(cell);
    let term_norm = normalize_phrase(term);
    if cell_norm.is_empty() || term_norm.len() < 3 {
        return false;
    }
    if phrase_in_words(&cell_norm, &term_norm) {
        return true;
    }
    let cell_sing = singularize_phrase(&cell_norm);
    let term_sing = singularize_phrase(&term_norm);
    if term_sing.len() >= 3 && phrase_in_words(&cell_sing, &term_sing) {
        return true;
    }
    // Compact form handles "K-Pop" vs "KPop", "Warm Up" vs "warmups", "HIIT" vs "Hiit".
    let cell_comp = compact_alnum(cell);
    let term_comp = compact_alnum(term);
    if term_comp.len() >= 4 && cell_comp.contains(&term_comp) {
        return true;
    }
    let term_sing_comp = compact_alnum(&term_sing);
    term_sing_comp.len() >= 4 && cell_comp.contains(&term_sing_comp)
}

fn phrase_in_words(haystack_norm: &str, needle_norm: &str) -> bool {
    if haystack_norm == needle_norm {
        return true;
    }
    if needle_norm.is_empty() || haystack_norm.len() < needle_norm.len() {
        return false;
    }
    let mut from = 0usize;
    while let Some(rel) = haystack_norm[from..].find(needle_norm) {
        let start = from + rel;
        let end = start + needle_norm.len();
        let left_ok = start == 0 || haystack_norm.as_bytes()[start - 1] == b' ';
        let right_ok = end == haystack_norm.len() || haystack_norm.as_bytes()[end] == b' ';
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
        if from >= haystack_norm.len() {
            break;
        }
    }
    false
}

// ---------- Authorized Fetching & Tabular Reassembly ----------

pub(crate) fn fetch_authorized_facts(input: &AggregateInput<'_>) -> Option<(Vec<Fact>, bool)> {
    if input.corpus.is_some() {
        let paged = input
            .store
            .list_active_facts_in_scope_paged(
                input.layer,
                input.corpus,
                None,
                input.as_of,
                input.strict_valid_time,
                MAX_AGG_PAGE_SIZE,
                MAX_AGG_FACTS_TOTAL,
                MAX_AGG_BYTES,
            )
            .ok()?;
        return Some((paged.facts, paged.truncated));
    }

    // No corpus restriction: strictly confine to episode_id(s) present in
    // authorized retrieval candidates so facts never leak across corpora,
    // scanned inside one consistent SQLite read snapshot.
    let mut ep_ids: BTreeSet<i64> = BTreeSet::new();
    for h in input.mem_hits {
        let rtype = h.get("record_type").and_then(Value::as_str).unwrap_or("");
        if rtype == "fact" {
            if let Some(eid) = h.get("episode_id").and_then(Value::as_i64) {
                ep_ids.insert(eid);
            }
        } else if rtype == "episode"
            && let Some(eid) = h.get("id").and_then(Value::as_i64) {
                ep_ids.insert(eid);
            }
    }
    if ep_ids.is_empty() {
        return None;
    }
    let ep_vec: Vec<i64> = ep_ids.into_iter().collect();
    let paged = input
        .store
        .list_active_facts_in_scope_episodes_paged(
            input.layer,
            None,
            &ep_vec,
            input.as_of,
            input.strict_valid_time,
            MAX_AGG_PAGE_SIZE,
            MAX_AGG_FACTS_TOTAL,
            MAX_AGG_BYTES,
        )
        .ok()?;
    Some((paged.facts, paged.truncated))
}

fn detect_tabular_delimiter_in_hits(mem_hits: &[Value]) -> Option<char> {
    let mut counts: HashMap<char, usize> = HashMap::new();
    for h in mem_hits.iter().take(TOP_HITS_TABULAR_PROBE) {
        let rtype = h.get("record_type").and_then(Value::as_str).unwrap_or("");
        if rtype != "fact" && rtype != "episode" {
            continue;
        }
        let excerpt = h.get("excerpt").and_then(Value::as_str).unwrap_or("");
        let (_, body) = strip_chunk_marker(excerpt);
        if let Some(delim) = detect_dominant_delimiter(body) {
            *counts.entry(delim).or_insert(0) += 1;
        }
    }
    // Prefer tab > pipe > comma on tie.
    counts
        .into_iter()
        .max_by_key(|&(d, cnt)| {
            let prio = match d {
                '\t' => 3,
                '|' => 2,
                _ => 1,
            };
            (cnt, prio)
        })
        .map(|(d, _)| d)
}

fn detect_dominant_delimiter(text: &str) -> Option<char> {
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| !l.trim().is_empty())
        .collect();
    if lines.is_empty() {
        return None;
    }
    let mut best: Option<(char, usize, usize)> = None;
    for &delim in &['\t', '|', ','] {
        let mut valid_lines = 0usize;
        let mut col_counts: HashMap<usize, usize> = HashMap::new();
        for l in &lines {
            if delim == '|' && is_markdown_separator_line(l) {
                continue;
            }
            let fields = split_delimited_line(l, delim);
            if fields.len() >= MIN_TABLE_COLS {
                valid_lines += 1;
                *col_counts.entry(fields.len()).or_insert(0) += 1;
            }
        }
        // Require at least 2 multi-column lines (or 1 line if a single-row fact)
        // with majority consistency.
        let modal = col_counts.into_iter().max_by_key(|&(_, c)| c);
        if let Some((ncols, mcnt)) = modal {
            let min_req = if lines.len() == 1 { 1 } else { 2 };
            if valid_lines >= min_req && mcnt * 2 >= valid_lines {
                let prio = match delim {
                    '\t' => 3,
                    '|' => 2,
                    _ => 1,
                };
                let score = (mcnt, ncols, prio);
                if best.is_none_or(|b| (b.1, b.2) < (score.0, score.2) || (b.1 == score.0 && b.2 < score.2)) {
                    // Compare cleanly by (consistent lines, prio).
                    best = Some((delim, mcnt, prio));
                }
            }
        }
    }
    best.map(|(d, _, _)| d)
}

fn is_markdown_separator_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() || !t.contains('-') {
        return false;
    }
    t.chars()
        .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
}

fn split_delimited_line(line: &str, delim: char) -> Vec<String> {
    let trimmed_cr = line.trim_end_matches('\r');
    match delim {
        '\t' => trimmed_cr.split('\t').map(|s| s.trim().to_string()).collect(),
        '|' => {
            let mut s = trimmed_cr.trim();
            if s.starts_with('|') {
                s = &s[1..];
            }
            if s.ends_with('|') {
                s = &s[..s.len() - 1];
            }
            s.split('|').map(|p| p.trim().to_string()).collect()
        }
        ',' => split_csv_line(trimmed_cr),
        _ => vec![trimmed_cr.to_string()],
    }
}

fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' && cur.trim().is_empty() {
            cur.clear();
            in_quotes = true;
        } else if c == ',' {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    out.push(cur.trim().to_string());
    out
}

/// Strip leading `[Chunk k/N] ` marker (case-insensitive) if present.
pub(crate) fn strip_chunk_marker(s: &str) -> (Option<(usize, usize)>, &str) {
    let trimmed_start = s.trim_start();
    if !trimmed_start.starts_with('[') {
        return (None, s);
    }
    let Some(close_idx) = trimmed_start.find(']') else {
        return (None, s);
    };
    let inside = &trimmed_start[1..close_idx];
    let lower = inside.to_ascii_lowercase();
    let Some(rest) = lower.strip_prefix("chunk") else {
        return (None, s);
    };
    let rest = rest.trim();
    let Some((k_str, n_str)) = rest.split_once('/') else {
        return (None, s);
    };
    let Ok(k) = k_str.trim().parse::<usize>() else {
        return (None, s);
    };
    let Ok(n) = n_str.trim().parse::<usize>() else {
        return (None, s);
    };
    if k == 0 || n == 0 || k > n {
        return (None, s);
    }
    let after_raw = &trimmed_start[close_idx + 1..];
    let after = after_raw.strip_prefix(' ').unwrap_or(after_raw);
    (Some((k, n)), after)
}

/// UTF-8 safe exact longest suffix-prefix character overlap in `16..=512` chars.
pub(crate) fn longest_suffix_prefix_overlap_chars(a: &str, b: &str) -> usize {
    let mut a_tail: Vec<char> = a.chars().rev().take(MAX_OVERLAP_CHARS).collect();
    a_tail.reverse();
    let b_head: Vec<char> = b.chars().take(MAX_OVERLAP_CHARS).collect();
    let max_len = a_tail.len().min(b_head.len()).min(MAX_OVERLAP_CHARS);
    if max_len < MIN_OVERLAP_CHARS {
        return 0;
    }
    for len in (MIN_OVERLAP_CHARS..=max_len).rev() {
        if a_tail[a_tail.len() - len..] == b_head[..len] {
            // Return byte length of b's prefix of `len` chars.
            return b_head[..len].iter().map(|c| c.len_utf8()).sum();
        }
    }
    0
}

struct AssembledTable {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
    contributing_facts: Vec<(i64, i64)>, // (fact_id, episode_id)
    warnings: Vec<String>,
    skipped_rows: usize,
    chunk_summary: Option<(usize, usize)>, // (observed, expected) when single chunked episode
}

struct EpisodeTable {
    delim: char,
    modal_cols: usize,
    headers: Option<Vec<String>>,
    data_lines: Vec<Vec<String>>,
    contributing_facts: Vec<(i64, i64)>,
    warnings: Vec<String>,
    chunk_summary: Option<(usize, usize)>,
    is_chunked: bool,
}

struct TableGroup {
    delim: char,
    modal_cols: usize,
    headers: Vec<String>,
    header_norm: Vec<String>,
    header_units: Vec<Option<String>>,
    data_lines: Vec<Vec<String>>,
    contributing_facts: Vec<(i64, i64)>,
    warnings: Vec<String>,
    chunk_summary: Option<(usize, usize)>,
    chunked_ep_count: usize,
}

#[derive(Debug, Clone)]
struct ColProfile {
    non_empty: usize,
    ts_ok: usize,
    num_ok: usize,
    dominant_unit: Option<String>,
}

fn is_header_row(cols: &[String]) -> bool {
    let non_empty: Vec<&str> = cols
        .iter()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .collect();
    if non_empty.len() < MIN_TABLE_COLS {
        return false;
    }
    let text_like = non_empty
        .iter()
        .filter(|s| parse_numeric_cell(s).is_none() && parse_timestamp_cell(s).is_none())
        .count();
    text_like * 10 >= non_empty.len() * 8
}

fn normalized_header_unit(header: &str) -> Option<String> {
    extract_header_unit(header)
        .map(|u| normalize_phrase(&u))
        .filter(|u| !u.is_empty())
}

fn is_exact_header_match(cols: &[String], header_norm: &[String]) -> bool {
    cols.len() == header_norm.len()
        && cols
            .iter()
            .zip(header_norm.iter())
            .all(|(c, hn)| normalize_phrase(c) == *hn)
}

fn compute_col_profiles(
    lines: &[Vec<String>],
    ncols: usize,
    skip_header: Option<&[String]>,
) -> Vec<ColProfile> {
    let mut profiles: Vec<ColProfile> = (0..ncols)
        .map(|_| ColProfile {
            non_empty: 0,
            ts_ok: 0,
            num_ok: 0,
            dominant_unit: None,
        })
        .collect();
    let mut unit_counts: Vec<HashMap<String, usize>> = (0..ncols).map(|_| HashMap::new()).collect();

    for row in lines {
        if row.len() != ncols {
            continue;
        }
        if let Some(hn) = skip_header
            && is_exact_header_match(row, hn) {
                continue;
            }
        for ci in 0..ncols {
            let val = row[ci].trim();
            if val.is_empty() {
                continue;
            }
            profiles[ci].non_empty += 1;
            if parse_timestamp_cell(val).is_some() {
                profiles[ci].ts_ok += 1;
            }
            if let Some((_, u_opt)) = parse_numeric_cell(val) {
                profiles[ci].num_ok += 1;
                if let Some(u) = u_opt {
                    let u_norm = u.to_lowercase();
                    *unit_counts[ci].entry(u_norm).or_insert(0) += 1;
                }
            }
        }
    }

    for ci in 0..ncols {
        if profiles[ci].non_empty > 0 && profiles[ci].num_ok * 10 >= profiles[ci].non_empty * 6 {
            profiles[ci].dominant_unit = unit_counts[ci]
                .iter()
                .max_by_key(|&(_, cnt)| *cnt)
                .map(|(u, _)| u.clone());
        }
    }
    profiles
}

fn headed_group_matches(group: &TableGroup, ep: &EpisodeTable, ep_headers: &[String]) -> bool {
    if group.delim != ep.delim || group.modal_cols != ep.modal_cols {
        return false;
    }
    let ep_header_norm: Vec<String> = ep_headers.iter().map(|h| normalize_phrase(h)).collect();
    let ep_header_units: Vec<Option<String>> = ep_headers
        .iter()
        .map(|h| normalized_header_unit(h))
        .collect();
    if group.header_norm != ep_header_norm || group.header_units != ep_header_units {
        return false;
    }

    // Also require compatible inferred column types and explicit cell units when
    // both episodes contain non-empty data rows for a column.
    let g_prof = compute_col_profiles(&group.data_lines, group.modal_cols, Some(&group.header_norm));
    let e_prof = compute_col_profiles(&ep.data_lines, ep.modal_cols, Some(&ep_header_norm));
    for (gp, ep_p) in g_prof.iter().zip(e_prof.iter()) {
        if gp.non_empty == 0 || ep_p.non_empty == 0 {
            continue;
        }
        let g_ts = gp.ts_ok * 2 >= gp.non_empty;
        let e_ts = ep_p.ts_ok * 2 >= ep_p.non_empty;
        if g_ts != e_ts {
            return false;
        }
        let g_num = !g_ts && gp.num_ok * 10 >= gp.non_empty * 6;
        let e_num = !e_ts && ep_p.num_ok * 10 >= ep_p.non_empty * 6;
        if g_num != e_num && gp.non_empty >= 2 && ep_p.non_empty >= 2 {
            return false;
        }
        if g_num && e_num
            && let (Some(gu), Some(eu)) = (&gp.dominant_unit, &ep_p.dominant_unit)
                && gu != eu {
                    return false;
                }
    }
    true
}

fn headerless_ep_compatible(
    group_profiles: &[ColProfile],
    header_norm: &[String],
    ep: &EpisodeTable,
) -> bool {
    let u_prof = compute_col_profiles(&ep.data_lines, ep.modal_cols, Some(header_norm));
    let mut num_checked = 0usize;
    let mut num_matched = 0usize;

    for (ci, (gp, up)) in group_profiles.iter().zip(u_prof.iter()).enumerate() {
        if gp.non_empty == 0 || up.non_empty == 0 {
            continue;
        }
        let g_ts = gp.ts_ok * 2 >= gp.non_empty;
        if g_ts {
            if ci == 0 && up.ts_ok == 0 {
                return false;
            }
            if up.ts_ok * 2 < up.non_empty {
                return false;
            }
            continue;
        }
        let g_num = gp.num_ok * 10 >= gp.non_empty * 6;
        if g_num {
            if let (Some(gu), Some(uu)) = (&gp.dominant_unit, &up.dominant_unit)
                && gu != uu {
                    return false;
                }
            num_checked += 1;
            if up.num_ok * 10 >= up.non_empty * 6 {
                num_matched += 1;
            }
            continue;
        }
        // Strictly text column in group should not receive pure timestamps.
        if gp.non_empty >= 2 && gp.ts_ok == 0 && up.ts_ok == up.non_empty {
            return false;
        }
    }

    if num_checked == 1 {
        return num_matched == 1;
    }
    if num_checked >= 2 {
        return num_matched * 2 >= num_checked;
    }
    true
}

fn finalize_group_rows(group: &TableGroup) -> (Vec<Vec<String>>, usize) {
    let full_rows: Vec<&Vec<String>> = group
        .data_lines
        .iter()
        .filter(|r| r.len() == group.modal_cols && !is_exact_header_match(r, &group.header_norm))
        .collect();
    let col0_is_ts = !full_rows.is_empty()
        && full_rows
            .iter()
            .filter(|r| parse_timestamp_cell(&r[0]).is_some())
            .count()
            * 2
            >= full_rows.len();

    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut skipped_rows = 0usize;
    for cols in &group.data_lines {
        if cols.len() == group.modal_cols {
            // Skip repeated exact header rows (e.g., multi-episode CSVs).
            if is_exact_header_match(cols, &group.header_norm) {
                continue;
            }
            if col0_is_ts && !cols[0].is_empty() && parse_timestamp_cell(&cols[0]).is_none() {
                skipped_rows += 1;
                continue;
            }
            rows.push(cols.clone());
        } else if cols.len() >= MIN_TABLE_COLS && cols.len() < group.modal_cols {
            // Allow EOF-trimmed trailing empty columns only if col 0 aligns.
            if col0_is_ts && parse_timestamp_cell(&cols[0]).is_none() {
                skipped_rows += 1;
                continue;
            }
            let mut padded = cols.clone();
            padded.resize(group.modal_cols, String::new());
            rows.push(padded);
        } else {
            skipped_rows += 1;
        }
    }
    (rows, skipped_rows)
}

fn is_short_unit_stopword(w: &str) -> bool {
    matches!(
        w,
        "in" | "of" | "to" | "or" | "an" | "at" | "by" | "on" | "is" | "as"
            | "it" | "no" | "if" | "be" | "do" | "up" | "so" | "us" | "we"
            | "he" | "me" | "my" | "id" | "vs"
    )
}

fn score_group_for_query(
    query: &str,
    schema: &[ColInfo],
    cat_val_group_counts: &HashMap<String, usize>,
) -> usize {
    let q_norm = normalize_phrase(query);
    let q_raw_words = split_words_lower(query);
    let q_all_words: HashSet<String> = q_raw_words
        .iter()
        .flat_map(|w| [singularize_word(w), w.clone()])
        .collect();
    let q_words: HashSet<String> = q_raw_words
        .iter()
        .filter(|w| w.len() >= 3 && !is_generic_stopword(w))
        .flat_map(|w| [singularize_word(w), w.clone()])
        .collect();

    let mut score = 0usize;
    for col in schema {
        let h_norm = normalize_phrase(&col.name);
        let hdr_unit_raw = extract_header_unit(&col.name);
        if h_norm.len() >= 3
            && (h_norm.contains(' ') || hdr_unit_raw.is_some())
            && phrase_in_words(&q_norm, &h_norm)
        {
            score += 4;
        }

        let mut unit_canon: HashSet<String> = HashSet::new();
        if let Some(u) = hdr_unit_raw {
            for w in split_words_lower(&u) {
                let cw = singularize_word(&w);
                if cw.len() >= 2 && !is_short_unit_stopword(&cw) && !is_generic_stopword(&cw)
                    && unit_canon.insert(cw.clone())
                        && (q_all_words.contains(&cw) || q_all_words.contains(&w))
                    {
                        score += 3;
                    }
            }
        }

        let mut hdr_canon: HashSet<String> = HashSet::new();
        for w in split_words_lower(&col.name) {
            let cw = singularize_word(&w);
            if cw.len() >= 3
                && !is_generic_stopword(&cw)
                && !unit_canon.contains(&cw)
                && hdr_canon.insert(cw.clone())
                && (q_words.contains(&cw) || q_words.contains(&w))
            {
                score += 2;
            }
        }

        if matches!(col.kind, ColKind::Categorical)
            && !col.distinct_non_empty.is_empty()
            && col.distinct_non_empty.len() <= MAX_CAT_CARDINALITY
        {
            let mut matched_vals: HashSet<String> = HashSet::new();
            for val in &col.distinct_non_empty {
                let vn = normalize_phrase(val);
                if vn.len() >= 3
                    && !is_generic_stopword(&vn)
                    && cat_val_group_counts.get(&vn).copied().unwrap_or(0) == 1
                    && phrase_in_words(&q_norm, &vn)
                    && matched_vals.insert(vn)
                {
                    score += 1;
                }
            }
        }
    }
    score
}

fn assemble_table(facts: &[Fact], delim: char, query: &str) -> Option<AssembledTable> {
    // Group facts by episode_id preserving order.
    let mut by_ep: BTreeMap<i64, Vec<&Fact>> = BTreeMap::new();
    for f in facts {
        by_ep.entry(f.episode_id).or_default().push(f);
    }

    let mut headed_eps: Vec<EpisodeTable> = Vec::new();
    let mut headerless_eps: Vec<EpisodeTable> = Vec::new();

    for (ep_id, ep_facts) in by_ep {
        // Check if this episode has lines matching `delim` with >= MIN_TABLE_COLS.
        let ep_tabular = ep_facts.iter().any(|f| {
            let (_, body) = strip_chunk_marker(&f.statement);
            body.lines().any(|l| {
                !(delim == '|' && is_markdown_separator_line(l))
                    && split_delimited_line(l, delim).len() >= MIN_TABLE_COLS
            })
        });
        if !ep_tabular {
            continue;
        }

        #[allow(clippy::type_complexity)]
        let mut parsed: Vec<(Option<(usize, usize)>, &Fact, &str)> = ep_facts
            .iter()
            .map(|&f| {
                let (cm, body) = strip_chunk_marker(&f.statement);
                (cm, f, body)
            })
            .collect();

        let has_chunks = parsed.iter().any(|(cm, _, _)| cm.is_some());
        let mut ep_warnings: Vec<String> = Vec::new();
        let mut ep_chunk_summary: Option<(usize, usize)> = None;
        if has_chunks {
            parsed.sort_by_key(|(cm, f, _)| {
                let ord = cm.map(|(k, _)| (0u8, k)).unwrap_or((1u8, 0usize));
                (ord, f.id)
            });

            let expected = parsed
                .iter()
                .filter_map(|(cm, _, _)| cm.map(|(_, n)| n))
                .max()
                .unwrap_or(0);
            let observed_set: BTreeSet<usize> = parsed
                .iter()
                .filter_map(|(cm, _, _)| cm.map(|(k, _)| k))
                .collect();
            if expected > 0 {
                ep_chunk_summary = Some((observed_set.len(), expected));
                if observed_set.len() < expected {
                    let missing: Vec<usize> = (1..=expected)
                        .filter(|k| !observed_set.contains(k))
                        .collect();
                    let miss_str = compact_missing_list(&missing);
                    ep_warnings.push(format!(
                        "Partial series for episode {ep_id}: {}/{expected} chunks observed (missing: {miss_str}); aggregates reflect observed rows only.",
                        observed_set.len()
                    ));
                }
            }
        } else {
            parsed.sort_by_key(|(_, f, _)| f.id);
        }

        let mut ep_buf = String::new();
        let mut ep_contributing: Vec<(i64, i64)> = Vec::new();
        let mut prev_chunk: Option<(usize, usize)> = None;
        for (cm, f, body) in parsed {
            ep_contributing.push((f.id, f.episode_id));
            if ep_buf.is_empty() {
                ep_buf.push_str(body);
            } else if let (Some((pk, pn)), Some((ck, cn))) = (prev_chunk, cm) {
                if ck == pk + 1 && cn == pn {
                    // Consecutive overlapping chunks with no gap: stitch exact overlap.
                    let ov_bytes = longest_suffix_prefix_overlap_chars(&ep_buf, body);
                    if ov_bytes > 0 {
                        ep_buf.push_str(&body[ov_bytes..]);
                    } else {
                        if !ep_buf.ends_with('\n') {
                            ep_buf.push('\n');
                        }
                        ep_buf.push_str(body);
                    }
                } else {
                    // Chunk gap or mismatched N: do NOT overlap-stitch across gap.
                    if !ep_buf.ends_with('\n') {
                        ep_buf.push('\n');
                    }
                    ep_buf.push_str(body);
                }
            } else {
                // Non-chunked independent facts: always preserve every distinct row.
                if !ep_buf.ends_with('\n') {
                    ep_buf.push('\n');
                }
                ep_buf.push_str(body);
            }
            prev_chunk = cm;
        }

        let ep_delim = detect_dominant_delimiter(&ep_buf).unwrap_or(delim);
        if ep_delim != delim {
            continue;
        }

        let ep_raw_lines: Vec<&str> = ep_buf
            .lines()
            .map(|l| l.trim_end_matches('\r'))
            .filter(|l| !l.trim().is_empty())
            .filter(|l| !(ep_delim == '|' && is_markdown_separator_line(l)))
            .collect();
        if ep_raw_lines.is_empty() {
            continue;
        }

        let parsed_lines: Vec<Vec<String>> = ep_raw_lines
            .iter()
            .map(|l| split_delimited_line(l, ep_delim))
            .collect();
        let mut col_hist: HashMap<usize, usize> = HashMap::new();
        for cols in &parsed_lines {
            if cols.len() >= MIN_TABLE_COLS {
                *col_hist.entry(cols.len()).or_insert(0) += 1;
            }
        }
        let Some(modal_cols) = col_hist
            .into_iter()
            .max_by_key(|&(n, cnt)| (cnt, n))
            .map(|(n, _)| n)
        else {
            continue;
        };
        if modal_cols < MIN_TABLE_COLS {
            continue;
        }

        // Inspect only the first full-width line (allowing short preamble lines)
        // so headerless data episodes are never misread by scanning past row 0.
        let first_full = parsed_lines
            .iter()
            .enumerate()
            .take(10)
            .find(|(_, cols)| cols.len() == modal_cols);
        let (headers, data_lines) = match first_full {
            Some((idx, cols)) if is_header_row(cols) => (
                Some(cols.clone()),
                parsed_lines.into_iter().skip(idx + 1).collect(),
            ),
            _ => (None, parsed_lines),
        };

        let ep_table = EpisodeTable {
            delim: ep_delim,
            modal_cols,
            headers,
            data_lines,
            contributing_facts: ep_contributing,
            warnings: ep_warnings,
            chunk_summary: ep_chunk_summary,
            is_chunked: has_chunks,
        };
        if ep_table.headers.is_some() {
            headed_eps.push(ep_table);
        } else {
            headerless_eps.push(ep_table);
        }
    }

    if headed_eps.is_empty() {
        return None;
    }

    // Group headed episodes strictly by matching normalized headers, units,
    // delimiter, width, and compatible inferred column meanings.
    let mut groups: Vec<TableGroup> = Vec::new();
    for ep in headed_eps {
        let ep_headers = ep.headers.clone().unwrap();
        if let Some(g) = groups.iter_mut().find(|g| headed_group_matches(g, &ep, &ep_headers)) {
            g.data_lines.extend(ep.data_lines);
            g.contributing_facts.extend(ep.contributing_facts);
            g.warnings.extend(ep.warnings);
            if ep.is_chunked {
                g.chunked_ep_count += 1;
                if g.chunked_ep_count == 1 {
                    g.chunk_summary = ep.chunk_summary;
                } else {
                    g.chunk_summary = None;
                }
            }
        } else {
            let header_norm: Vec<String> = ep_headers.iter().map(|h| normalize_phrase(h)).collect();
            let header_units: Vec<Option<String>> = ep_headers
                .iter()
                .map(|h| normalized_header_unit(h))
                .collect();
            let chunked_ep_count = usize::from(ep.is_chunked);
            groups.push(TableGroup {
                delim: ep.delim,
                modal_cols: ep.modal_cols,
                headers: ep_headers,
                header_norm,
                header_units,
                data_lines: ep.data_lines,
                contributing_facts: ep.contributing_facts,
                warnings: ep.warnings,
                chunk_summary: if chunked_ep_count == 1 {
                    ep.chunk_summary
                } else {
                    None
                },
                chunked_ep_count,
            });
        }
    }

    // Snapshot headed column profiles before attaching headerless episodes so
    // attachment is independent of episode ordering.
    let headed_profiles: Vec<Vec<ColProfile>> = groups
        .iter()
        .map(|g| compute_col_profiles(&g.data_lines, g.modal_cols, Some(&g.header_norm)))
        .collect();

    // Attach headerless episodes ONLY when there is a unique headed group with
    // matching delimiter and column width AND compatible column signatures.
    for ep in headerless_eps {
        let same_width: Vec<usize> = groups
            .iter()
            .enumerate()
            .filter_map(|(gi, g)| {
                (g.delim == ep.delim && g.modal_cols == ep.modal_cols).then_some(gi)
            })
            .collect();
        if same_width.len() != 1 {
            // 0 matching groups or >= 2 incompatible headed groups share this
            // width: treat as ambiguous and do not attach to either group.
            continue;
        }
        let gi = same_width[0];
        if headerless_ep_compatible(&headed_profiles[gi], &groups[gi].header_norm, &ep) {
            let g = &mut groups[gi];
            g.data_lines.extend(ep.data_lines);
            g.contributing_facts.extend(ep.contributing_facts);
            g.warnings.extend(ep.warnings);
            if ep.is_chunked {
                g.chunked_ep_count += 1;
                if g.chunked_ep_count == 1 {
                    g.chunk_summary = ep.chunk_summary;
                } else {
                    g.chunk_summary = None;
                }
            }
        }
    }

    // Select table group: single group keeps existing single-table behavior;
    // multiple incompatible groups require a unique highest query score.
    let finalized: Vec<(Vec<Vec<String>>, usize)> =
        groups.iter().map(finalize_group_rows).collect();

    let chosen_idx = if groups.len() == 1 {
        0
    } else {
        let schemas: Vec<Vec<ColInfo>> = groups
            .iter()
            .zip(finalized.iter())
            .map(|(g, (rows, _))| infer_schema(&g.headers, rows))
            .collect();

        // Count how many groups contain each categorical value so shared values
        // like "ok" never create false disambiguation credit.
        let mut cat_val_group_counts: HashMap<String, usize> = HashMap::new();
        for schema in &schemas {
            let mut seen_in_group: HashSet<String> = HashSet::new();
            for col in schema {
                if matches!(col.kind, ColKind::Categorical)
                    && col.distinct_non_empty.len() <= MAX_CAT_CARDINALITY
                {
                    for val in &col.distinct_non_empty {
                        let vn = normalize_phrase(val);
                        if vn.len() >= 3 && seen_in_group.insert(vn.clone()) {
                            *cat_val_group_counts.entry(vn).or_insert(0) += 1;
                        }
                    }
                }
            }
        }

        let scores: Vec<usize> = schemas
            .iter()
            .map(|s| score_group_for_query(query, s, &cat_val_group_counts))
            .collect();
        let best_score = scores.iter().copied().max().unwrap_or(0);
        if best_score == 0 {
            return None;
        }
        let winners: Vec<usize> = scores
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (s == best_score).then_some(i))
            .collect();
        if winners.len() != 1 {
            // Ambiguous tie across incompatible tables: fail closed.
            return None;
        }
        winners[0]
    };

    let (rows, skipped_rows) = finalized[chosen_idx].clone();
    if rows.is_empty() {
        return None;
    }
    let chosen = groups.swap_remove(chosen_idx);

    Some(AssembledTable {
        headers: chosen.headers,
        rows,
        contributing_facts: chosen.contributing_facts,
        warnings: chosen.warnings,
        skipped_rows,
        chunk_summary: chosen.chunk_summary,
    })
}

fn compact_missing_list(missing: &[usize]) -> String {
    if missing.is_empty() {
        return String::new();
    }
    let mut parts = Vec::new();
    let mut start = missing[0];
    let mut end = missing[0];
    for &x in &missing[1..] {
        if x == end + 1 {
            end = x;
        } else {
            parts.push(if start == end {
                format!("{start}")
            } else {
                format!("{start}-{end}")
            });
            start = x;
            end = x;
        }
    }
    parts.push(if start == end {
        format!("{start}")
    } else {
        format!("{start}-{end}")
    });
    if parts.len() > 6 {
        format!("{} ({} total)", parts[..6].join(", "), missing.len())
    } else {
        parts.join(", ")
    }
}

// ---------- Schema Inference ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColKind {
    Timestamp,
    Numeric,
    Categorical,
}

#[derive(Debug, Clone)]
struct ColInfo {
    name: String,
    kind: ColKind,
    unit: Option<String>,
    header_tokens: HashSet<String>,
    unit_tokens: HashSet<String>,
    distinct_non_empty: Vec<String>,
}

fn infer_schema(headers: &[String], rows: &[Vec<String>]) -> Vec<ColInfo> {
    let ncols = headers.len();
    let mut out = Vec::with_capacity(ncols);
    for (col_idx, header) in headers.iter().enumerate() {
        let name = header.trim().to_string();
        let non_empty: Vec<&str> = rows
            .iter()
            .filter_map(|r| {
                let s = r.get(col_idx)?.trim();
                (!s.is_empty()).then_some(s)
            })
            .collect();

        let mut ts_ok = 0usize;
        let mut num_ok = 0usize;
        let mut cell_units: HashMap<String, usize> = HashMap::new();
        for &val in &non_empty {
            if parse_timestamp_cell(val).is_some() {
                ts_ok += 1;
            }
            if let Some((_, u_opt)) = parse_numeric_cell(val) {
                num_ok += 1;
                if let Some(u) = u_opt {
                    *cell_units.entry(u).or_insert(0) += 1;
                }
            }
        }

        let kind = if !non_empty.is_empty() && ts_ok * 2 >= non_empty.len() {
            ColKind::Timestamp
        } else if !non_empty.is_empty() && num_ok * 10 >= non_empty.len() * 6 {
            ColKind::Numeric
        } else {
            ColKind::Categorical
        };

        let header_unit = extract_header_unit(&name);
        let unit = if matches!(kind, ColKind::Numeric) {
            header_unit.clone().or_else(|| {
                cell_units
                    .into_iter()
                    .max_by_key(|&(_, c)| c)
                    .map(|(u, _)| u)
            })
        } else {
            None
        };

        let mut header_tokens: HashSet<String> = HashSet::new();
        for w in split_words_lower(&name) {
            header_tokens.insert(singularize_word(&w));
            if w.len() >= 4 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
                header_tokens.insert(w[..w.len() - 1].to_string());
            }
            header_tokens.insert(w);
        }
        let mut unit_tokens: HashSet<String> = HashSet::new();
        if let Some(ref u) = unit {
            for w in split_words_lower(u) {
                unit_tokens.insert(singularize_word(&w));
                unit_tokens.insert(w);
            }
        }

        let mut seen_vals: HashSet<String> = HashSet::new();
        let mut distinct_non_empty: Vec<String> = Vec::new();
        for &val in &non_empty {
            let key = normalize_phrase(val);
            if !key.is_empty() && seen_vals.insert(key) {
                distinct_non_empty.push(val.to_string());
                if distinct_non_empty.len() > MAX_CAT_CARDINALITY + 5 {
                    break;
                }
            }
        }

        out.push(ColInfo {
            name,
            kind,
            unit,
            header_tokens,
            unit_tokens,
            distinct_non_empty,
        });
    }
    out
}

fn extract_header_unit(header: &str) -> Option<String> {
    let start = header.rfind('(')?;
    let end = header[start..].find(')')? + start;
    let inside = header[start + 1..end].trim();
    if inside.is_empty() || inside.len() > 16 {
        return None;
    }
    Some(inside.to_string())
}

fn col_label(col: &ColInfo) -> String {
    match &col.unit {
        Some(u) if !col.name.contains(u.as_str()) => format!("{} ({u})", col.name),
        _ => col.name.clone(),
    }
}

/// Returns true for intensive, per-record average, rate, power, or percentage columns
/// (such as `Avg. Watts`, `Avg. Resistance (%)`, `Avg. Cadence`, `Mean Speed`) whose
/// cross-record arithmetic sum is physically or statistically invalid.
fn is_non_additive_metric_col(col: &ColInfo) -> bool {
    let base_words = header_base_words(&col.name);
    if base_words.first().is_some_and(|w| {
        matches!(
            w.as_str(),
            "avg" | "average" | "mean" | "median" | "pct" | "percent" | "percentage"
        )
    }) {
        return true;
    }
    if base_words.iter().any(|w| {
        matches!(
            w.as_str(),
            "watt" | "watts" | "cadence" | "resistance" | "bpm" | "rpm" | "heartrate" | "percentage"
        )
    }) && !base_words.iter().any(|w| matches!(w.as_str(), "total" | "sum" | "cumulative"))
    {
        return true;
    }
    if let Some(ref u) = col.unit {
        let ul = u.trim().to_ascii_lowercase();
        if matches!(
            ul.as_str(),
            "%" | "w" | "watt" | "watts" | "bpm" | "rpm" | "mph" | "kph" | "km/h"
        ) {
            return true;
        }
    }
    false
}

/// Parse a numeric cell, extracting optional currency prefix or unit suffix.
fn parse_numeric_cell(raw: &str) -> Option<(f64, Option<String>)> {
    let mut s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut unit: Option<String> = None;

    // Optional leading sign + currency symbol.
    let mut neg = false;
    if let Some(rest) = s.strip_prefix('-') {
        neg = true;
        s = rest.trim_start();
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest.trim_start();
    }
    for sym in ['$', '\u{20ac}', '\u{00a3}', '\u{00a5}'] {
        if let Some(rest) = s.strip_prefix(sym) {
            unit = Some(sym.to_string());
            s = rest.trim_start();
            break;
        }
    }

    // Separate numeric prefix from trailing unit suffix.
    let mut split_at = 0usize;
    let mut saw_digit = false;
    let mut saw_dot = false;
    for (idx, c) in s.char_indices() {
        if c.is_ascii_digit() {
            saw_digit = true;
            split_at = idx + c.len_utf8();
        } else if c == '.' && !saw_dot {
            saw_dot = true;
            split_at = idx + c.len_utf8();
        } else if c == ',' && saw_digit && !saw_dot {
            split_at = idx + c.len_utf8();
        } else {
            break;
        }
    }
    if !saw_digit {
        return None;
    }
    let num_part = s[..split_at].replace(',', "");
    let rest = s[split_at..].trim();
    if !rest.is_empty() {
        // Accept % or short ASCII unit suffixes (e.g., W, kcal, kg, mi, km, hrs, ms, bpm).
        if rest == "%" {
            unit = Some("%".to_string());
        } else if rest.len() <= 8
            && rest.chars().all(|c| c.is_ascii_alphabetic() || c == '/' || c == '%')
        {
            unit = Some(rest.to_string());
        } else {
            return None;
        }
    }
    let mut val: f64 = num_part.parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    if neg {
        val = -val;
    }
    Some((val, unit))
}

// ---------- Timestamp & Timezone Parsing ----------

#[derive(Debug, Clone)]
struct ParsedTimestamp {
    dt: NaiveDateTime,
    tz_offset_mins: Option<i32>,
}


/// Parse `D Mon YYYY` or `DD Mon YYYY` (with 3-letter English month abbreviation).
fn parse_dmy_short_month(s: &str) -> Option<(NaiveDate, &str)> {
    let sp1 = s.find(' ')?;
    if sp1 == 0 || sp1 > 2 || !s[..sp1].bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let d: u32 = s[..sp1].parse().ok()?;
    let after_d = s[sp1 + 1..].trim_start();
    if after_d.len() < 8 {
        return None;
    }
    let mon_s = after_d.get(0..3)?.to_ascii_lowercase();
    let m = match mon_s.as_str() {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "may" => 5,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    };
    let after_m = after_d.get(3..)?;
    let rest_m = after_m.strip_prefix(' ')?.trim_start();
    if rest_m.len() < 4 || !rest_m.as_bytes()[0..4].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let y: i32 = rest_m[0..4].parse().ok()?;
    Some((NaiveDate::from_ymd_opt(y, m, d)?, &rest_m[4..]))
}

/// Parse date + optional HH:MM(:SS) and standard timezone abbreviation/offset.
fn parse_timestamp_cell(raw: &str) -> Option<ParsedTimestamp> {
    let s = raw.trim();
    if s.len() < 10 {
        return None;
    }
    let bytes = s.as_bytes();
    let (date, rest_after_date) = if bytes.len() >= 10
        && bytes[0..4].iter().all(u8::is_ascii_digit)
        && (bytes[4] == b'-' || bytes[4] == b'/')
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && (bytes[7] == b'-' || bytes[7] == b'/')
        && bytes[8..10].iter().all(u8::is_ascii_digit)
    {
        let y: i32 = s[0..4].parse().ok()?;
        let m: u32 = s[5..7].parse().ok()?;
        let d: u32 = s[8..10].parse().ok()?;
        (NaiveDate::from_ymd_opt(y, m, d)?, &s[10..])
    } else if bytes.len() >= 10
        && bytes[0..2].iter().all(u8::is_ascii_digit)
        && bytes[2] == b'/'
        && bytes[3..5].iter().all(u8::is_ascii_digit)
        && bytes[5] == b'/'
        && bytes[6..10].iter().all(u8::is_ascii_digit)
    {
        let m: u32 = s[0..2].parse().ok()?;
        let d: u32 = s[3..5].parse().ok()?;
        let y: i32 = s[6..10].parse().ok()?;
        (NaiveDate::from_ymd_opt(y, m, d)?, &s[10..])
    } else { parse_dmy_short_month(s)? };

    let mut r = rest_after_date.trim_start();
    if let Some(stripped) = r.strip_prefix(',') {
        r = stripped.trim_start();
    }
    if let Some(stripped) = r.strip_prefix('T') {
        r = stripped;
    }
    let (time, tz_raw) = if r.len() >= 5
        && r.as_bytes()[0..2].iter().all(u8::is_ascii_digit)
        && r.as_bytes()[2] == b':'
        && r.as_bytes()[3..5].iter().all(u8::is_ascii_digit)
    {
        let hh: u32 = r[0..2].parse().ok()?;
        let mm: u32 = r[3..5].parse().ok()?;
        let mut after_t = &r[5..];
        let mut ss = 0u32;
        if after_t.len() >= 3
            && after_t.as_bytes()[0] == b':'
            && after_t.as_bytes()[1..3].iter().all(u8::is_ascii_digit)
        {
            ss = after_t[1..3].parse().ok()?;
            after_t = &after_t[3..];
        }
        (NaiveTime::from_hms_opt(hh, mm, ss)?, after_t.trim())
    } else {
        (NaiveTime::from_hms_opt(0, 0, 0)?, "")
    };

    let tz_offset_mins = if tz_raw.is_empty() {
        None
    } else {
        let cleaned = tz_raw
            .trim()
            .trim_start_matches('(')
            .trim_end_matches(')')
            .trim();
        parse_tz_offset_minutes(cleaned)
    };

    Some(ParsedTimestamp {
        dt: NaiveDateTime::new(date, time),
        tz_offset_mins,
    })
}

fn parse_tz_offset_minutes(token: &str) -> Option<i32> {
    let t = token.trim().to_ascii_uppercase();
    if t.is_empty() {
        return None;
    }
    let named = match t.as_str() {
        "HST" | "HAST" => Some(-600),
        "HADT" => Some(-540),
        "AKST" => Some(-540),
        "AKDT" => Some(-480),
        "PST" => Some(-480),
        "PDT" => Some(-420),
        "MST" => Some(-420),
        "MDT" => Some(-360),
        "CST" => Some(-360),
        "CDT" => Some(-300),
        "EST" => Some(-300),
        "EDT" => Some(-240),
        "AST" => Some(-240),
        "ADT" => Some(-180),
        "UTC" | "GMT" | "Z" | "WET" => Some(0),
        "WEST" | "CET" => Some(60),
        "CEST" | "EET" => Some(120),
        "EEST" => Some(180),
        "IST" => Some(330),
        "JST" | "KST" => Some(540),
        "AEST" => Some(600),
        "AEDT" => Some(660),
        "NZST" => Some(720),
        "NZDT" => Some(780),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    // Numeric offsets: "-10", "+05:30", "UTC-5", "GMT+2".
    let s = t
        .strip_prefix("UTC")
        .or_else(|| t.strip_prefix("GMT"))
        .unwrap_or(&t)
        .trim();
    if s.is_empty() {
        return Some(0);
    }
    let sign = if s.starts_with('-') {
        -1i32
    } else if s.starts_with('+') {
        1i32
    } else {
        return None;
    };
    let mag = &s[1..];
    if let Some((hh_s, mm_s)) = mag.split_once(':') {
        let hh: i32 = hh_s.parse().ok()?;
        let mm: i32 = mm_s.parse().ok()?;
        if (0..=14).contains(&hh) && (0..=59).contains(&mm) {
            return Some(sign * (hh * 60 + mm));
        }
        return None;
    }
    let hh: i32 = mag.parse().ok()?;
    if (0..=14).contains(&hh) {
        Some(sign * hh * 60)
    } else {
        None
    }
}

fn detect_target_timezone(query: &str) -> Option<(String, i32)> {
    let lower = query.to_ascii_lowercase();
    for marker in ["in ", "timezone ", "tz "] {
        let mut from = 0usize;
        while let Some(rel) = lower[from..].find(marker) {
            let pos = from + rel;
            from = pos + marker.len();
            if pos > 0 && lower.as_bytes()[pos - 1].is_ascii_alphanumeric() {
                continue;
            }
            let after = query[pos + marker.len()..].trim_start();
            let raw_tok = after
                .split(|c: char| c.is_whitespace() || matches!(c, '.' | ',' | ';' | '?' | '!'))
                .next()
                .unwrap_or("");
            let cleaned = raw_tok.trim_matches(|c: char| matches!(c, '(' | ')' | '"' | '\''));
            if let Some(off) = parse_tz_offset_minutes(cleaned) {
                return Some((cleaned.to_ascii_uppercase(), off));
            }
        }
    }
    None
}

// ---------- Relevance, Scoping, Filtering ----------

fn query_connects_to_table(
    query: &str,
    intent: &QueryIntent,
    schema: &[ColInfo],
    rows: &[Vec<String>],
) -> bool {
    let q_words: HashSet<String> = split_words_lower(query)
        .into_iter()
        .filter(|w| w.len() >= 3 && !is_generic_stopword(w))
        .flat_map(|w| [singularize_word(&w), w])
        .collect();

    let header_hit = schema.iter().any(|c| {
        matches!(c.kind, ColKind::Numeric | ColKind::Timestamp)
            && (c.header_tokens
                .iter()
                .any(|t| t.len() >= 3 && !is_generic_stopword(t) && q_words.contains(t))
                || c.unit_tokens
                    .iter()
                    .any(|t| t.len() >= 3 && !is_generic_stopword(t) && q_words.contains(t)))
    });
    if header_hit {
        return true;
    }

    if !intent.quoted_groups.is_empty() {
        for g in &intent.quoted_groups {
            for t in &g.terms {
                let any = rows.iter().any(|r| {
                    schema
                        .iter()
                        .enumerate()
                        .any(|(ci, col)| matches!(col.kind, ColKind::Categorical) && cell_matches_term(&r[ci], t))
                });
                if any {
                    return true;
                }
            }
        }
    }
    false
}

pub(crate) fn is_generic_stopword(w: &str) -> bool {
    matches!(
        w,
        "the" | "and" | "for" | "not" | "all" | "any" | "yes" | "no" | "per" | "avg"
            | "average" | "mean" | "sum" | "total" | "totals" | "max" | "min" | "mid"
            | "high" | "low" | "new" | "old" | "top" | "end" | "one" | "two" | "day"
            | "days" | "off" | "out" | "via" | "run" | "was" | "were" | "are" | "has"
            | "have" | "had" | "can" | "will" | "with" | "from" | "into" | "that"
            | "this" | "what" | "which" | "where" | "when" | "who" | "how" | "many"
            | "more" | "less" | "most" | "best" | "only" | "some" | "over" | "under"
            | "during" | "between" | "compare" | "analyze" | "data" | "history"
            | "name" | "type" | "value" | "count" | "number" | "time" | "date"
    )
}

struct ScopeFilter {
    col_idx: usize,
    col_name: String,
    value: String,
    before_rows: usize,
    matched_rows: usize,
}

fn apply_categorical_scope(
    query: &str,
    intent: &QueryIntent,
    schema: &[ColInfo],
    rows: &[Vec<String>],
) -> (Vec<usize>, Vec<ScopeFilter>) {
    // Strip quoted slash-groups and exclusion clauses so comparison/exclusion
    // terms never trigger single-value scope filtering.
    let mut cleaned = query.to_string();
    for g in &intent.quoted_groups {
        cleaned = cleaned.replace(&g.raw_span, " ");
    }
    let excl_terms = extract_exclusion_terms(query);
    for et in &excl_terms {
        let lower_cl = cleaned.to_ascii_lowercase();
        let lower_et = et.to_ascii_lowercase();
        if let Some(p) = lower_cl.find(&lower_et) {
            cleaned.replace_range(p..p + lower_et.len(), " ");
        }
    }
    let cleaned_norm = normalize_phrase(&cleaned);
    let full_norm = normalize_phrase(query);

    let mut group_terms_norm: Vec<String> = Vec::new();
    for g in &intent.quoted_groups {
        for t in &g.terms {
            group_terms_norm.push(normalize_phrase(t));
            if let Some(pref) = strip_trailing_word(t) {
                group_terms_norm.push(normalize_phrase(&pref));
            }
        }
    }

    let mut indices: Vec<usize> = (0..rows.len()).collect();
    let mut filters: Vec<ScopeFilter> = Vec::new();

    for (col_idx, col) in schema.iter().enumerate() {
        if !matches!(col.kind, ColKind::Categorical) {
            continue;
        }
        let n_dist = col.distinct_non_empty.len();
        if !(MIN_CAT_CARDINALITY..=MAX_CAT_CARDINALITY).contains(&n_dist) {
            continue;
        }

        // Skip any column whose distinct values overlap with a quoted comparison group.
        let overlaps_group = !group_terms_norm.is_empty()
            && col.distinct_non_empty.iter().any(|val| {
                group_terms_norm
                    .iter()
                    .any(|gt| gt.len() >= 3 && cell_matches_term(val, gt))
            });
        if overlaps_group {
            continue;
        }

        // Check how many distinct values appear anywhere in the full query vs cleaned query.
        let mut hits_full = 0usize;
        let mut hits_cleaned: Vec<&str> = Vec::new();
        for val in &col.distinct_non_empty {
            let vn = normalize_phrase(val);
            if vn.len() < 3 || is_generic_stopword(&vn) {
                continue;
            }
            if phrase_in_words(&full_norm, &vn) {
                hits_full += 1;
            }
            if phrase_in_words(&cleaned_norm, &vn) {
                hits_cleaned.push(val.as_str());
            }
        }

        // Scope ONLY when exactly ONE distinct value appears in the cleaned query
        // AND no other value of the same column appears anywhere in the full query.
        if hits_cleaned.len() == 1 && hits_full == 1 {
            let target_val = hits_cleaned[0];
            let target_norm = normalize_phrase(target_val);
            let before = indices.len();
            let filtered: Vec<usize> = indices
                .iter()
                .copied()
                .filter(|&ri| normalize_phrase(&rows[ri][col_idx]) == target_norm)
                .collect();
            // Require at least 2 rows and genuine narrowing (strictly < before).
            if filtered.len() >= 2 && filtered.len() < before {
                filters.push(ScopeFilter {
                    col_idx,
                    col_name: col.name.clone(),
                    value: target_val.to_string(),
                    before_rows: before,
                    matched_rows: filtered.len(),
                });
                indices = filtered;
            }
        }
    }

    (indices, filters)
}

#[allow(clippy::type_complexity)]
fn apply_row_exclusions(
    indices: &[usize],
    excl_terms: &[String],
    schema: &[ColInfo],
    rows: &[Vec<String>],
) -> (Vec<usize>, Option<(Vec<String>, usize, usize)>) {
    if excl_terms.is_empty() {
        return (indices.to_vec(), None);
    }
    let cat_cols: Vec<usize> = schema
        .iter()
        .enumerate()
        .filter_map(|(i, c)| matches!(c.kind, ColKind::Categorical).then_some(i))
        .collect();
    if cat_cols.is_empty() {
        return (indices.to_vec(), None);
    }

    let mut used_terms: Vec<String> = Vec::new();
    let mut kept: Vec<usize> = Vec::with_capacity(indices.len());
    let mut matched_term_flags = vec![false; excl_terms.len()];

    for &ri in indices {
        let mut drop_row = false;
        for (ti, term) in excl_terms.iter().enumerate() {
            if cat_cols.iter().any(|&ci| cell_matches_term(&rows[ri][ci], term)) {
                drop_row = true;
                matched_term_flags[ti] = true;
            }
        }
        if !drop_row {
            kept.push(ri);
        }
    }

    let removed = indices.len().saturating_sub(kept.len());
    if removed == 0 {
        return (indices.to_vec(), None);
    }
    for (ti, matched) in matched_term_flags.into_iter().enumerate() {
        if matched {
            used_terms.push(excl_terms[ti].clone());
        }
    }
    let after = kept.len();
    (kept, Some((used_terms, removed, after)))
}

// ---------- Grouping, Ratios & Statistics ----------

struct GroupStat {
    label: String,
    display_terms: String,
    indices: Vec<usize>,
    metric_stats: Vec<(usize, usize, f64, f64)>, // (col_idx, valid_n, mean, sum)
}

struct GroupComparison {
    groups: Vec<GroupStat>,
    overlap_count: usize,
    unclassified_count: usize,
}

fn strip_trailing_word(term: &str) -> Option<String> {
    let words: Vec<&str> = term.split_whitespace().collect();
    if words.len() < 2 {
        return None;
    }
    let prefix = words[..words.len() - 1].join(" ");
    (prefix.chars().filter(|c| c.is_alphanumeric()).count() >= 3).then_some(prefix)
}

fn compute_group_stats(
    intent: &QueryIntent,
    schema: &[ColInfo],
    rows: &[Vec<String>],
    scoped_indices: &[usize],
    numeric_cols: &[usize],
    query: &str,
) -> Option<GroupComparison> {
    if intent.quoted_groups.is_empty() {
        return None;
    }
    let cat_cols: Vec<usize> = schema
        .iter()
        .enumerate()
        .filter_map(|(i, c)| matches!(c.kind, ColKind::Categorical).then_some(i))
        .collect();
    if cat_cols.is_empty() {
        return None;
    }

    let rel_cols = select_relevant_numeric_cols(query, schema, numeric_cols, 3);
    let mut groups: Vec<GroupStat> = Vec::new();
    let mut memberships: Vec<HashSet<usize>> = Vec::new();

    for (gi, qg) in intent.quoted_groups.iter().take(4).enumerate() {
        let mut effective_terms: Vec<String> = Vec::new();
        let mut matched_set: HashSet<usize> = HashSet::new();

        for raw_term in &qg.terms {
            let direct_hits: Vec<usize> = scoped_indices
                .iter()
                .copied()
                .filter(|&ri| cat_cols.iter().any(|&ci| cell_matches_term(&rows[ri][ci], raw_term)))
                .collect();
            if !direct_hits.is_empty() {
                effective_terms.push(raw_term.clone());
                matched_set.extend(direct_hits);
            } else if let Some(prefix) = strip_trailing_word(raw_term) {
                let pref_hits: Vec<usize> = scoped_indices
                    .iter()
                    .copied()
                    .filter(|&ri| cat_cols.iter().any(|&ci| cell_matches_term(&rows[ri][ci], &prefix)))
                    .collect();
                if !pref_hits.is_empty() {
                    effective_terms.push(format!("{prefix}*"));
                    matched_set.extend(pref_hits);
                } else {
                    effective_terms.push(raw_term.clone());
                }
            } else {
                effective_terms.push(raw_term.clone());
            }
        }

        if matched_set.is_empty() {
            continue;
        }
        let mut idxs: Vec<usize> = matched_set.iter().copied().collect();
        idxs.sort_unstable();

        let mut metric_stats = Vec::new();
        for &col_idx in &rel_cols {
            if let Some((valid_n, sum, mean)) = col_stats(rows, &idxs, col_idx) {
                metric_stats.push((col_idx, valid_n, mean, sum));
            }
        }

        groups.push(GroupStat {
            label: format!("G{}", gi + 1),
            display_terms: effective_terms.join(" / "),
            indices: idxs,
            metric_stats,
        });
        memberships.push(matched_set);
    }

    if groups.is_empty() {
        return None;
    }

    let mut overlap_count = 0usize;
    let mut unclassified_count = 0usize;
    for &ri in scoped_indices {
        let cnt = memberships.iter().filter(|m| m.contains(&ri)).count();
        if cnt > 1 {
            overlap_count += 1;
        } else if cnt == 0 {
            unclassified_count += 1;
        }
    }

    Some(GroupComparison {
        groups,
        overlap_count,
        unclassified_count,
    })
}

struct RatioSpec {
    num_col: usize,
    den_col: usize,
    label: String,
}

struct RatioResult {
    n: usize,
    sum_num: f64,
    sum_den: f64,
    ratio_of_totals: f64,
    mean_of_ratios: f64,
}

fn detect_ratio_spec(
    query: &str,
    schema: &[ColInfo],
    numeric_cols: &[usize],
) -> Option<RatioSpec> {
    if numeric_cols.len() < 2 {
        return None;
    }
    let words = split_words_lower(query);
    const STOP_BOUNDARY: &[&str] = &[
        "compare", "compute", "calculate", "find", "show", "what", "is", "are", "the", "my",
        "our", "your", "average", "avg", "mean", "total", "sum", "and", "or", "to", "vs",
        "versus", "in", "for", "of", "on", "at", "during", "over", "between", "from", "than",
        "with", "which", "whether",
    ];

    for i in 1..words.len().saturating_sub(1) {
        if words[i] != "per" {
            continue;
        }
        // Collect numerator words immediately preceding "per".
        let mut left_rev: Vec<String> = Vec::new();
        for j in (0..i).rev().take(4) {
            if STOP_BOUNDARY.contains(&words[j].as_str()) {
                break;
            }
            left_rev.push(words[j].clone());
        }
        left_rev.reverse();
        if left_rev.is_empty() {
            continue;
        }
        // Collect denominator words immediately following "per".
        let mut right: Vec<String> = Vec::new();
        for w in words.iter().skip(i + 1).take(2) {
            if STOP_BOUNDARY.contains(&w.as_str()) {
                break;
            }
            right.push(w.clone());
        }
        if right.is_empty() {
            continue;
        }

        let num_col = best_numeric_col_match(&left_rev, schema, numeric_cols, None)?;
        let den_col = best_numeric_col_match(&right, schema, numeric_cols, Some(num_col))?;
        return Some(RatioSpec {
            num_col,
            den_col,
            label: format!("{} / {}", schema[num_col].name, schema[den_col].name),
        });
    }
    None
}

fn best_numeric_col_match(
    phrase_words: &[String],
    schema: &[ColInfo],
    numeric_cols: &[usize],
    exclude_col: Option<usize>,
) -> Option<usize> {
    let target: HashSet<String> = phrase_words
        .iter()
        .filter(|w| w.len() >= 2 && !is_generic_stopword(w))
        .flat_map(|w| [singularize_word(w), w.clone()])
        .collect();
    if target.is_empty() {
        return None;
    }
    let mut best: Option<(usize, usize)> = None; // (col_idx, score)
    for &ci in numeric_cols {
        if Some(ci) == exclude_col {
            continue;
        }
        let col = &schema[ci];
        let hdr_hits = col
            .header_tokens
            .iter()
            .filter(|t| target.contains(*t))
            .count();
        let unit_hits = col
            .unit_tokens
            .iter()
            .filter(|t| target.contains(*t))
            .count();
        let score = hdr_hits * 2 + unit_hits * 2;
        if score > 0 && best.is_none_or(|(_, bs)| score > bs) {
            best = Some((ci, score));
        }
    }
    best.map(|(ci, _)| ci)
}

fn compute_ratio(
    rows: &[Vec<String>],
    indices: &[usize],
    num_col: usize,
    den_col: usize,
) -> Option<RatioResult> {
    let mut sum_num = 0.0f64;
    let mut sum_den = 0.0f64;
    let mut sum_ratio = 0.0f64;
    let mut n = 0usize;
    for &ri in indices {
        let Some((num, _)) = parse_numeric_cell(&rows[ri][num_col]) else {
            continue;
        };
        let Some((den, _)) = parse_numeric_cell(&rows[ri][den_col]) else {
            continue;
        };
        if den == 0.0 || !num.is_finite() || !den.is_finite() {
            continue;
        }
        sum_num += num;
        sum_den += den;
        sum_ratio += num / den;
        n += 1;
    }
    if n == 0 || sum_den == 0.0 {
        return None;
    }
    Some(RatioResult {
        n,
        sum_num,
        sum_den,
        ratio_of_totals: sum_num / sum_den,
        mean_of_ratios: sum_ratio / n as f64,
    })
}

#[derive(Debug, Clone, Copy, Default)]
struct NumericCellCounts {
    valid_n: usize,
    missing_n: usize,
    invalid_n: usize,
}

fn count_numeric_cells(
    rows: &[Vec<String>],
    indices: &[usize],
    col_idx: usize,
) -> NumericCellCounts {
    let mut counts = NumericCellCounts::default();
    for &ri in indices {
        let raw = rows[ri].get(col_idx).map(String::as_str).unwrap_or("").trim();
        if raw.is_empty() {
            counts.missing_n += 1;
        } else if parse_numeric_cell(raw).is_some() {
            counts.valid_n += 1;
        } else {
            counts.invalid_n += 1;
        }
    }
    counts
}

fn col_stats(rows: &[Vec<String>], indices: &[usize], col_idx: usize) -> Option<(usize, f64, f64)> {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for &ri in indices {
        if let Some((v, _)) = parse_numeric_cell(&rows[ri][col_idx]) {
            sum += v;
            n += 1;
        }
    }
    if n > 0 {
        Some((n, sum, sum / n as f64))
    } else {
        None
    }
}

fn expand_token_forms(w: &str) -> [String; 3] {
    let s1 = singularize_word(w);
    let s2 = if w.len() >= 4
        && w.ends_with('s')
        && !w.ends_with("ss")
        && !w.ends_with("us")
        && !w.ends_with("is")
    {
        w[..w.len() - 1].to_string()
    } else {
        w.to_string()
    };
    [s1, s2, w.to_string()]
}

fn col_matches_tokens(col: &ColInfo, tokens: &HashSet<String>) -> bool {
    if tokens.is_empty() {
        return false;
    }
    col.header_tokens
        .iter()
        .any(|t| t.len() >= 3 && !is_generic_stopword(t) && tokens.contains(t))
        || col
            .unit_tokens
            .iter()
            .any(|t| t.len() >= 3 && !is_generic_stopword(t) && tokens.contains(t))
}

/// Find `(head_word_byte_range, inner_text)` spans for `<head_word> (<inner>)`.
fn find_parenthetical_spans(query: &str) -> Vec<(Option<(usize, usize)>, &str)> {
    let mut out = Vec::new();
    let bytes = query.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'(' {
            let inner_start = i + 1;
            let mut depth = 1usize;
            let mut j = inner_start;
            while j < bytes.len() && depth > 0 {
                if bytes[j] == b'(' {
                    depth += 1;
                } else if bytes[j] == b')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                j += 1;
            }
            if depth == 0 {
                let inner = &query[inner_start..j];
                let prefix = query[..i].trim_end();
                let mut head_span = None;
                if !prefix.is_empty() {
                    let mut end = prefix.len();
                    let mut start = end;
                    for (idx, ch) in prefix.char_indices().rev() {
                        if ch.is_alphanumeric() || ch == '-' {
                            start = idx;
                        } else {
                            break;
                        }
                    }
                    while start < end && prefix.as_bytes()[start] == b'-' {
                        start += 1;
                    }
                    while end > start && prefix.as_bytes()[end - 1] == b'-' {
                        end -= 1;
                    }
                    if start < end {
                        head_span = Some((start, end));
                    }
                }
                out.push((head_span, inner));
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn build_query_tokens_and_words(
    query: &str,
    suppressed_ranges: &[(usize, usize)],
) -> (HashSet<String>, Vec<String>) {
    let mut tokens = HashSet::new();
    let mut norm_words = Vec::new();
    let mut idx = 0usize;
    let bytes = query.as_bytes();
    while idx < bytes.len() {
        let ch = query[idx..].chars().next().unwrap();
        if ch.is_alphanumeric() {
            let start = idx;
            idx += ch.len_utf8();
            while idx < bytes.len() {
                let c2 = query[idx..].chars().next().unwrap();
                if c2.is_alphanumeric() {
                    idx += c2.len_utf8();
                } else {
                    break;
                }
            }
            let end = idx;
            if suppressed_ranges.iter().any(|&(s, e)| start >= s && end <= e) {
                // Insert empty sentinel so surrounding words cannot fuse into a fake bigram.
                norm_words.push(String::new());
                continue;
            }
            let w = query[start..end].to_lowercase();
            if w.len() >= 3 && !is_generic_stopword(&w) {
                for f in expand_token_forms(&w) {
                    tokens.insert(f);
                }
            }
            norm_words.push(w);
        } else {
            idx += ch.len_utf8();
        }
    }
    (tokens, norm_words)
}

fn header_base_words(name: &str) -> Vec<String> {
    let trimmed = name.trim();
    let base = if trimmed.ends_with(')') {
        if let Some(p) = trimmed.rfind('(') {
            let b = trimmed[..p].trim();
            if !b.is_empty() { b } else { trimmed }
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    split_words_lower(base)
}

fn contains_word_sequence(haystack: &[String], needle: &[String]) -> bool {
    !needle.is_empty()
        && needle.len() <= haystack.len()
        && haystack.windows(needle.len()).any(|w| w == needle)
}

fn select_relevant_numeric_cols(
    query: &str,
    schema: &[ColInfo],
    numeric_cols: &[usize],
    limit: usize,
) -> Vec<usize> {
    // Identify umbrella-qualified parentheticals `<head_word> (<inner>)` where
    // `<inner>` matches numeric columns disjoint from `<head_word>` matches.
    // Unit parentheticals (e.g. `Cost (USD)`) and self-referential lists overlap
    // and are never suppressed.
    let mut suppressed_ranges: Vec<(usize, usize)> = Vec::new();
    let mut paren_bonus_cols: HashSet<usize> = HashSet::new();
    for (head_span, inner) in find_parenthetical_spans(query) {
        let Some((hs, he)) = head_span else {
            continue;
        };
        let (head_tokens, _) = build_query_tokens_and_words(&query[hs..he], &[]);
        if head_tokens.is_empty() {
            continue;
        }
        let (inner_tokens, _) = build_query_tokens_and_words(inner, &[]);
        if inner_tokens.is_empty() {
            continue;
        }
        let paren_cols: HashSet<usize> = numeric_cols
            .iter()
            .copied()
            .filter(|&ci| col_matches_tokens(&schema[ci], &inner_tokens))
            .collect();
        if paren_cols.is_empty() {
            continue;
        }
        let head_cols: HashSet<usize> = numeric_cols
            .iter()
            .copied()
            .filter(|&ci| col_matches_tokens(&schema[ci], &head_tokens))
            .collect();
        if paren_cols.is_disjoint(&head_cols) {
            suppressed_ranges.push((hs, he));
            paren_bonus_cols.extend(paren_cols);
        }
    }

    let (q_tokens, q_norm_words) = build_query_tokens_and_words(query, &suppressed_ranges);
    let has_content_tok = |ws: &[String]| {
        ws.iter().any(|t| t.len() >= 3 && !is_generic_stopword(t))
    };

    let mut scored: Vec<(usize, usize)> = Vec::new();
    for &ci in numeric_cols {
        let col = &schema[ci];
        let mut score = 0usize;
        for t in &col.header_tokens {
            if t.len() >= 3 && !is_generic_stopword(t) && q_tokens.contains(t) {
                score += 2;
            }
        }
        for t in &col.unit_tokens {
            if t.len() >= 3 && !is_generic_stopword(t) && q_tokens.contains(t) {
                score += 2;
            }
        }
        if paren_bonus_cols.contains(&ci) {
            score += 3;
        }
        let full_words = split_words_lower(&col.name);
        let base_words = header_base_words(&col.name);
        let unit_words = col.unit.as_deref().map(split_words_lower).unwrap_or_default();
        let mut phrase_hit = (full_words.len() >= 2
            && has_content_tok(&full_words)
            && contains_word_sequence(&q_norm_words, &full_words))
            || (base_words.len() >= 2
                && has_content_tok(&base_words)
                && contains_word_sequence(&q_norm_words, &base_words));
        if !phrase_hit
            && base_words.len() == 1
            && !unit_words.is_empty()
            && base_words[0].len() >= 3
            && !is_generic_stopword(&base_words[0])
        {
            let mut with_unit = base_words;
            with_unit.extend(unit_words);
            if with_unit.len() >= 2 && contains_word_sequence(&q_norm_words, &with_unit) {
                phrase_hit = true;
            }
        }
        if phrase_hit {
            score += 4;
        }
        if score > 0 {
            scored.push((score, ci));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(limit).map(|(_, ci)| ci).collect()
}

// ---------- Timezone-Aware Time-of-Day Bucketing ----------

struct TodBucket {
    name: &'static str,
    window: &'static str,
    count: usize,
    metric_stats: Vec<(usize, usize, f64, f64)>, // (col_idx, valid_n, mean, sum)
}

struct TodStats {
    ts_col_name: String,
    target_tz_label: Option<String>,
    parsed_rows: usize,
    tz_unknown_rows: usize,
    unparsed_rows: usize,
    emit_bucket_sums: bool,
    buckets: Vec<TodBucket>,
    highest_mean: Vec<(usize, &'static str, f64, usize)>,
    highest_sum: Vec<(usize, &'static str, f64, usize)>,
}


struct CatValueStats {
    display_val: String,
    count: usize,
    metric_stats: Vec<(usize, usize, f64, f64)>,
}

struct CatBreakdown {
    col_name: String,
    buckets: Vec<CatValueStats>,
}

/// Strictly guarded unquoted low-cardinality categorical breakdown:
/// Triggers ONLY when `group_stats.is_none()`, a non-timestamp text column has 2..=8
/// distinct values in `scoped_indices`, is not already narrowed to 1 value by `scope_filters`,
/// and at least 2 distinct column values appear verbatim in `query` (e.g. `us-east` and `us-west`).
fn compute_explicit_categorical_breakdown(
    query: &str,
    schema: &[ColInfo],
    rows: &[Vec<String>],
    scoped_indices: &[usize],
    scope_filters: &[ScopeFilter],
    numeric_cols: &[usize],
) -> Option<CatBreakdown> {
    if scoped_indices.len() < 2 || numeric_cols.is_empty() {
        return None;
    }
    let q_norm = normalize_phrase(query);
    if q_norm.is_empty() {
        return None;
    }
    let metrics = {
        let m = select_relevant_numeric_cols(query, schema, numeric_cols, 2);
        if m.is_empty() {
            vec![numeric_cols[0]]
        } else {
            m
        }
    };

    type CategoricalCandidate = (usize, usize, Vec<(String, String, Vec<usize>)>);
    let mut best_col: Option<CategoricalCandidate> = None;
    for (ci, col) in schema.iter().enumerate() {
        if matches!(col.kind, ColKind::Numeric | ColKind::Timestamp) {
            continue;
        }
        if scope_filters.iter().any(|sf| sf.col_name == col.name) {
            continue;
        }
        let mut by_val: Vec<(String, String, Vec<usize>)> = Vec::new();
        let mut pos_map: HashMap<String, usize> = HashMap::new();
        let mut too_many = false;
        for &ri in scoped_indices {
            let raw = rows[ri].get(ci).map(String::as_str).unwrap_or("").trim();
            if raw.is_empty() || raw.len() > 32 {
                continue;
            }
            let norm = normalize_phrase(raw);
            if norm.len() < 2 {
                continue;
            }
            if let Some(&idx) = pos_map.get(&norm) {
                by_val[idx].2.push(ri);
            } else {
                if by_val.len() >= 8 {
                    too_many = true;
                    break;
                }
                let idx = by_val.len();
                pos_map.insert(norm.clone(), idx);
                by_val.push((norm, raw.to_string(), vec![ri]));
            }
        }
        if too_many || by_val.len() < 2 {
            continue;
        }
        let matched_vals = by_val
            .iter()
            .filter(|(norm, _, _)| !is_generic_stopword(norm) && phrase_in_words(&q_norm, norm))
            .count();
        if matched_vals >= 2
            && best_col
                .as_ref()
                .is_none_or(|(_, best_m, _)| matched_vals > *best_m)
        {
            best_col = Some((ci, matched_vals, by_val));
        }
    }

    let (ci, _, by_val) = best_col?;
    let mut buckets = Vec::with_capacity(by_val.len());
    for (_, display_val, idxs) in by_val {
        let mut mstats = Vec::new();
        for &mc in &metrics {
            if let Some((vn, sum, mean)) = col_stats(rows, &idxs, mc) {
                mstats.push((mc, vn, mean, sum));
            }
        }
        buckets.push(CatValueStats {
            display_val,
            count: idxs.len(),
            metric_stats: mstats,
        });
    }
    Some(CatBreakdown {
        col_name: schema[ci].name.clone(),
        buckets,
    })
}

fn compute_time_of_day_stats(
    query: &str,
    intent: &QueryIntent,
    schema: &[ColInfo],
    rows: &[Vec<String>],
    scoped_indices: &[usize],
    numeric_cols: &[usize],
) -> Option<TodStats> {
    if !intent.has_tod_intent {
        return None;
    }

    // Pick best timestamp column matching query tokens (default first timestamp col).
    let q_words: HashSet<String> = split_words_lower(query)
        .into_iter()
        .filter(|w| w.len() >= 3 && !is_generic_stopword(w))
        .flat_map(|w| [singularize_word(&w), w])
        .collect();
    let ts_col = schema
        .iter()
        .enumerate()
        .filter(|(_, c)| matches!(c.kind, ColKind::Timestamp))
        .max_by_key(|(ci, c)| {
            let match_score = c
                .header_tokens
                .iter()
                .filter(|t| q_words.contains(*t))
                .count();
            // Prefer earlier column on tie (e.g. primary event timestamp over class timestamp).
            (match_score, std::cmp::Reverse(*ci))
        })
        .map(|(ci, _)| ci)?;

    // Require at least one parsed timestamp with non-midnight time (or explicit HH:MM).
    let has_clock_time = scoped_indices
        .iter()
        .any(|&ri| rows[ri][ts_col].contains(':'));
    if !has_clock_time {
        return None;
    }

    let target_tz = detect_target_timezone(query);

    // Prefer metrics mentioned in the time-of-day sentence (e.g., "(watts/calories)").
    let tod_sentence = query
        .split(['.', ';', '?', '!', '\n'])
        .find(|s| {
            let l = s.to_ascii_lowercase();
            l.contains("morning") || l.contains("afternoon") || l.contains("evening") || l.contains("time of day")
        })
        .unwrap_or(query);
    let mut tod_metrics = select_relevant_numeric_cols(tod_sentence, schema, numeric_cols, 3);
    if tod_metrics.is_empty() {
        tod_metrics = select_relevant_numeric_cols(query, schema, numeric_cols, 3);
    }

    let mut bucket_rows: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut parsed_rows = 0usize;
    let mut tz_unknown_rows = 0usize;
    let mut unparsed_rows = 0usize;

    for &ri in scoped_indices {
        let Some(pts) = parse_timestamp_cell(&rows[ri][ts_col]) else {
            unparsed_rows += 1;
            continue;
        };
        let converted_dt = match (&target_tz, pts.tz_offset_mins) {
            (Some((_, target_off)), Some(src_off)) => {
                pts.dt + Duration::minutes((*target_off - src_off) as i64)
            }
            (Some(_), None) => {
                tz_unknown_rows += 1;
                pts.dt
            }
            (None, _) => pts.dt,
        };
        let hr = converted_dt.hour();
        let bidx = if hr < 12 {
            0
        } else if hr < 18 {
            1
        } else {
            2
        };
        bucket_rows[bidx].push(ri);
        parsed_rows += 1;
    }

    if parsed_rows == 0 {
        return None;
    }

    let meta: [(&'static str, &'static str); 3] = [
        ("morning", "00:00-11:59"),
        ("afternoon", "12:00-17:59"),
        ("evening", "18:00-23:59"),
    ];
    let mut buckets = Vec::with_capacity(3);
    for (bi, (name, window)) in meta.into_iter().enumerate() {
        let mut mstats = Vec::new();
        for &ci in &tod_metrics {
            if let Some((valid_n, sum, mean)) = col_stats(rows, &bucket_rows[bi], ci) {
                mstats.push((ci, valid_n, mean, sum));
            }
        }
        buckets.push(TodBucket {
            name,
            window,
            count: bucket_rows[bi].len(),
            metric_stats: mstats,
        });
    }

    let tod_words = split_words_lower(tod_sentence);
    let explicit_tod_sum = tod_words.iter().any(|w| {
        matches!(
            w.as_str(),
            "total" | "totals" | "sum" | "sums" | "cumulative" | "volume"
        )
    });
    // Avoid bloated 4-column Time-of-Day tables on multi-metric intensity queries
    // (e.g. "(watts/calories) generally higher during morning, afternoon, or evening"):
    // emit bucket sums on multi-metric ToD only when the ToD sentence explicitly requests totals/sums.
    // Single-metric additive ToD keeps compact `mean=... sum=...` without `Highest sum:` bloat unless requested.
    let any_additive = tod_metrics
        .iter()
        .any(|&ci| !is_non_additive_metric_col(&schema[ci]));
    let emit_bucket_sums = any_additive && (tod_metrics.len() == 1 || explicit_tod_sum);

    let mut highest_mean = Vec::new();
    let mut highest_sum = Vec::new();
    for &ci in &tod_metrics {
        if let Some((bname, val, vn)) = buckets
            .iter()
            .filter_map(|b| {
                b.metric_stats
                    .iter()
                    .find(|&&(c, _, _, _)| c == ci)
                    .map(|&(_, vn, mean, _)| (b.name, mean, vn))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            highest_mean.push((ci, bname, val, vn));
        }
        if explicit_tod_sum
            && !is_non_additive_metric_col(&schema[ci])
            && let Some((bname, val, vn)) = buckets
                .iter()
                .filter_map(|b| {
                    b.metric_stats
                        .iter()
                        .find(|&&(c, _, _, _)| c == ci)
                        .map(|&(_, vn, _, sum)| (b.name, sum, vn))
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            highest_sum.push((ci, bname, val, vn));
        }
    }

    Some(TodStats {
        ts_col_name: schema[ts_col].name.clone(),
        target_tz_label: target_tz.map(|(lbl, _)| lbl),
        parsed_rows,
        tz_unknown_rows,
        unparsed_rows,
        emit_bucket_sums,
        buckets,
        highest_mean,
        highest_sum,
    })
}

// ---------- Compact Detail Preservation for Multi-Part Questions ----------

fn detect_duration_col(schema: &[ColInfo], primary_col: usize) -> Option<usize> {
    let is_dur_tok = |t: &str| {
        matches!(
            t,
            "length" | "duration" | "minute" | "minutes" | "min" | "mins"
                | "hour" | "hours" | "hr" | "hrs" | "second" | "seconds"
                | "sec" | "secs" | "elapsed"
        )
    };
    schema
        .iter()
        .enumerate()
        .filter(|(ci, c)| {
            *ci != primary_col
                && matches!(c.kind, ColKind::Numeric)
                && (c.header_tokens.iter().any(|t| is_dur_tok(t))
                    || c.unit_tokens.iter().any(|t| is_dur_tok(t)))
        })
        .max_by_key(|(_, c)| {
            let hdr_exact = c
                .header_tokens
                .iter()
                .filter(|t| matches!(t.as_str(), "duration" | "length"))
                .count();
            let unit_hit = c.unit_tokens.iter().filter(|t| is_dur_tok(t)).count();
            (hdr_exact, unit_hit)
        })
        .map(|(ci, _)| ci)
}

fn col_time_scale_minutes(col: &ColInfo) -> Option<f64> {
    let has = |words: &[&str]| {
        col.unit_tokens.iter().any(|t| words.contains(&t.as_str()))
            || col.header_tokens.iter().any(|t| words.contains(&t.as_str()))
    };
    if has(&["min", "mins", "minute", "minutes"]) {
        Some(1.0)
    } else if has(&["hr", "hrs", "hour", "hours"]) {
        Some(60.0)
    } else if has(&["sec", "secs", "second", "seconds"]) {
        Some(1.0 / 60.0)
    } else {
        None
    }
}

fn unit_token_scale_minutes(tok: &str) -> Option<f64> {
    match tok {
        "min" | "mins" | "minute" | "minutes" => Some(1.0),
        "hr" | "hrs" | "hour" | "hours" => Some(60.0),
        "sec" | "secs" | "second" | "seconds" => Some(1.0 / 60.0),
        _ => None,
    }
}

fn parse_query_duration_cap(query: &str, col: &ColInfo) -> Option<f64> {
    let col_scale = col_time_scale_minutes(col)?;
    const CAP_CUES: &[&str] = &[
        "only have", "budget", "at most", "no more than", "up to", "under",
        "within", "limit", "max", "maximum", "total", "have",
    ];
    for sent in query.split(['.', ';', '?', '!', '\n']) {
        let sl = sent.to_ascii_lowercase();
        if !CAP_CUES.iter().any(|cue| sl.contains(cue)) {
            continue;
        }
        let toks = split_words_lower(sent);
        for w in 0..toks.len().saturating_sub(1) {
            if let Ok(num) = toks[w].parse::<f64>() {
                if num <= 0.0 || !num.is_finite() {
                    continue;
                }
                if let Some(q_scale) = unit_token_scale_minutes(&toks[w + 1]) {
                    let converted = num * (q_scale / col_scale);
                    if converted > 0.0 && converted.is_finite() {
                        return Some(converted);
                    }
                }
            }
        }
    }
    None
}

fn parse_query_combo_size(query: &str) -> Option<usize> {
    let toks = split_words_lower(query);
    for i in 0..toks.len().saturating_sub(1) {
        let matched = match toks[i].as_str() {
            "recommend" | "pick" | "select" | "choose" | "schedule" => true,
            "of" if i > 0 && matches!(toks[i - 1].as_str(), "combination" | "combo" | "set" | "group") => true,
            _ => false,
        };
        if matched
            && let Ok(k) = toks[i + 1].parse::<usize>()
                && (2..=4).contains(&k) {
                    return Some(k);
                }
    }
    None
}

fn query_wants_distinct_entities(query: &str) -> bool {
    let ql = query.to_ascii_lowercase();
    ql.contains("share the same")
        || ql.contains("different ")
        || ql.contains("distinct ")
        || ql.contains("unique ")
        || ql.contains("no two ")
        || ql.contains("none of the")
}

fn session_ts_display(row: &[String], ts_cols: &[usize]) -> Option<String> {
    // Prefer a secondary timestamp column (such as class/session date) when
    // non-empty, falling back to the primary timestamp column.
    let raw = ts_cols
        .iter()
        .rev()
        .map(|&ci| row[ci].trim())
        .find(|s| !s.is_empty())?;
    let pts = parse_timestamp_cell(raw)?;
    Some(pts.dt.format("%Y-%m-%d").to_string())
}

fn session_identity_key(
    row: &[String],
    title_col: Option<usize>,
    entity_col: Option<usize>,
    ts_cols: &[usize],
    duration_col: Option<usize>,
    primary_col: usize,
) -> (String, String, String, String, String) {
    let title_key = title_col
        .map(|tc| normalize_phrase(&row[tc]))
        .unwrap_or_default();
    let entity_key = entity_col
        .map(|ec| normalize_phrase(&row[ec]))
        .unwrap_or_default();
    let ts_key = ts_cols
        .iter()
        .filter_map(|&ci| {
            let norm = normalize_phrase(&row[ci]);
            (!norm.is_empty()).then(|| format!("{ci}:{norm}"))
        })
        .collect::<Vec<_>>()
        .join("|");
    let dur_key = duration_col
        .map(|dc| normalize_phrase(&row[dc]))
        .unwrap_or_default();
    let primary_key = normalize_phrase(&row[primary_col]);
    (title_key, entity_key, ts_key, dur_key, primary_key)
}

fn subset_is_feasible(
    rows: &[Vec<String>],
    chosen: &[usize],
    entity_col: usize,
    duration_col: usize,
    order_col: Option<usize>,
    cap: f64,
) -> bool {
    let mut seen_ent: HashSet<String> = HashSet::new();
    let mut total_dur = 0.0f64;
    let mut order_vals: Vec<i64> = Vec::with_capacity(chosen.len());
    for &ri in chosen {
        let ent = normalize_phrase(&rows[ri][entity_col]);
        if ent.is_empty() || !seen_ent.insert(ent) {
            return false;
        }
        let Some((dur, _)) = parse_numeric_cell(&rows[ri][duration_col]) else {
            return false;
        };
        if dur <= 0.0 || !dur.is_finite() {
            return false;
        }
        total_dur += dur;
        if let Some(oc) = order_col {
            let Some((ov, _)) = parse_numeric_cell(&rows[ri][oc]) else {
                return false;
            };
            let key = (ov * 1000.0).round() as i64;
            if order_vals.contains(&key) {
                return false;
            }
            order_vals.push(key);
        }
    }
    total_dur <= cap + 1e-9
}

fn has_feasible_subset_in_picks(
    rows: &[Vec<String>],
    picks: &[usize],
    k: usize,
    entity_col: usize,
    duration_col: usize,
    order_col: Option<usize>,
    cap: f64,
) -> bool {
    if picks.len() < k {
        return false;
    }
    let mut chosen = Vec::with_capacity(k);
    #[allow(clippy::too_many_arguments)]
    fn dfs(
        rows: &[Vec<String>],
        picks: &[usize],
        start: usize,
        k: usize,
        entity_col: usize,
        duration_col: usize,
        order_col: Option<usize>,
        cap: f64,
        chosen: &mut Vec<usize>,
    ) -> bool {
        if chosen.len() == k {
            return subset_is_feasible(rows, chosen, entity_col, duration_col, order_col, cap);
        }
        let need = k - chosen.len();
        if picks.len().saturating_sub(start) < need {
            return false;
        }
        for i in start..picks.len() {
            chosen.push(picks[i]);
            if dfs(rows, picks, i + 1, k, entity_col, duration_col, order_col, cap, chosen) {
                return true;
            }
            chosen.pop();
        }
        false
    }
    dfs(rows, picks, 0, k, entity_col, duration_col, order_col, cap, &mut chosen)
}

#[allow(clippy::too_many_arguments)]
fn find_best_feasible_subset(
    rows: &[Vec<String>],
    unique_rows: &[usize],
    k: usize,
    entity_col: usize,
    duration_col: usize,
    primary_col: usize,
    order_col: Option<usize>,
    cap: f64,
    allowed_entities: Option<&HashSet<String>>,
) -> Option<Vec<usize>> {
    // Build a bounded pool per entity: top 2 by primary, top 2 by primary/dur,
    // and shortest duration row.
    let mut by_ent: BTreeMap<String, Vec<(f64, f64, usize)>> = BTreeMap::new();
    for &ri in unique_rows {
        let ent = normalize_phrase(&rows[ri][entity_col]);
        if ent.is_empty() {
            continue;
        }
        if let Some(allowed) = allowed_entities
            && !allowed.contains(&ent) {
                continue;
            }
        let Some((pv, _)) = parse_numeric_cell(&rows[ri][primary_col]) else {
            continue;
        };
        let Some((dv, _)) = parse_numeric_cell(&rows[ri][duration_col]) else {
            continue;
        };
        if dv <= 0.0 || dv > cap + 1e-9 || !pv.is_finite() || !dv.is_finite() {
            continue;
        }
        if let Some(oc) = order_col
            && parse_numeric_cell(&rows[ri][oc]).is_none() {
                continue;
            }
        by_ent.entry(ent).or_default().push((pv, dv, ri));
    }

    let mut pool: Vec<(f64, usize)> = Vec::new();
    let mut seen_ri: HashSet<usize> = HashSet::new();
    for items in by_ent.values() {
        let mut by_p = items.clone();
        by_p.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
        for &(pv, _, ri) in by_p.iter().take(2) {
            if seen_ri.insert(ri) {
                pool.push((pv, ri));
            }
        }
        let mut by_eff = items.clone();
        by_eff.sort_by(|a, b| (b.0 / b.1).total_cmp(&(a.0 / a.1)).then_with(|| b.0.total_cmp(&a.0)));
        for &(pv, _, ri) in by_eff.iter().take(2) {
            if seen_ri.insert(ri) {
                pool.push((pv, ri));
            }
        }
        let mut by_short = items.clone();
        by_short.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.total_cmp(&a.0)));
        for &(pv, _, ri) in by_short.iter().take(1) {
            if seen_ri.insert(ri) {
                pool.push((pv, ri));
            }
        }
    }
    pool.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let max_pool = if k >= 4 { 18 } else { 30 };
    pool.truncate(max_pool);

    let mut best_score = f64::NEG_INFINITY;
    let mut best: Option<Vec<usize>> = None;
    let mut chosen: Vec<usize> = Vec::with_capacity(k);

    #[allow(clippy::too_many_arguments)]
    fn search(
        rows: &[Vec<String>],
        pool: &[(f64, usize)],
        start: usize,
        k: usize,
        entity_col: usize,
        duration_col: usize,
        order_col: Option<usize>,
        cap: f64,
        cur_sum: f64,
        chosen: &mut Vec<usize>,
        best_score: &mut f64,
        best: &mut Option<Vec<usize>>,
    ) {
        if chosen.len() == k {
            if cur_sum > *best_score
                && subset_is_feasible(rows, chosen, entity_col, duration_col, order_col, cap)
            {
                *best_score = cur_sum;
                *best = Some(chosen.clone());
            }
            return;
        }
        let need = k - chosen.len();
        if pool.len().saturating_sub(start) < need {
            return;
        }
        for i in start..pool.len() {
            let (pv, ri) = pool[i];
            chosen.push(ri);
            search(
                rows,
                pool,
                i + 1,
                k,
                entity_col,
                duration_col,
                order_col,
                cap,
                cur_sum + pv,
                chosen,
                best_score,
                best,
            );
            chosen.pop();
        }
    }

    search(
        rows,
        &pool,
        0,
        k,
        entity_col,
        duration_col,
        order_col,
        cap,
        0.0,
        &mut chosen,
        &mut best_score,
        &mut best,
    );
    best
}

fn build_detail_preservation_lines(
    query: &str,
    schema: &[ColInfo],
    rows: &[Vec<String>],
    scoped_indices: &[usize],
    scope_filters: &[ScopeFilter],
    numeric_cols: &[usize],
) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let scoped_cols: HashSet<usize> = scope_filters.iter().map(|sf| sf.col_idx).collect();

    // 1. Top repeating categorical entity frequencies (prefer column whose header
    //    shares tokens with query, excluding already-scoped single-value columns).
    let q_words: HashSet<String> = split_words_lower(query)
        .into_iter()
        .filter(|w| w.len() >= 3 && !is_generic_stopword(w))
        .flat_map(|w| [singularize_word(&w), w])
        .collect();
    let entity_col = schema
        .iter()
        .enumerate()
        .filter(|(ci, c)| {
            matches!(c.kind, ColKind::Categorical)
                && !scoped_cols.contains(ci)
                && (MIN_CAT_CARDINALITY..=MAX_CAT_CARDINALITY).contains(&c.distinct_non_empty.len())
        })
        .max_by_key(|(ci, c)| {
            let hdr_match = c
                .header_tokens
                .iter()
                .filter(|t| t.len() >= 3 && q_words.contains(*t))
                .count();
            let mut counts: HashMap<&str, usize> = HashMap::new();
            for &ri in scoped_indices {
                let v = rows[ri][*ci].trim();
                if !v.is_empty() {
                    *counts.entry(v).or_insert(0) += 1;
                }
            }
            let max_freq = counts.values().copied().max().unwrap_or(0);
            (hdr_match > 0, hdr_match, max_freq)
        })
        .map(|(ci, _)| ci);

    let mut entity_rank: Vec<(String, usize)> = Vec::new();
    if let Some(ec) = entity_col {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for &ri in scoped_indices {
            let v = rows[ri][ec].trim();
            if !v.is_empty() {
                *counts.entry(v.to_string()).or_insert(0) += 1;
            }
        }
        let mut sorted: Vec<(String, usize)> = counts.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if sorted.len() >= 2 && sorted[0].1 >= 2 {
            let top = sorted
                .iter()
                .take(6)
                .map(|(k, v)| format!("{k} ({v})"))
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!("Top {} (scoped): {top}", schema[ec].name));
        }
        entity_rank = sorted;
    }

    // 2. Top distinct qualifying rows ranked by maximized metric (if query mentions maximize).
    let q_lower = query.to_ascii_lowercase();
    let max_metric_col = if let Some(pos) = q_lower.find("maximiz") {
        let tail = &query[pos..];
        let end = tail.find(['.', ';', '?', '\n']).unwrap_or(tail.len());
        let sent = &tail[..end];
        let mut matched = select_relevant_numeric_cols(sent, schema, numeric_cols, 1);
        if matched.is_empty() {
            matched = select_relevant_numeric_cols(query, schema, numeric_cols, 1);
        }
        matched.into_iter().next()
    } else {
        None
    };

    if let Some(primary_col) = max_metric_col {
        // Identify high-cardinality title/label column for display & session identity.
        let title_col = schema
            .iter()
            .enumerate()
            .filter(|(ci, c)| {
                matches!(c.kind, ColKind::Categorical)
                    && !scoped_cols.contains(ci)
                    && Some(*ci) != entity_col
            })
            .max_by_key(|(ci, _)| {
                let uniq: HashSet<&str> = scoped_indices
                    .iter()
                    .map(|&ri| rows[ri][*ci].trim())
                    .filter(|s| !s.is_empty())
                    .collect();
                uniq.len()
            })
            .map(|(ci, _)| ci);

        let ts_cols: Vec<usize> = schema
            .iter()
            .enumerate()
            .filter_map(|(ci, c)| matches!(c.kind, ColKind::Timestamp).then_some(ci))
            .collect();
        let duration_col = detect_duration_col(schema, primary_col);
        let cap_limit = duration_col.and_then(|dc| parse_query_duration_cap(query, &schema[dc]));
        let target_k = parse_query_combo_size(query).or_else(|| {
            (cap_limit.is_some() && query_wants_distinct_entities(query)).then_some(3)
        });

        // Identify up to 2 companion numeric columns, prioritizing duration_col
        // and any metric mentioned in an ordering/constraint clause.
        let mut order_col: Option<usize> = None;
        let mut companions: Vec<usize> = Vec::new();
        for sent in query.split(['.', ';', '?', '!', '\n']) {
            let sl = sent.to_ascii_lowercase();
            if sl.contains("order") || sl.contains("ramp") || sl.contains("sort") || sl.contains("limit") {
                for ci in select_relevant_numeric_cols(sent, schema, numeric_cols, 2) {
                    if ci != primary_col && Some(ci) != duration_col && order_col.is_none() {
                        order_col = Some(ci);
                    }
                    if ci != primary_col && !companions.contains(&ci) {
                        companions.push(ci);
                    }
                }
            }
        }
        if let Some(dc) = duration_col
            && !companions.contains(&dc) {
                companions.insert(0, dc);
            }
        for ci in select_relevant_numeric_cols(query, schema, numeric_cols, 4) {
            if companions.len() >= 2 {
                break;
            }
            if ci != primary_col && !companions.contains(&ci) {
                companions.push(ci);
            }
        }
        companions.truncate(2);

        // Deduplicate by full session identity (never Title alone).
        let mut ranked: Vec<(f64, usize)> = scoped_indices
            .iter()
            .filter_map(|&ri| {
                let (v, _) = parse_numeric_cell(&rows[ri][primary_col])?;
                Some((v, ri))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut seen_sessions: HashSet<(String, String, String, String, String)> = HashSet::new();
        let mut unique_rows: Vec<usize> = Vec::new();
        for (_, ri) in ranked {
            let key = session_identity_key(
                &rows[ri],
                title_col,
                entity_col,
                &ts_cols,
                duration_col,
                primary_col,
            );
            if seen_sessions.insert(key) {
                unique_rows.push(ri);
            }
        }

        const MENU_LIMIT: usize = 9;
        let mut picks: Vec<usize> = Vec::new();
        let mut picked_set: HashSet<usize> = HashSet::new();

        // Phase A: Top-ranked distinct sessions, diversified across entities first
        // so identical high-scoring titles from different entities remain visible.
        if let Some(ec) = entity_col {
            let mut seen_top_ent: HashSet<String> = HashSet::new();
            for &ri in &unique_rows {
                let ent = normalize_phrase(&rows[ri][ec]);
                if ent.is_empty() || !seen_top_ent.insert(ent) {
                    continue;
                }
                if picked_set.insert(ri) {
                    picks.push(ri);
                }
                if picks.len() >= 4 {
                    break;
                }
            }
        }
        for &ri in &unique_rows {
            if picks.len() >= 4 {
                break;
            }
            if picked_set.insert(ri) {
                picks.push(ri);
            }
        }

        // Phase B: When duration and entity columns exist, add compact
        // shorter-duration high-efficiency rows across distinct entities so
        // multi-entity duration-capped combinations are representable.
        if let (Some(ec), Some(dc)) = (entity_col, duration_col) {
            let max_dur = unique_rows
                .iter()
                .filter_map(|&ri| parse_numeric_cell(&rows[ri][dc]).map(|(d, _)| d))
                .fold(0.0f64, f64::max);
            let short_thresh = match cap_limit {
                Some(cap) => cap * 0.5,
                None => max_dur * 0.5,
            };
            let mut short_cands: Vec<(f64, f64, usize)> = unique_rows
                .iter()
                .copied()
                .filter_map(|ri| {
                    let ent = normalize_phrase(&rows[ri][ec]);
                    if ent.is_empty() {
                        return None;
                    }
                    let (pv, _) = parse_numeric_cell(&rows[ri][primary_col])?;
                    let (dv, _) = parse_numeric_cell(&rows[ri][dc])?;
                    if dv <= 0.0 || !dv.is_finite() || !pv.is_finite() || dv > short_thresh + 1e-9 {
                        return None;
                    }
                    Some((pv / dv, pv, ri))
                })
                .collect();
            short_cands.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.total_cmp(&a.1))
                    .then_with(|| a.2.cmp(&b.2))
            });

            // Prioritize top-frequency entities first (up to 4), then remaining entities.
            let mut fav_order: Vec<String> = entity_rank
                .iter()
                .take(4)
                .map(|(name, _)| normalize_phrase(name))
                .collect();
            let fav_set: HashSet<String> = fav_order.iter().cloned().collect();
            for &(_, _, ri) in &short_cands {
                let ent = normalize_phrase(&rows[ri][ec]);
                if !fav_set.contains(&ent) && !fav_order.contains(&ent) {
                    fav_order.push(ent);
                }
            }

            let mut used_short_ent: HashSet<String> = HashSet::new();
            for ent in fav_order {
                if picks.len() >= MENU_LIMIT {
                    break;
                }
                if let Some(&(_, _, ri)) = short_cands.iter().find(|&&(_, _, ri)| {
                    !picked_set.contains(&ri) && normalize_phrase(&rows[ri][ec]) == ent
                })
                    && used_short_ent.insert(ent) && picked_set.insert(ri) {
                        picks.push(ri);
                    }
            }
        }

        // Fill remaining slots up to 6 with next highest-ranked distinct rows
        // when duration-capped diversification did not already fill them.
        for &ri in &unique_rows {
            if picks.len() >= 6 {
                break;
            }
            if picked_set.insert(ri) {
                picks.push(ri);
            }
        }

        // Phase C: Generic feasibility backstop when query specifies a duration
        // cap and distinct-entity selection count.
        if let (Some(ec), Some(dc), Some(cap), Some(k)) =
            (entity_col, duration_col, cap_limit, target_k)
            && !has_feasible_subset_in_picks(rows, &picks, k, ec, dc, order_col, cap) {
                let fav_allowed: HashSet<String> = entity_rank
                    .iter()
                    .take(4)
                    .map(|(n, _)| normalize_phrase(n))
                    .collect();
                let maybe_subset = if fav_allowed.len() >= k {
                    find_best_feasible_subset(
                        rows,
                        &unique_rows,
                        k,
                        ec,
                        dc,
                        primary_col,
                        order_col,
                        cap,
                        Some(&fav_allowed),
                    )
                } else {
                    None
                }
                .or_else(|| {
                    find_best_feasible_subset(
                        rows,
                        &unique_rows,
                        k,
                        ec,
                        dc,
                        primary_col,
                        order_col,
                        cap,
                        None,
                    )
                });

                if let Some(subset) = maybe_subset {
                    for ri in subset {
                        if picked_set.insert(ri) {
                            if picks.len() >= MENU_LIMIT {
                                let protected = picks.len().min(3);
                                if let Some(evict_pos) = (protected..picks.len()).next_back() {
                                    let old = picks.remove(evict_pos);
                                    picked_set.remove(&old);
                                }
                            }
                            picks.push(ri);
                        }
                    }
                }
            }

        if !picks.is_empty() {
            lines.push(format!(
                "Top distinct rows by {}:",
                schema[primary_col].name
            ));
            for ri in picks {
                let mut cols: Vec<String> = Vec::new();
                if let Some(ec) = entity_col {
                    let ev = rows[ri][ec].trim();
                    cols.push(if ev.is_empty() {
                        "(none)".to_string()
                    } else {
                        ev.to_string()
                    });
                }
                if let Some(tc) = title_col {
                    let t = rows[ri][tc].trim();
                    let short_t: String = if t.chars().count() > 40 {
                        t.chars().take(40).collect()
                    } else {
                        t.to_string()
                    };
                    cols.push(short_t);
                }
                cols.push(format!(
                    "{}={}",
                    short_col_name(&schema[primary_col].name),
                    rows[ri][primary_col].trim()
                ));
                for &cc in &companions {
                    let val = rows[ri][cc].trim();
                    if !val.is_empty() {
                        cols.push(format!("{}={val}", short_col_name(&schema[cc].name)));
                    }
                }
                if let Some(d_str) = session_ts_display(&rows[ri], &ts_cols) {
                    cols.push(d_str);
                }
                lines.push(format!("- {}", cols.join(" | ")));
            }
        }
    }

    lines
}

fn short_col_name(name: &str) -> String {
    let base = name.split('(').next().unwrap_or(name).trim();
    base.split_whitespace()
        .last()
        .unwrap_or(base)
        .trim_end_matches('.')
        .to_string()
}

// ---------- Formatting Helpers ----------

fn fmt_num(val: f64, decimals: usize) -> String {
    format!("{val:.decimals$}")
}

pub(crate) fn build_citation(contributing: &[(i64, i64)]) -> String {
    if contributing.is_empty() {
        return "facts:none".to_string();
    }
    let eps: BTreeSet<i64> = contributing.iter().map(|&(_, ep)| ep).collect();
    let min_id = contributing.iter().map(|&(fid, _)| fid).min().unwrap_or(0);
    let max_id = contributing.iter().map(|&(fid, _)| fid).max().unwrap_or(0);
    if eps.len() == 1 {
        let ep = *eps.iter().next().unwrap();
        if contributing.len() == 1 {
            format!("episode:{ep}#fact:{min_id}")
        } else {
            format!("episode:{ep}#facts:{min_id}-{max_id}")
        }
    } else {
        let ep_list = eps
            .iter()
            .take(4)
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let suffix = if eps.len() > 4 { ",..." } else { "" };
        format!("episodes:{ep_list}{suffix}#facts:{} ({min_id}-{max_id})", contributing.len())
    }
}

fn build_scope_desc(corpus: Option<&str>, assembled: &AssembledTable) -> String {
    let mut parts = Vec::new();
    if let Some(c) = corpus {
        parts.push(format!("corpus={c}"));
    }
    let eps: BTreeSet<i64> = assembled
        .contributing_facts
        .iter()
        .map(|&(_, ep)| ep)
        .collect();
    if eps.len() == 1 {
        parts.push(format!("ep:{}", eps.iter().next().unwrap()));
    } else {
        parts.push(format!("eps:{}", eps.len()));
    }
    if let Some((obs, exp)) = assembled.chunk_summary {
        parts.push(format!("{obs}/{exp} chunks"));
    } else {
        parts.push(format!("{} facts", assembled.contributing_facts.len()));
    }
    parts.join(", ")
}

/// General period-over-period entity delta summary for delimited tables.
/// Triggers ONLY when a query mentions a calendar year present in the table AND
/// a change/impact/comparison verb, while the table has a timestamp column
/// spanning >= 2 years (>= 5 rows each), a medium-cardinality categorical entity
/// column (5..=40 distinct values), and a numeric column.
fn try_build_period_entity_delta(
    input: &AggregateInput<'_>,
    probe_delim: char,
    agg_budget: usize,
) -> Option<StructuredAggregate> {
    let q_lower = input.query.to_ascii_lowercase();
    let tokens = split_words_lower(&q_lower);
    let has_change_verb = tokens.iter().any(|w| {
        matches!(
            w.as_str(),
            "affected" | "impacted" | "changed" | "change" | "changes"
                | "dropped" | "drop" | "decreased" | "decline" | "declined"
                | "increased" | "increase" | "improved" | "plateau" | "plateaus"
                | "adjusted" | "adjust" | "before" | "after" | "return" | "returning"
        )
    });
    if !has_change_verb {
        return None;
    }
    let mentioned_years: BTreeSet<i32> = tokens
        .iter()
        .filter_map(|w| {
            (w.len() == 4 && w.bytes().all(|b| b.is_ascii_digit()))
                .then(|| w.parse::<i32>().ok())
                .flatten()
                .filter(|&y| (1970..=2100).contains(&y))
        })
        .collect();
    if mentioned_years.is_empty() {
        return None;
    }

    let (facts, fetch_truncated) = fetch_authorized_facts(input)?;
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

    let assembled = assemble_table(&filtered_facts, probe_delim, input.query)?;
    if assembled.rows.len() < 10 || assembled.headers.len() < MIN_TABLE_COLS {
        return None;
    }
    let schema = infer_schema(&assembled.headers, &assembled.rows);
    let ts_col = schema
        .iter()
        .enumerate()
        .find_map(|(i, c)| matches!(c.kind, ColKind::Timestamp).then_some(i))?;

    // Extract calendar years per row.
    let mut year_counts: BTreeMap<i32, usize> = BTreeMap::new();
    let mut row_years: Vec<Option<i32>> = Vec::with_capacity(assembled.rows.len());
    for r in &assembled.rows {
        let yr = r.get(ts_col).and_then(|s| {
            let parsed = parse_timestamp_cell(s)?;
            Some(chrono::Datelike::year(&parsed.dt))
        });
        if let Some(y) = yr {
            *year_counts.entry(y).or_insert(0) += 1;
        }
        row_years.push(yr);
    }
    let eligible_years: Vec<i32> = year_counts
        .iter()
        .filter_map(|(&y, &c)| (c >= 5).then_some(y))
        .collect();
    if eligible_years.len() < 2 {
        return None;
    }
    // Require at least one query-mentioned year to exist in the table.
    let focus_year = eligible_years
        .iter()
        .rev()
        .copied()
        .find(|y| mentioned_years.contains(y))?;
    let prev_year = eligible_years
        .iter()
        .rev()
        .copied()
        .find(|&y| y < focus_year)?;

    // Pick entity column: categorical with 5..=40 distinct non-empty values across rows.
    let entity_col = schema
        .iter()
        .enumerate()
        .filter(|(_, c)| matches!(c.kind, ColKind::Categorical))
        .filter_map(|(i, _)| {
            let mut uniq: HashSet<&str> = HashSet::new();
            let mut non_empty = 0usize;
            for r in &assembled.rows {
                if let Some(v) = r.get(i).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    uniq.insert(v);
                    non_empty += 1;
                }
            }
            if non_empty >= 10 && (5..=120).contains(&uniq.len()) {
                Some((uniq.len(), i))
            } else {
                None
            }
        })
        .max_by_key(|(u, _)| *u)
        .map(|(_, i)| i)?;

    // Pick primary numeric column with highest non-empty variance/coverage (exclude pure 0..N index cols).
    let num_col = schema
        .iter()
        .enumerate()
        .filter(|(_, c)| matches!(c.kind, ColKind::Numeric))
        .filter_map(|(i, c)| {
            let name_l = c.name.to_ascii_lowercase();
            if name_l.contains("index") || name_l.ends_with("_id") || name_l == "id" {
                return None;
            }
            let mut vals = Vec::new();
            for r in &assembled.rows {
                if let Some((v, _)) = r.get(i).and_then(|s| parse_numeric_cell(s)) {
                    vals.push(v);
                }
            }
            if vals.len() < 10 {
                return None;
            }
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
            (var > 0.01).then_some((vals.len(), (var * 100.0) as i64, i))
        })
        .max_by_key(|&(n, v, _)| (n * 2 >= assembled.rows.len(), v))
        .map(|(_, _, i)| i)?;

    // Group numeric observations by (entity, prev_year vs focus_year).
    let mut prev_map: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut curr_map: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (ri, r) in assembled.rows.iter().enumerate() {
        let Some(yr) = row_years[ri] else { continue };
        if yr != prev_year && yr != focus_year {
            continue;
        }
        let Some(ent) = r.get(entity_col).map(|s| s.trim()).filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some((val, _)) = r.get(num_col).and_then(|s| parse_numeric_cell(s)) else {
            continue;
        };
        if yr == prev_year {
            prev_map.entry(ent.to_string()).or_default().push(val);
        } else {
            curr_map.entry(ent.to_string()).or_default().push(val);
        }
    }

    let mut deltas: Vec<(String, usize, f64, usize, f64, f64)> = Vec::new();
    for (ent, pvals) in &prev_map {
        if let Some(cvals) = curr_map.get(ent)
            && pvals.len() >= 2 && cvals.len() >= 2 {
                let pm = pvals.iter().sum::<f64>() / pvals.len() as f64;
                let cm = cvals.iter().sum::<f64>() / cvals.len() as f64;
                let d = cm - pm;
                if d.is_finite() {
                    deltas.push((ent.clone(), pvals.len(), pm, cvals.len(), cm, d));
                }
            }
    }
    if deltas.len() < 3 {
        return None;
    }

    let citation = build_citation(&assembled.contributing_facts);
    let scope_desc = build_scope_desc(input.corpus, &assembled);
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "Structured Aggregate ({scope_desc}; rows={}; {citation})",
        assembled.rows.len()
    ));
    if fetch_truncated {
        lines.push(format!(
            "WARNING: Partial series (resource cap reached after {scanned_fact_count} facts); aggregates reflect scanned rows only."
        ));
    }
    for warn in &assembled.warnings {
        lines.push(format!("WARNING: {warn}"));
    }
    lines.push(format!(
        "Period delta by {} ({} mean, {prev_year} -> {focus_year}; shared={}):",
        col_label(&schema[entity_col]),
        col_label(&schema[num_col]),
        deltas.len()
    ));

    // Largest drops first.
    deltas.sort_by(|a, b| a.5.total_cmp(&b.5));
    for (shown, (ent, pn, pm, cn, cm, d)) in deltas.iter().take(10).enumerate() {
        if *d >= 0.0 && shown >= 5 {
            break;
        }
        let cand = format!(
            "- {ent}: {prev_year} {:.2} (n={pn}) -> {focus_year} {:.2} (n={cn}) [{:+.2}]",
            pm, cm, d
        );
        lines.push(cand);
        if estimate_tokens(&lines.join("\n")) > agg_budget {
            lines.pop();
            break;
        }
    }
    // Also show top 3 gains/flat if distinct and fits.
    let mut gains: Vec<_> = deltas.iter().filter(|x| x.5 >= 0.0).collect();
    gains.sort_by(|a, b| b.5.total_cmp(&a.5));
    if !gains.is_empty() {
        let mut g_lines = Vec::new();
        for (ent, pn, pm, cn, cm, d) in gains.into_iter().take(4) {
            g_lines.push(format!(
                "- {ent}: {prev_year} {:.2} (n={pn}) -> {focus_year} {:.2} (n={cn}) [{:+.2}]",
                pm, cm, d
            ));
        }
        if !g_lines.is_empty() {
            lines.push(format!("Top stable/increased ({prev_year} -> {focus_year}):"));
            let hdr_idx = lines.len() - 1;
            let mut added = 0usize;
            for gl in g_lines {
                lines.push(gl);
                if estimate_tokens(&lines.join("\n")) > agg_budget {
                    lines.pop();
                    break;
                }
                added += 1;
            }
            if added == 0 {
                lines.remove(hdr_idx);
            }
        }
    }

    let text = lines.join("\n");
    let est = estimate_tokens(&text);
    if est > agg_budget {
        return None;
    }

    let mut hasher = Sha256::new();
    hasher.update(b"period\0");
    hasher.update(input.query.as_bytes());
    hasher.update(b"\0");
    for (fid, _) in &assembled.contributing_facts {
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

    let contributing_fact_ids = assembled
        .contributing_facts
        .iter()
        .map(|(fid, _)| format!("fact:{fid}"))
        .collect();

    Some(StructuredAggregate {
        key_hash,
        citation,
        text,
        contributing_fact_ids,
        total_rows: assembled.rows.len(),
        scoped_rows: deltas.len(),
        partial_series: fetch_truncated || !assembled.warnings.is_empty(),
        estimated_tokens: est,
    })
}

#[cfg(test)]
mod sec_hardening_tests {
    use super::*;

    #[test]
    fn cand001_overlap_windowing_parity_and_linear_perf() {
        // Exact boundary checks: 15 (below min), 16 (min), 512 (max), 513 (capped at 512).
        let base_15 = "a".repeat(15);
        assert_eq!(longest_suffix_prefix_overlap_chars(&base_15, &base_15), 0);

        let base_16 = "b".repeat(16);
        assert_eq!(longest_suffix_prefix_overlap_chars(&base_16, &base_16), 16);

        let base_512 = "c".repeat(512);
        let a_512 = format!("{}{}", "x".repeat(5000), base_512);
        let b_512 = format!("{}{}", base_512, "y".repeat(5000));
        assert_eq!(longest_suffix_prefix_overlap_chars(&a_512, &b_512), 512);

        let base_513 = "d".repeat(513);
        let a_513 = format!("{}{}", "x".repeat(5000), base_513);
        let b_513 = format!("{}{}", base_513, "y".repeat(5000));
        assert_eq!(longest_suffix_prefix_overlap_chars(&a_513, &b_513), 512);

        // Multi-byte UTF-8 overlap returns byte length in `b`.
        let uni = "é".repeat(24);
        let ua = format!("prefix-{uni}");
        let ub = format!("{uni}-suffix");
        assert_eq!(longest_suffix_prefix_overlap_chars(&ua, &ub), uni.len());

        // Performance check: 200 sequential chunks x 4 KiB must finish well under 1s.
        let mut buf = "z".repeat(4096);
        let ov = "0123456789abcdef0123456789abcdef"; // 32 chars
        let chunk = format!("{}{}", ov, "k".repeat(4064));
        let start = std::time::Instant::now();
        for _ in 0..200 {
            let cut = longest_suffix_prefix_overlap_chars(&buf, &chunk);
            buf.push_str(&chunk[cut..]);
        }
        assert!(start.elapsed().as_millis() < 1000, "overlap took {:?}", start.elapsed());
    }
}
