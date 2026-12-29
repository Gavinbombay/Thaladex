use crate::{
    chunk::Kind,
    config::Config,
    embedding::Embedder,
    index::{Index, Page},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

pub const MAX_QUERY_CHARS: usize = 8192;

pub fn validate_query(query: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        query.chars().take(MAX_QUERY_CHARS + 1).count() <= MAX_QUERY_CHARS,
        "search query exceeds {MAX_QUERY_CHARS} characters"
    );
    Ok(())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return 0.0;
    }
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b)).max(f64::EPSILON)
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum KindFilter {
    #[default]
    All,
    Vault,
    Code,
}
impl KindFilter {
    fn matches(self, kind: Kind) -> bool {
        matches!(
            (self, kind),
            (Self::All, _) | (Self::Vault, Kind::Vault) | (Self::Code, Kind::Code)
        )
    }
}

fn rank_order(a: &(usize, f64), b: &(usize, f64)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

fn edge_priority(kind: &str) -> u8 {
    match kind {
        "superseded_by" | "supersedes" => 0,
        "conflicts_with" => 1,
        _ => 2,
    }
}

/// BM25 and cosine are ranked independently, then fused by reciprocal rank.
/// Preserve the original public all-source search entry point.
pub fn search(
    index: &Index,
    embedder: &Embedder,
    query: &str,
    limit: usize,
) -> anyhow::Result<Value> {
    search_filtered(index, embedder, query, limit, KindFilter::All)
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    #[default]
    Hybrid,
    Lexical,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct SearchOptions {
    #[serde(default)]
    pub kind: KindFilter,
    #[serde(default)]
    pub mode: SearchMode,
    #[serde(default)]
    pub layer: Option<String>,
    #[serde(default)]
    pub corpus: Option<String>,
    #[serde(default)]
    pub rerank_mode: Option<crate::config::RerankMode>,
}

pub fn search_filtered(
    index: &Index,
    embedder: &Embedder,
    query: &str,
    limit: usize,
    kind: KindFilter,
) -> anyhow::Result<Value> {
    search_with_options(
        index,
        embedder,
        query,
        limit,
        &SearchOptions {
            kind,
            mode: SearchMode::default(),
            layer: None,
            corpus: None,
            rerank_mode: None,
        },
    )
}

pub fn search_with_options(
    index: &Index,
    embedder: &Embedder,
    query: &str,
    limit: usize,
    opts: &SearchOptions,
) -> anyhow::Result<Value> {
    let query_vector = if opts.mode == SearchMode::Lexical { None } else { embedder.embed_query(query, index.dimension)? };
    Ok(search_with_vector(
        index,
        None,
        query,
        query_vector.as_deref(),
        embedder.has_endpoints(),
        limit,
        opts,
    ))
}

pub fn search_with_config(
    index: &Index,
    config: &Config,
    embedder: &Embedder,
    query: &str,
    limit: usize,
    opts: &SearchOptions,
) -> anyhow::Result<Value> {
    let query_vector = if opts.mode == SearchMode::Lexical { None } else { embedder.embed_query(query, index.dimension)? };
    Ok(search_with_vector(
        index,
        Some(config),
        query,
        query_vector.as_deref(),
        embedder.has_endpoints(),
        limit,
        opts,
    ))
}

fn matches_corpus(path: &str, corpus: Option<&str>) -> bool {
    match corpus {
        None | Some("") => true,
        Some(c) => {
            let norm = path.to_ascii_lowercase();
            let needle = c.to_ascii_lowercase();
            norm.starts_with(&format!("{needle}/"))
                || norm.contains(&format!("/{needle}/"))
                || norm == needle
        }
    }
}

struct ExpansionMeta<'a> {
    edge: &'a crate::chunk::Edge,
    hop_distance: usize,
    graph_path: &'a [String],
}

#[derive(Clone, Copy)]
struct VaultRerankScores {
    raw: f64,
    rrf_norm: f64,
    rerank_norm: f64,
    blended: f64,
}

fn search_with_vector(
    index: &Index,
    config: Option<&Config>,
    query: &str,
    query_vector: Option<&[f32]>,
    endpoints_configured: bool,
    limit: usize,
    opts: &SearchOptions,
) -> Value {
    let kind = opts.kind;
    let effective_limit = limit.min(100);
    let (mut lexical, fts_populated) = match crate::store::lexical(index, query) {
        Ok(rows) => {
            let populated = !rows.is_empty() || crate::store::fts_populated(index).unwrap_or(false);
            (rows, populated)
        }
        Err(_) => {
            crate::log::warn("search", format_args!("FTS search failed; using available vectors"));
            (vec![], false)
        }
    };
    let unfiltered_lexical_len = lexical.len();
    lexical.retain(|(i, _)| {
        let c = &index.chunks[*i];
        kind.matches(c.kind) && matches_corpus(&c.path, opts.corpus.as_deref())
    });
    let mut semantic: Vec<_> = index
        .chunks
        .iter()
        .enumerate()
        .filter(|(_, p)| kind.matches(p.kind) && matches_corpus(&p.path, opts.corpus.as_deref()))
        .filter_map(|(i, p)| Some((i, cosine(p.vector.as_ref()?, query_vector?))))
        .filter(|(_, s)| s.is_finite() && *s > 0.0)
        .collect();
    lexical.sort_by(rank_order);
    semantic.sort_by(rank_order);
    let mut fused = reciprocal_rank_fusion(&lexical, &semantic);
    // Retain the existing Vault-specific priority and graph semantics, without
    // imposing Markdown salience or frontmatter on source code.
    let pages: HashMap<_, _> = index
        .pages
        .iter()
        .filter(|p| p.kind == Kind::Vault)
        .map(|p| (p.path.as_str(), p))
        .collect();
    let mut weights = HashMap::new();
    for (i, score) in &mut fused {
        let chunk = &index.chunks[*i];
        if let Some(page) = pages.get(chunk.path.as_str()) {
            *score *= *weights
                .entry(page.path.as_str())
                .or_insert_with(|| salience(index, page));
        }
    }
    fused.sort_by(rank_order);
    let fused_total_count = fused.len();

    let rerank_cfg = config.filter(|c| {
        c.effective_rerank_mode(opts.rerank_mode) != crate::config::RerankMode::Off
            && c.rerank_blend_weight() > 0.0
    });
    let (primary, reranked): (Vec<(usize, f64, Option<VaultRerankScores>)>, bool) =
        if let Some(cfg) = rerank_cfg
            && effective_limit > 0
            && fused.len() > 1
        {
            let default_overfetch = effective_limit
                .saturating_mul(3)
                .clamp(10, crate::rerank::MAX_RERANK_CANDIDATES);
            let overfetch =
                crate::rerank::effective_rerank_limit(cfg, fused.len(), default_overfetch);
            let candidates: Vec<(usize, f64)> = fused.into_iter().take(overfetch).collect();
            let docs: Vec<String> = candidates
                .iter()
                .map(|(i, _)| {
                    let c = &index.chunks[*i];
                    crate::chunk::contextual_breadcrumb(&c.path, &c.heading_path, &c.text)
                })
                .collect();
            if let Some(ranked) = crate::rerank::rerank_documents_with_mode(
                cfg,
                query,
                &docs,
                effective_limit,
                opts.rerank_mode,
            ) {
                let stage1_scores: Vec<f64> = candidates.iter().map(|(_, s)| *s).collect();
                let rrf_norms = crate::memory::min_max_normalize(&stage1_scores);
                let raw_rerank_scores: Vec<f64> = ranked.iter().map(|c| c.score).collect();
                let rerank_norms = crate::memory::min_max_normalize(&raw_rerank_scores);
                let w = cfg.rerank_blend_weight();

                let mut ordered = Vec::with_capacity(effective_limit.min(candidates.len()));
                let mut used = HashSet::with_capacity(ranked.len());
                for (r_idx, cand) in ranked.into_iter().enumerate() {
                    if ordered.len() >= effective_limit {
                        break;
                    }
                    if used.insert(cand.index) {
                        let (chunk_idx, rrf_score) = candidates[cand.index];
                        let rrf_norm = rrf_norms[cand.index];
                        let rerank_norm = rerank_norms[r_idx];
                        let blended = w * rerank_norm + (1.0 - w) * rrf_norm;
                        ordered.push((
                            chunk_idx,
                            rrf_score,
                            Some(VaultRerankScores {
                                raw: cand.score,
                                rrf_norm,
                                rerank_norm,
                                blended,
                            }),
                        ));
                    }
                }
                for (idx, &(chunk_idx, rrf_score)) in candidates.iter().enumerate() {
                    if ordered.len() >= effective_limit {
                        break;
                    }
                    if used.insert(idx) {
                        ordered.push((chunk_idx, rrf_score, None));
                    }
                }
                (ordered, true)
            } else {
                (
                    candidates
                        .into_iter()
                        .take(effective_limit)
                        .map(|(i, s)| (i, s, None))
                        .collect(),
                    false,
                )
            }
        } else {
            (
                fused
                    .into_iter()
                    .take(effective_limit)
                    .map(|(i, s)| (i, s, None))
                    .collect(),
                false,
            )
        };

    let lexical_chunks: HashSet<usize> = lexical.iter().map(|(i, _)| *i).collect();
    let top_vault_score = primary
        .iter()
        .filter(|(i, _, _)| index.chunks[*i].kind == Kind::Vault)
        .map(|(_, score, _)| *score)
        .fold(0.0_f64, f64::max);

    // In hybrid/vector mode, dense cosine similarity scores almost every page > 0.0.
    // Concentrate PPR seeding on strong Stage-1 anchor hits (lexical matches or top
    // high-score anchors) so weak dense tail distractors neither dilute PPR mass nor
    // push multi-hop PPR neighbors past top-K.
    let mut strong_primary: Vec<(usize, f64, Option<VaultRerankScores>)> =
        Vec::with_capacity(primary.len());
    let mut weak_tail: Vec<(usize, f64, Option<VaultRerankScores>)> = Vec::new();
    let mut ordered_seeds: Vec<&str> = Vec::new();
    let mut seed_paths: HashSet<&str> = HashSet::new();
    let mut seed_weights: HashMap<String, f64> = HashMap::new();
    let mut saw_vault_anchor = false;

    for &(i, score, rerank_score) in &primary {
        let c = &index.chunks[i];
        let is_strong = if query_vector.is_none() || c.kind != Kind::Vault || rerank_score.is_some()
        {
            true
        } else {
            !saw_vault_anchor
                || lexical_chunks.contains(&i)
                || (top_vault_score > 0.0 && score >= top_vault_score * 0.72)
        };
        if is_strong {
            strong_primary.push((i, score, rerank_score));
            if c.kind == Kind::Vault {
                saw_vault_anchor = true;
                let within_seed_cap = query_vector.is_none() || ordered_seeds.len() < 3;
                if seed_paths.contains(c.path.as_str()) {
                    *seed_weights.entry(c.path.clone()).or_insert(0.0) += score.max(0.001);
                } else if within_seed_cap {
                    seed_paths.insert(c.path.as_str());
                    ordered_seeds.push(c.path.as_str());
                    *seed_weights.entry(c.path.clone()).or_insert(0.0) += score.max(0.001);
                }
            }
        } else {
            weak_tail.push((i, score, rerank_score));
        }
    }

    let mut results: Vec<_> = strong_primary
        .iter()
        .map(|(i, score, rerank_score)| result(index, *i, *score, None, *rerank_score))
        .collect();
    let mut emitted_vault_paths: HashSet<&str> = strong_primary
        .iter()
        .filter_map(|(i, _, _)| {
            let c = &index.chunks[*i];
            (c.kind == Kind::Vault).then_some(c.path.as_str())
        })
        .collect();

    if kind.matches(Kind::Vault) && effective_limit > 0 && !ordered_seeds.is_empty() {
        let eligible_edges: Vec<&crate::chunk::Edge> = index
            .edges
            .iter()
            .filter(|e| {
                e.source != e.target
                    && matches_corpus(&e.source, opts.corpus.as_deref())
                    && matches_corpus(&e.target, opts.corpus.as_deref())
            })
            .take(crate::ppr::MAX_PPR_EDGES)
            .collect();
        let graph_edges: Vec<(String, String)> = eligible_edges
            .iter()
            .map(|e| (e.source.clone(), e.target.clone()))
            .collect();
        let ppr_scores =
            crate::ppr::personalized_pagerank(&graph_edges, &seed_weights, 0.85, 15);
        let bfs_edges: Vec<(&str, &str, u8)> = eligible_edges
            .iter()
            .map(|e| (e.source.as_str(), e.target.as_str(), edge_priority(&e.kind)))
            .collect();
        let bfs_paths = crate::ppr::bfs_shortest_paths(&bfs_edges, &ordered_seeds);

        let mut first_vault_chunk: HashMap<&str, usize> = HashMap::new();
        for (i, c) in index.chunks.iter().enumerate() {
            if c.kind == Kind::Vault && matches_corpus(&c.path, opts.corpus.as_deref()) {
                first_vault_chunk.entry(c.path.as_str()).or_insert(i);
            }
        }

        let mut candidates: Vec<(u8, f64, usize, String, usize, crate::ppr::GraphPathInfo)> =
            Vec::new();
        for (target_path, path_info) in bfs_paths {
            if seed_paths.contains(target_path.as_str())
                || emitted_vault_paths.contains(target_path.as_str())
            {
                continue;
            }
            let Some(&chunk_idx) = first_vault_chunk.get(target_path.as_str()) else {
                continue;
            };
            let ppr_score = ppr_scores.get(&target_path).copied().unwrap_or(0.0);
            let edge = eligible_edges[path_info.incoming_edge_index];
            let tier = if path_info.hop_distance == 1 {
                edge_priority(&edge.kind)
            } else {
                2
            };
            if ppr_score <= 0.0 && tier >= 2 {
                continue;
            }
            candidates.push((
                tier,
                ppr_score,
                path_info.hop_distance,
                target_path,
                chunk_idx,
                path_info,
            ));
        }
        candidates.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        for (_, ppr_score, _, _, chunk_idx, path_info) in
            candidates.into_iter().take(effective_limit)
        {
            let edge = eligible_edges[path_info.incoming_edge_index];
            let meta = ExpansionMeta {
                edge,
                hop_distance: path_info.hop_distance,
                graph_path: &path_info.graph_path,
            };
            emitted_vault_paths.insert(index.chunks[chunk_idx].path.as_str());
            results.push(result(index, chunk_idx, ppr_score, Some(meta), None));
        }
    }

    for (i, score, rerank_score) in weak_tail {
        let c = &index.chunks[i];
        if c.kind == Kind::Vault && emitted_vault_paths.contains(c.path.as_str()) {
            continue;
        }
        results.push(result(index, i, score, None, rerank_score));
    }

    let mode = match (query_vector.is_some(), fts_populated) {
        (true, true) => "hybrid",
        (true, false) => "vector-only",
        (false, _) => "keyword-only",
    };
    let filtered_chunk_count = index
        .chunks
        .iter()
        .filter(|c| kind.matches(c.kind) && matches_corpus(&c.path, opts.corpus.as_deref()))
        .count();
    let why_empty: Option<&'static str> = if !results.is_empty() {
        None
    } else if index.chunks.is_empty() {
        Some("empty_corpus")
    } else if filtered_chunk_count == 0 {
        Some("filter_mismatch")
    } else if opts.mode == SearchMode::Lexical {
        // Lexical mode never calls the embedder, so configured endpoints are not an outage.
        Some("lexical_only_no_match")
    } else if query_vector.is_none() && endpoints_configured {
        Some("embedding_backend_offline")
    } else if query_vector.is_none() {
        Some("lexical_only_no_match")
    } else {
        Some("no_match")
    };
    let cite_chips: Vec<Value> = results
        .iter()
        .filter_map(|r| {
            let cit = r.get("citation")?.as_str()?;
            Some(json!({
                "citation": cit,
                "path": r.get("path").and_then(Value::as_str).unwrap_or(""),
                "kind": r.get("kind").and_then(Value::as_str).unwrap_or("vault"),
                "layer": opts.layer.as_deref().unwrap_or("knowledge_base"),
                "corpus": opts.corpus.as_deref().unwrap_or("default")
            }))
        })
        .collect();
    let mut completeness = crate::completeness::CompletenessReport {
        degraded: opts.mode == SearchMode::Hybrid && query_vector.is_none() && endpoints_configured,
        ..Default::default()
    };
    let mut vault_scope_excluded = unfiltered_lexical_len.saturating_sub(lexical.len());
    if results.is_empty() && vault_scope_excluded == 0 && let Some(qvec) = query_vector {
        vault_scope_excluded = index
            .chunks
            .iter()
            .filter(|p| !(kind.matches(p.kind) && matches_corpus(&p.path, opts.corpus.as_deref())))
            .filter_map(|p| Some(cosine(p.vector.as_ref()?, qvec)))
            .filter(|s| s.is_finite() && *s > 0.0)
            .count();
    }
    if results.is_empty() {
        completeness.add_exclusion("scope_filter", vault_scope_excluded);
    }
    if fused_total_count > effective_limit {
        completeness.budget_displaced_count = fused_total_count - effective_limit;
    }
    let mut total_chunks_by_path: HashMap<&str, usize> = HashMap::new();
    for ch in &index.chunks {
        *total_chunks_by_path.entry(ch.path.as_str()).or_insert(0) += 1;
    }
    let mut returned_chunks_by_path: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    let mut page_conflicts = 0usize;
    let mut sup_pages = 0usize;
    for r in &results {
        if let Some(p) = r.get("path").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            *returned_chunks_by_path.entry(p.to_string()).or_insert(0) += 1;
        }
        let has_conf = r
            .get("conflicts")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        let has_sup_edge = r
            .get("supersessions")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        if has_conf || has_sup_edge {
            page_conflicts += 1;
        }
        let m_status = r
            .get("metadata")
            .and_then(|m| m.get("status"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if matches!(m_status, "superseded" | "retired") {
            sup_pages += 1;
        }
    }
    completeness.add_contradiction("explicit_page_conflict", page_conflicts);
    completeness.add_contradiction("superseded_candidates", sup_pages);
    for (p, ret_cnt) in returned_chunks_by_path {
        if let Some(&tot_cnt) = total_chunks_by_path.get(p.as_str())
            && tot_cnt > 1
            && ret_cnt < tot_cnt
        {
            completeness
                .partial_containers
                .push(crate::completeness::PartialSourceSpan {
                    container_id: format!("vault:{p}"),
                    container_kind: "vault_page".to_string(),
                    retrieved_spans: ret_cnt,
                    total_spans: tot_cnt,
                    layer: None,
                    corpus: None,
                });
        }
    }
    completeness.finalize(!results.is_empty());
    let faux_token_budget = effective_limit.saturating_mul(96).max(256);
    crate::completeness::apply_actionable_recovery_hints(
        &mut completeness,
        faux_token_budget,
        0,
    );

    json!({
        "mode": mode,
        "model": index.model,
        "reranked": reranked,
        "why_empty": why_empty,
        "cite_chips": cite_chips,
        "results": results,
        "completeness": completeness
    })
}

fn reciprocal_rank_fusion(
    lexical: &[(usize, f64)],
    semantic: &[(usize, f64)],
) -> Vec<(usize, f64)> {
    let mut fused = HashMap::new();
    for ranking in [lexical, semantic] {
        for (rank, (i, _)) in ranking.iter().enumerate() {
            *fused.entry(*i).or_insert(0.0) += 1.0 / (60.0 + rank as f64 + 1.0);
        }
    }
    fused.into_iter().collect()
}
// Surface explicitly marked conflicting claims without pretending to adjudicate truth.
fn conflicts(page: &Page) -> Vec<Value> {
    let skip = crate::chunk::frontmatter(&page.text)
        .map(|(_, skip)| skip)
        .unwrap_or(0);
    let mut result: Vec<Value> = page
        .text
        .lines()
        .enumerate()
        .skip(skip)
        .filter(|(_, l)| {
            let lower = l.to_lowercase();
            lower.contains("conflict")
                || lower.contains("contradict")
                || lower.starts_with("<<<<<<<")
                || lower.starts_with(">>>>>>>")
        })
        .map(|(i, l)| json!({"kind":"explicit","citation":format!("{}:{}-{}",page.path,i+1,i+1),"text":l}))
        .collect();
    let line = page
        .text
        .lines()
        .position(|line| line.trim_start().starts_with("conflicts_with:"))
        .map(|i| i + 1)
        .unwrap_or(1);
    for target in crate::chunk::targets(&page.metadata.conflicts_with) {
        result.push(json!({"kind":"conflicts_with","target":target,"source":"frontmatter","citation":format!("{}:{line}-{line}",page.path)}));
    }
    result
}

fn salience(index: &Index, page: &Page) -> f64 {
    let meta = &page.metadata;
    let updated = meta
        .updated
        .as_ref()
        .and_then(|s| {
            chrono::DateTime::parse_from_rfc3339(s)
                .map(|d| d.timestamp())
                .ok()
                .or_else(|| {
                    chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
                        .ok()
                        .and_then(|d| d.and_hms_opt(0, 0, 0))
                        .map(|d| d.and_utc().timestamp())
                })
        })
        .unwrap_or(page.modified as i64);
    let age = (chrono::Utc::now().timestamp() - updated).max(0) as f64 / 86400.0;
    let priority = meta
        .salience
        .or_else(|| {
            meta.priority.as_ref().and_then(|v| {
                v.as_f64().or_else(|| {
                    v.as_str().map(|s| match s {
                        "high" => 2.0,
                        "low" => 0.5,
                        _ => 1.0,
                    })
                })
            })
        })
        .unwrap_or(1.0)
        .clamp(0.1, 5.0);
    let backlinks = index
        .edges
        .iter()
        .filter(|e| e.target == page.path)
        .map(|e| &e.source)
        .collect::<HashSet<_>>()
        .len() as f64;
    let status = if matches!(meta.status.as_deref(), Some("superseded" | "retired")) {
        0.1
    } else {
        1.0
    };
    priority * status * (0.5 + 0.5 * 2.0_f64.powf(-age / 180.0)) * (1.0 + backlinks.ln_1p() * 0.1)
}
fn result(
    index: &Index,
    i: usize,
    score: f64,
    expansion: Option<ExpansionMeta<'_>>,
    rerank_scores: Option<VaultRerankScores>,
) -> Value {
    let c = &index.chunks[i];
    let page = index
        .pages
        .iter()
        .find(|p| p.kind == Kind::Vault && p.path == c.path);
    let relationships: Vec<_> = index
        .edges
        .iter()
        .filter(|e| e.kind != "link" && (e.source == c.path || e.target == c.path))
        .collect();
    let supersessions: Vec<_> = relationships
        .iter()
        .filter(|e| matches!(e.kind.as_str(), "supersedes" | "superseded_by"))
        .collect();
    let mut obj = json!({
        "path": c.path,
        "kind": c.kind,
        "score": score,
        "citation": format!("{}:{}-{}", c.path, c.start_line, c.end_line),
        "start_line": c.start_line,
        "end_line": c.end_line,
        "heading_path": c.heading_path,
        "excerpt": c.text,
        "graph_expanded": expansion.is_some(),
        "linking_edge": expansion.as_ref().map(|e| e.edge),
        "conflicts": page.map(conflicts).unwrap_or_default(),
        "relationships": relationships,
        "supersessions": supersessions,
        "metadata": page.map(|p| &p.metadata)
    });
    if let Some(map) = obj.as_object_mut() {
        if let Some(exp) = expansion {
            map.insert("hop_distance".to_string(), json!(exp.hop_distance));
            map.insert("graph_path".to_string(), json!(exp.graph_path));
        }
        if let Some(rs) = rerank_scores {
            map.insert("rerank_score".to_string(), json!(rs.raw));
            map.insert("rrf_norm".to_string(), json!(rs.rrf_norm));
            map.insert("rerank_norm".to_string(), json!(rs.rerank_norm));
            map.insert("blended_score".to_string(), json!(rs.blended));
        }
    }
    obj
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn query_limit_counts_unicode_characters() {
        for ch in ['a', '界', '😀'] {
            assert!(validate_query(&ch.to_string().repeat(MAX_QUERY_CHARS)).is_ok());
            assert!(validate_query(&ch.to_string().repeat(MAX_QUERY_CHARS + 1)).is_err());
        }
    }

    #[test]
    fn multi_hop_ppr_expansion_retrieves_2hop_and_3hop_and_respects_corpus() {
        let dir = TempDir::new().unwrap();
        let vault = dir.path().join("vault");
        let state = dir.path().join("state");
        fs::create_dir_all(vault.join("alpha")).unwrap();
        fs::create_dir_all(vault.join("beta")).unwrap();
        fs::create_dir_all(&state).unwrap();

        fs::write(vault.join("a.md"), "# A\nseedtoken_multihop [[b]]").unwrap();
        fs::write(vault.join("b.md"), "# B\nhop one [[c]]").unwrap();
        fs::write(vault.join("c.md"), "# C\nhop two [[d]]").unwrap();
        fs::write(vault.join("d.md"), "# D\nhop three leaf").unwrap();
        fs::write(vault.join("isolated.md"), "# Isolated\nunrelated page").unwrap();

        fs::write(
            vault.join("alpha/a.md"),
            "# Alpha A\ncorpus_seed_token [next](b.md)",
        )
        .unwrap();
        fs::write(
            vault.join("alpha/b.md"),
            "# Alpha B\ninside alpha [out](../beta/outside.md)",
        )
        .unwrap();
        fs::write(vault.join("beta/outside.md"), "# Beta\noutside corpus").unwrap();

        let cfg = Config {
            vault_root: vault,
            state_root: state,
            ..Config::default()
        };
        let index = crate::index::build(&cfg).unwrap();
        let embedder = Embedder::new(&cfg).unwrap();

        let res = search_with_config(
            &index,
            &cfg,
            &embedder,
            "seedtoken_multihop",
            10,
            &SearchOptions::default(),
        )
        .unwrap();
        let lexical = search_with_config(
            &index, &cfg, &embedder, "seedtoken_multihop", 10,
            &SearchOptions { mode: SearchMode::Lexical, ..SearchOptions::default() },
        ).unwrap();
        assert_eq!(lexical["mode"], "keyword-only");
        assert!(!lexical["results"].as_array().unwrap().is_empty());
        assert_eq!(res["reranked"], false);
        let hits = res["results"].as_array().unwrap();
        assert_eq!(hits[0]["path"], "a.md");
        assert_eq!(hits[0]["graph_expanded"], false);

        let b = hits.iter().find(|h| h["path"] == "b.md").expect("1-hop b.md");
        let c = hits.iter().find(|h| h["path"] == "c.md").expect("2-hop c.md");
        let d = hits.iter().find(|h| h["path"] == "d.md").expect("3-hop d.md");
        assert!(hits.iter().all(|h| h["path"] != "isolated.md"));

        assert_eq!(b["graph_expanded"], true);
        assert_eq!(b["hop_distance"], 1);
        assert_eq!(b["graph_path"], json!(["a.md", "b.md"]));

        assert_eq!(c["graph_expanded"], true);
        assert_eq!(c["hop_distance"], 2);
        assert_eq!(c["graph_path"], json!(["a.md", "b.md", "c.md"]));

        assert_eq!(d["graph_expanded"], true);
        assert_eq!(d["hop_distance"], 3);
        assert_eq!(d["graph_path"], json!(["a.md", "b.md", "c.md", "d.md"]));

        assert!(b["score"].as_f64().unwrap() > c["score"].as_f64().unwrap());
        assert!(c["score"].as_f64().unwrap() > d["score"].as_f64().unwrap());
        assert!(d["score"].as_f64().unwrap() > 0.0);

        let corpus_res = search_with_config(
            &index,
            &cfg,
            &embedder,
            "corpus_seed_token",
            10,
            &SearchOptions {
                kind: KindFilter::Vault,
                mode: SearchMode::default(),
                layer: None,
                corpus: Some("alpha".to_string()),
                rerank_mode: None,
            },
        )
        .unwrap();
        let corpus_hits = corpus_res["results"].as_array().unwrap();
        assert!(corpus_hits.iter().any(|h| h["path"] == "alpha/a.md"));
        assert!(corpus_hits.iter().any(|h| h["path"] == "alpha/b.md" && h["hop_distance"] == 1));
        assert!(corpus_hits.iter().all(|h| h["path"] != "beta/outside.md"));
    }
}
