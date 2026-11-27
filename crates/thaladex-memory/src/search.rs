use crate::{
    chunk::Kind,
    embedding::Embedder,
    index::{Index, Page},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;

pub const MAX_QUERY_CHARS: usize = 2048;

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

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct SearchOptions {
    #[serde(default)]
    pub kind: KindFilter,
    #[serde(default)]
    pub layer: Option<String>,
    #[serde(default)]
    pub corpus: Option<String>,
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
            layer: None,
            corpus: None,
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
    let query_vector = embedder.embed_query(query, index.dimension)?;
    Ok(search_with_vector(
        index,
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
            norm.starts_with(&format!("{needle}/")) || norm.contains(&format!("/{needle}/")) || norm == needle
        }
    }
}

fn search_with_vector(
    index: &Index,
    query: &str,
    query_vector: Option<&[f32]>,
    endpoints_configured: bool,
    limit: usize,
    opts: &SearchOptions,
) -> Value {
    let kind = opts.kind;
    let (mut lexical, fts_populated) = match crate::store::lexical(index, query) {
        Ok(rows) => {
            let populated = !rows.is_empty() || crate::store::fts_populated(index).unwrap_or(false);
            (rows, populated)
        }
        Err(_) => {
            eprintln!("FTS search failed; using available vectors");
            (vec![], false)
        }
    };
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
    let primary: Vec<_> = fused.into_iter().take(limit.min(100)).collect();
    let mut results: Vec<_> = primary
        .iter()
        .map(|(i, score)| result(index, *i, *score, None))
        .collect();
    let seed_paths: std::collections::HashSet<_> = primary
        .iter()
        .map(|(i, _)| index.chunks[*i].path.as_str())
        .collect();
    let mut seed_weights = HashMap::new();
    for (i, score) in &primary {
        *seed_weights
            .entry(index.chunks[*i].path.clone())
            .or_insert(0.0) += score.max(0.001);
    }
    let graph_edges: Vec<(String, String)> = index
        .edges
        .iter()
        .map(|e| (e.source.clone(), e.target.clone()))
        .collect();
    let ppr_scores = crate::ppr::personalized_pagerank(&graph_edges, &seed_weights, 0.85, 15);
    let mut expanded = std::collections::HashSet::new();
    let mut expansion_edges: Vec<_> = index.edges.iter().collect();
    expansion_edges.sort_by_key(|e| match e.kind.as_str() {
        "superseded_by" | "supersedes" => 0,
        "conflicts_with" => 1,
        _ => 2,
    });
    for edge in expansion_edges {
        if !kind.matches(Kind::Vault) || limit == 0 {
            break;
        }
        let target = if seed_paths.contains(edge.source.as_str()) {
            &edge.target
        } else if seed_paths.contains(edge.target.as_str()) {
            &edge.source
        } else {
            continue;
        };
        if !seed_paths.contains(target.as_str())
            && let Some(i) = index
                .chunks
                .iter()
                .position(|c| c.kind == Kind::Vault && c.path == *target)
            && expanded.insert(target.clone())
        {
            results.push(result(index, i, ppr_scores.get(target).copied().unwrap_or(0.0), Some(edge)));
            if expanded.len() >= limit.min(100) {
                break;
            }
        }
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
    json!({
        "mode": mode,
        "model": index.model,
        "why_empty": why_empty,
        "cite_chips": cite_chips,
        "results": results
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
        .collect::<std::collections::HashSet<_>>()
        .len() as f64;
    let status = if matches!(meta.status.as_deref(), Some("superseded" | "retired")) {
        0.1
    } else {
        1.0
    };
    priority * status * (0.5 + 0.5 * 2.0_f64.powf(-age / 180.0)) * (1.0 + backlinks.ln_1p() * 0.1)
}
fn result(index: &Index, i: usize, score: f64, edge: Option<&crate::chunk::Edge>) -> Value {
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
    json!({"path":c.path,"kind":c.kind,"score":score,"citation":format!("{}:{}-{}",c.path,c.start_line,c.end_line),"start_line":c.start_line,"end_line":c.end_line,"heading_path":c.heading_path,"excerpt":c.text,"graph_expanded":edge.is_some(),"linking_edge":edge,"conflicts":page.map(conflicts).unwrap_or_default(),"relationships":relationships,"supersessions":supersessions,"metadata":page.map(|p|&p.metadata)})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_limit_counts_unicode_characters() {
        for ch in ['a', '界', '😀'] {
            assert!(validate_query(&ch.to_string().repeat(MAX_QUERY_CHARS)).is_ok());
            assert!(validate_query(&ch.to_string().repeat(MAX_QUERY_CHARS + 1)).is_err());
        }
    }
}
