use crate::config::Config;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::Read;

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
/// blocked by host allowlist, offline, or malformed, preserving Stage-1 RRF order.
pub fn rerank_documents(
    config: &Config,
    endpoint: Option<&str>,
    model: &str,
    query: &str,
    documents: &[String],
    top_n: usize,
) -> Option<Vec<RerankCandidate>> {
    let ep = endpoint.filter(|s| !s.trim().is_empty())?;
    if documents.is_empty() || config.validate_rerank_endpoint(ep).is_err() {
        return None;
    }
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_millis(config.timeout_ms))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .ok()?;

    let mut req = client.post(ep).json(&json!({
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

    let resp = req.send().and_then(|r| r.error_for_status()).ok()?;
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
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reranker_fails_open_when_unconfigured_or_untrusted() {
        let cfg = Config::default();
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
    }
}
