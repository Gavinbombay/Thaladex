use crate::config::Config;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashSet;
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
}
