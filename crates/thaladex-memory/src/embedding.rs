use crate::{config::Config, index::open_state_file, search::validate_query};
use anyhow::Result;
use serde::Deserialize;
use serde_json::json;
use std::{
    fs::File,
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

const EMBED_HTTP_BATCH_SIZE: usize = 16;

static SHARED_EMBED_CLIENT: OnceLock<Option<reqwest::blocking::Client>> = OnceLock::new();

fn shared_embed_client() -> Option<&'static reqwest::blocking::Client> {
    SHARED_EMBED_CLIENT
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

/// Shared by HTTP and MCP processes using the same private state directory.
pub const MAX_CONCURRENT_EMBEDDING_QUERIES: usize = 2;

#[derive(Debug)]
pub(crate) struct QueryBusy;
impl std::fmt::Display for QueryBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("embedding query capacity exhausted")
    }
}
impl std::error::Error for QueryBusy {}

// A bounded, cross-process semaphore. Each exclusively locked file is an
// owned permit, automatically released when the handle closes (or process
// exits). Never wait for a slot or replace/delete a lock file.
pub(crate) fn try_query_permit(state: &Path) -> Result<File> {
    for slot in 0..MAX_CONCURRENT_EMBEDDING_QUERIES {
        let file = open_state_file(state, &format!("query-{slot}.lock"), true)?;
        match fs2::FileExt::try_lock_exclusive(&file) {
            Ok(()) => return Ok(file),
            Err(err) if err.kind() == fs2::lock_contended_error().kind() => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Err(QueryBusy.into())
}


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarKind {
    Embeddings,
    Rerank,
    Llm,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum ObservedHealth {
    #[default]
    Unknown,
    Healthy,
    Degraded,
}

#[derive(Debug, Clone, Copy, Default)]
struct SidecarState {
    embeddings: ObservedHealth,
    rerank: ObservedHealth,
    llm: ObservedHealth,
}

const MAX_HEALTH_STATES: usize = 64;

static SIDECAR_HEALTH: OnceLock<
    Mutex<std::collections::HashMap<std::path::PathBuf, SidecarState>>,
> = OnceLock::new();

fn sidecar_health_map()
-> &'static Mutex<std::collections::HashMap<std::path::PathBuf, SidecarState>> {
    SIDECAR_HEALTH.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// Record the latest observed health of an optional sidecar for `state_root`.
pub fn record_sidecar_health(state_root: &Path, kind: SidecarKind, healthy: bool) {
    let observed = if healthy {
        ObservedHealth::Healthy
    } else {
        ObservedHealth::Degraded
    };
    if let Ok(mut map) = sidecar_health_map().lock() {
        if map.len() >= MAX_HEALTH_STATES && !map.contains_key(state_root) {
            map.clear();
        }
        let entry = map.entry(state_root.to_path_buf()).or_default();
        match kind {
            SidecarKind::Embeddings => entry.embeddings = observed,
            SidecarKind::Rerank => entry.rerank = observed,
            SidecarKind::Llm => entry.llm = observed,
        }
    }
}

fn observed_label(configured: bool, observed: ObservedHealth) -> &'static str {
    if !configured {
        return "unconfigured";
    }
    match observed {
        ObservedHealth::Unknown => "configured",
        ObservedHealth::Healthy => "healthy",
        ObservedHealth::Degraded => "degraded",
    }
}

/// Non-blocking service and sidecar health summary for `GET /health`.
/// Exposes only static status labels and package version (never URLs, hosts,
/// filesystem paths, or raw error strings).
pub fn sidecar_health_report(config: &Config) -> serde_json::Value {
    let snapshot = sidecar_health_map()
        .lock()
        .ok()
        .and_then(|map| map.get(&config.state_root).copied())
        .unwrap_or_default();
    let embeddings = observed_label(!config.endpoints.is_empty(), snapshot.embeddings);
    let rerank = observed_label(
        config
            .rerank_endpoint
            .as_deref()
            .is_some_and(|ep| !ep.trim().is_empty()),
        snapshot.rerank,
    );
    let llm = observed_label(
        config
            .llm_endpoint
            .as_deref()
            .is_some_and(|ep| !ep.trim().is_empty()),
        snapshot.llm,
    );
    let degraded = embeddings == "degraded" || rerank == "degraded" || llm == "degraded";
    json!({
        "status": "ok",
        "service": "thaladex-memory",
        "version": env!("CARGO_PKG_VERSION"),
        "degraded": degraded,
        "sidecars": {
            "embeddings": embeddings,
            "rerank": rerank,
            "llm": llm,
        }
    })
}

type QueryCache = Arc<Mutex<Option<(String, Vec<f32>)>>>;

#[derive(Clone)]
pub struct Embedder {
    client: reqwest::blocking::Client,
    config: Config,
    last_query: QueryCache,
}
#[derive(Deserialize)]
struct Response {
    data: Vec<Item>,
    model: Option<String>,
}
#[derive(Deserialize)]
struct Item {
    #[serde(default)]
    index: Option<usize>,
    embedding: Vec<f32>,
}
impl Embedder {
    pub fn new(config: &Config) -> Result<Self> {
        config.validate()?;
        let client = if let Some(shared) = shared_embed_client() {
            shared.clone()
        } else {
            reqwest::blocking::Client::builder()
                .no_proxy()
                .tcp_nodelay(true)
                .redirect(reqwest::redirect::Policy::none())
                .build()?
        };
        Ok(Self {
            client,
            config: config.clone(),
            last_query: Arc::new(Mutex::new(None)),
        })
    }
    /// Query-only admission. Hold the permit across all endpoint fallback
    /// attempts, even if an outer HTTP request times out.
    pub fn has_endpoints(&self) -> bool {
        !self.config.endpoints.is_empty()
    }

    pub fn model(&self) -> &str {
        self.config.model.trim()
    }

    /// Return the query vector cached from the most recent `embed_query` call on
    /// this instance if it matches `query`.
    pub fn cached_query_vector(&self, query: &str) -> Option<Vec<f32>> {
        let guard = self.last_query.lock().ok()?;
        let (cached_query, vec) = guard.as_ref()?;
        (cached_query == query).then(|| vec.clone())
    }

    pub fn embed_query(&self, query: &str, dimension: Option<usize>) -> Result<Option<Vec<f32>>> {
        validate_query(query)?;
        if self.config.endpoints.is_empty() {
            return Ok(None);
        }
        if let Ok(guard) = self.last_query.lock()
            && let Some((cached_query, vec)) = guard.as_ref()
            && cached_query == query
            && dimension.is_none_or(|d| d == vec.len())
        {
            return Ok(Some(vec.clone()));
        }
        let _permit = try_query_permit(&self.config.state_root)?;
        let vector = self.embed(query, dimension);
        if let Some(ref v) = vector
            && let Ok(mut guard) = self.last_query.lock()
        {
            *guard = Some((query.to_string(), v.clone()));
        }
        Ok(vector)
    }

    /// Fail closed to keyword retrieval on transport, schema, model or dimension errors.
    pub fn embed(&self, text: &str, dimension: Option<usize>) -> Option<Vec<f32>> {
        if self.config.endpoints.is_empty() {
            return None;
        }
        for endpoint in &self.config.endpoints {
            if self.config.validate_endpoint(endpoint).is_err() {
                continue;
            }
            let mut request = self
                .client
                .post(endpoint)
                .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
                .json(&json!({"model":self.config.model,"input":text}));
            if let Some(key) = self
                .config
                .api_key_env
                .as_ref()
                .and_then(|k| std::env::var(k).ok())
            {
                request = request.bearer_auth(key);
            }
            let response = request.send().and_then(|r| r.error_for_status());
            let Ok(response) = response else { continue };
            if response.content_length().is_some_and(|n| n > 8_000_000) {
                continue;
            }
            use std::io::Read;
            let mut bytes = Vec::new();
            if response.take(8_000_001).read_to_end(&mut bytes).is_err() || bytes.len() > 8_000_000
            {
                continue;
            }
            let Ok(mut payload) = serde_json::from_slice::<Response>(&bytes) else {
                continue;
            };
            if payload.data.len() != 1 || payload.model.is_some_and(|m| m != self.config.model) {
                continue;
            }
            let vector = payload.data.remove(0).embedding;
            if vector.is_empty()
                || vector.iter().any(|x| !x.is_finite())
                || vector.iter().all(|x| *x == 0.0)
                || dimension.is_some_and(|d| d != vector.len())
            {
                continue;
            }
            record_sidecar_health(&self.config.state_root, SidecarKind::Embeddings, true);
            return Some(vector);
        }
        record_sidecar_health(&self.config.state_root, SidecarKind::Embeddings, false);
        None
    }

    /// Batch-embed texts in chunks of 16 over OpenAI-compatible `/v1/embeddings`
    /// array input, falling back cleanly to single-item `embed` if an endpoint
    /// does not support array inputs. Preserves all SSRF, size, and dimension guards.
    pub fn embed_batch(&self, texts: &[&str], mut dimension: Option<usize>) -> Vec<Option<Vec<f32>>> {
        if texts.is_empty() || self.config.endpoints.is_empty() {
            return vec![None; texts.len()];
        }
        let mut out: Vec<Option<Vec<f32>>> = Vec::with_capacity(texts.len());
        let batch_timeout = std::time::Duration::from_millis(self.config.timeout_ms.max(10_000));

        for chunk in texts.chunks(EMBED_HTTP_BATCH_SIZE) {
            if chunk.len() == 1 {
                let v = self.embed(chunk[0], dimension);
                if let Some(ref vec) = v {
                    dimension = Some(vec.len());
                }
                out.push(v);
                continue;
            }
            let mut batch_result: Option<Vec<Vec<f32>>> = None;
            for endpoint in &self.config.endpoints {
                if self.config.validate_endpoint(endpoint).is_err() {
                    continue;
                }
                let mut request = self
                    .client
                    .post(endpoint)
                    .timeout(batch_timeout)
                    .json(&json!({"model": self.config.model, "input": chunk}));
                if let Some(key) = self
                    .config
                    .api_key_env
                    .as_ref()
                    .and_then(|k| std::env::var(k).ok())
                {
                    request = request.bearer_auth(key);
                }
                let Ok(response) = request.send().and_then(|r| r.error_for_status()) else {
                    continue;
                };
                if response.content_length().is_some_and(|n| n > 8_000_000) {
                    continue;
                }
                use std::io::Read;
                let mut bytes = Vec::new();
                if response.take(8_000_001).read_to_end(&mut bytes).is_err()
                    || bytes.len() > 8_000_000
                {
                    continue;
                }
                let Ok(mut payload) = serde_json::from_slice::<Response>(&bytes) else {
                    continue;
                };
                if payload.data.len() != chunk.len()
                    || payload.model.is_some_and(|m| m != self.config.model)
                {
                    continue;
                }
                if payload.data.iter().all(|it| it.index.is_some()) {
                    payload.data.sort_by_key(|it| it.index.unwrap_or(usize::MAX));
                }
                let mut parsed: Vec<Vec<f32>> = Vec::with_capacity(chunk.len());
                let mut expected_dim = dimension;
                let mut valid = true;
                for item in payload.data {
                    let v = item.embedding;
                    if v.is_empty()
                        || v.iter().any(|x| !x.is_finite())
                        || v.iter().all(|x| *x == 0.0)
                        || expected_dim.is_some_and(|d| d != v.len())
                    {
                        valid = false;
                        break;
                    }
                    expected_dim = Some(v.len());
                    parsed.push(v);
                }
                if valid && parsed.len() == chunk.len() {
                    dimension = expected_dim;
                    batch_result = Some(parsed);
                    break;
                }
            }

            if let Some(vecs) = batch_result {
                record_sidecar_health(&self.config.state_root, SidecarKind::Embeddings, true);
                for v in vecs {
                    out.push(Some(v));
                }
            } else {
                let mut consecutive_failures = 0usize;
                for &text in chunk {
                    if consecutive_failures >= 3 {
                        out.push(None);
                        continue;
                    }
                    if let Some(v) = self.embed(text, dimension) {
                        dimension = Some(v.len());
                        out.push(Some(v));
                        consecutive_failures = 0;
                    } else {
                        out.push(None);
                        consecutive_failures += 1;
                    }
                }
            }
        }
        out
    }

    /// Batch-embed with bounded retry on transient `None` or partial batch drops.
    ///
    /// - When no endpoints are configured (`!has_endpoints()`), returns `(vec![None; len], 0)`
    ///   immediately with zero sleeps or HTTP probes so intentional pure-lexical mode has
    ///   zero overhead.
    /// - When the initial pass produces `0` vectors across all inputs, performs at most one
    ///   short single-item liveness probe (`15 ms` backoff); if that probe also returns `None`,
    ///   treats the embedder sidecar as offline and degrades immediately without spinning.
    /// - When the embedder is online (partial success or probe recovery), retries only the
    ///   still-missing indices up to 2 bounded passes (`15 ms`, `35 ms` backoff).
    pub fn embed_batch_with_retry(
        &self,
        texts: &[&str],
        mut dimension: Option<usize>,
    ) -> (Vec<Option<Vec<f32>>>, usize) {
        if texts.is_empty() || self.config.endpoints.is_empty() {
            return (vec![None; texts.len()], 0);
        }
        let mut out = self.embed_batch(texts, dimension);
        if let Some(v) = out.iter().flatten().next() {
            dimension = Some(v.len());
        }
        let mut missing: Vec<usize> = out
            .iter()
            .enumerate()
            .filter_map(|(i, mv)| mv.is_none().then_some(i))
            .collect();
        if missing.is_empty() {
            return (out, 0);
        }

        let mut recovered = 0usize;
        if missing.len() == texts.len() {
            std::thread::sleep(std::time::Duration::from_millis(15));
            let first_idx = missing[0];
            if let Some(v) = self.embed(texts[first_idx], dimension) {
                dimension = Some(v.len());
                out[first_idx] = Some(v);
                recovered += 1;
                missing.remove(0);
            } else {
                // Endpoint is offline/unreachable; fail fast to lexical fallback.
                return (out, 0);
            }
        }

        const BACKOFF_MS: [u64; 2] = [15, 35];
        for &delay_ms in &BACKOFF_MS {
            if missing.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            let retry_texts: Vec<&str> = missing.iter().map(|&idx| texts[idx]).collect();
            let retry_vecs = self.embed_batch(&retry_texts, dimension);
            let mut next_missing = Vec::new();
            let mut pass_progress = 0usize;
            for (orig_idx, maybe_v) in missing.into_iter().zip(retry_vecs) {
                if let Some(v) = maybe_v {
                    dimension = Some(v.len());
                    out[orig_idx] = Some(v);
                    recovered += 1;
                    pass_progress += 1;
                } else {
                    next_missing.push(orig_idx);
                }
            }
            missing = next_missing;
            if pass_progress == 0 && !missing.is_empty() {
                // Try one final per-item pass on up to 4 stragglers before stopping.
                for orig_idx in missing.into_iter().take(4) {
                    if let Some(v) = self.embed(texts[orig_idx], dimension) {
                        dimension = Some(v.len());
                        out[orig_idx] = Some(v);
                        recovered += 1;
                    }
                }
                break;
            }
        }

        (out, recovered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_semaphore_is_bounded_and_releases_permits() {
        let state = tempfile::tempdir().unwrap();
        let permits: Vec<_> = (0..MAX_CONCURRENT_EMBEDDING_QUERIES)
            .map(|_| try_query_permit(state.path()).unwrap())
            .collect();
        assert!(
            try_query_permit(state.path())
                .unwrap_err()
                .is::<QueryBusy>()
        );
        drop(permits);
        assert!(try_query_permit(state.path()).is_ok());
    }

    #[test]
    fn embed_batch_sorts_by_index_and_validates_dims() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            // Return out-of-order index entries to verify sorting by index
            let body = r#"{"model":"bge-small","data":[{"index":1,"embedding":[0.0,1.0,0.0]},{"index":0,"embedding":[1.0,0.0,0.0]}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });
        let tmp = tempfile::tempdir().unwrap();
        let cfg = Config {
            vault_root: tmp.path().to_path_buf(),
            state_root: tmp.path().to_path_buf(),
            model: "bge-small".into(),
            endpoints: vec![format!("http://{addr}/v1/embeddings")],
            ..Config::default()
        };
        let emb = Embedder::new(&cfg).unwrap();
        let res = emb.embed_batch(&["first", "second"], Some(3));
        handle.join().unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].as_deref(), Some(&[1.0, 0.0, 0.0][..]));
        assert_eq!(res[1].as_deref(), Some(&[0.0, 1.0, 0.0][..]));
    }

}
