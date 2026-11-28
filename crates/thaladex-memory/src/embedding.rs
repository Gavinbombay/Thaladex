use crate::{config::Config, index::open_state_file, search::validate_query};
use anyhow::Result;
use serde::Deserialize;
use serde_json::json;
use std::{
    fs::File,
    path::Path,
    sync::{Arc, Mutex},
};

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
    embedding: Vec<f32>,
}
impl Embedder {
    pub fn new(config: &Config) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            client: reqwest::blocking::Client::builder()
                .no_proxy()
                .timeout(std::time::Duration::from_millis(config.timeout_ms))
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            config: config.clone(),
            last_query: Arc::new(Mutex::new(None)),
        })
    }
    /// Query-only admission. Hold the permit across all endpoint fallback
    /// attempts, even if an outer HTTP request times out.
    pub fn has_endpoints(&self) -> bool {
        !self.config.endpoints.is_empty()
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
        for endpoint in &self.config.endpoints {
            if self.config.validate_endpoint(endpoint).is_err() {
                continue;
            }
            let mut request = self
                .client
                .post(endpoint)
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
            return Some(vector);
        }
        None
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
}
