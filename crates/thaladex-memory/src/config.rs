use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub vault_root: PathBuf,
    #[serde(default)]
    pub code_roots: Vec<PathBuf>,
    pub state_root: PathBuf,
    pub model: String,
    #[serde(default = "default_chunk_tokens")]
    pub max_chunk_tokens: usize,
    #[serde(default = "default_overlap")]
    pub chunk_overlap_tokens: usize,
    pub endpoints: Vec<String>,
    #[serde(default)]
    pub allowed_embedding_hosts: Vec<String>,
    #[serde(default)]
    pub allow_insecure_http_hosts: Vec<String>,
    #[serde(default = "default_page_bytes")]
    pub max_page_bytes: u64,
    #[serde(default = "default_index_bytes")]
    pub max_index_bytes: u64,
    #[serde(default = "default_snapshot_files")]
    pub max_snapshot_files: usize,
    #[serde(default = "default_max_vault_entries")]
    pub max_vault_entries: usize,
    pub api_key_env: Option<String>,
    pub timeout_ms: u64,
    pub hourly_seconds: u64,
    pub bind: SocketAddr,
    #[serde(default = "default_max_concurrent_http_requests")]
    pub max_concurrent_http_requests: usize,
    #[serde(default = "default_max_http_connections")]
    pub max_http_connections: usize,
    #[serde(default = "default_http_request_timeout_secs")]
    pub http_request_timeout_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_model: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        let max_c = default_chunk_tokens();
        let ov_c = default_overlap();
        Self {
            vault_root: PathBuf::from("./vault"),
            code_roots: Vec::new(),
            state_root: PathBuf::from("./state"),
            model: "nomic-embed-text".into(),
            max_chunk_tokens: max_c,
            chunk_overlap_tokens: ov_c,
            endpoints: Vec::new(),
            allowed_embedding_hosts: Vec::new(),
            allow_insecure_http_hosts: Vec::new(),
            max_page_bytes: default_page_bytes(),
            max_index_bytes: default_index_bytes(),
            max_snapshot_files: default_snapshot_files(),
            max_vault_entries: default_max_vault_entries(),
            api_key_env: None,
            timeout_ms: 2_000,
            hourly_seconds: 3_600,
            bind: "127.0.0.1:5890".parse().expect("valid loopback addr"),
            max_concurrent_http_requests: default_max_concurrent_http_requests(),
            max_http_connections: default_max_http_connections(),
            http_request_timeout_secs: default_http_request_timeout_secs(),
            rerank_endpoint: None,
            rerank_model: None,
        }
    }
}
pub fn default_max_vault_entries() -> usize {
    100_000
}
pub fn default_max_http_connections() -> usize {
    128
}
pub fn default_max_concurrent_http_requests() -> usize {
    16
}
pub fn default_http_request_timeout_secs() -> u64 {
    30
}
pub fn default_page_bytes() -> u64 {
    2 * 1024 * 1024
}
pub fn default_index_bytes() -> u64 {
    64 * 1024 * 1024
}
pub fn default_snapshot_files() -> usize {
    10_000
}
pub fn default_chunk_tokens() -> usize {
    200
}
pub fn default_overlap() -> usize {
    20
}
impl Config {
    pub(crate) fn absolute_code_roots(&self) -> Result<Vec<PathBuf>> {
        let mut roots = self
            .code_roots
            .iter()
            .map(std::path::absolute)
            .collect::<std::io::Result<Vec<_>>>()?;
        roots.sort();
        Ok(roots)
    }

    pub fn validate_endpoint(&self, endpoint: &str) -> Result<()> {
        self.validate_service_endpoint(endpoint, "/v1/embeddings")
    }

    pub fn validate_rerank_endpoint(&self, endpoint: &str) -> Result<()> {
        self.validate_service_endpoint(endpoint, "/v1/rerank")
    }

    fn validate_service_endpoint(&self, endpoint: &str, expected_path: &str) -> Result<()> {
        let url = reqwest::Url::parse(endpoint)?;
        ensure!(
            matches!(url.scheme(), "http" | "https") && url.path() == expected_path,
            "invalid service endpoint path"
        );
        ensure!(
            url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none(),
            "endpoint credentials, query and fragment forbidden"
        );
        let host = url.host_str().context("endpoint host required")?;
        ensure!(
            !host.starts_with("169.254.")
                && !host.eq_ignore_ascii_case("metadata.google.internal")
                && !host.eq_ignore_ascii_case("instance-data")
                && !host.contains("169.254.169.254"),
            "cloud metadata endpoints forbidden"
        );
        let loopback = matches!(host, "localhost" | "127.0.0.1" | "[::1]");
        ensure!(
            loopback
                || self
                    .allowed_embedding_hosts
                    .iter()
                    .any(|h| h.eq_ignore_ascii_case(host)),
            "service host not allowed"
        );
        ensure!(
            loopback
                || url.scheme() == "https"
                || self
                    .allow_insecure_http_hosts
                    .iter()
                    .any(|h| h.eq_ignore_ascii_case(host)),
            "non-loopback HTTP requires explicit opt-in"
        );
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read_to_string(path).context("read configuration")?;
        let config: Self = if path.extension().is_some_and(|s| s == "json") {
            serde_json::from_str(&bytes)?
        } else {
            toml::from_str(&bytes)?
        };
        config.validate()?;
        Ok(config)
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.code_roots.len() <= self.max_vault_entries.min(100_000),
            "too many code roots"
        );
        ensure!(
            self.max_chunk_tokens > 0
                && self.max_chunk_tokens <= 8192
                && self.chunk_overlap_tokens < self.max_chunk_tokens,
            "invalid chunk budget"
        );
        ensure!(
            (1..=256).contains(&self.max_concurrent_http_requests),
            "max_concurrent_http_requests must be in 1..=256"
        );
        ensure!(
            (1..=1024).contains(&self.max_http_connections),
            "max_http_connections must be in 1..=1024"
        );
        ensure!(
            (1..=1_000_000).contains(&self.max_vault_entries),
            "max_vault_entries must be in 1..=1000000"
        );
        ensure!(
            (1..=300).contains(&self.http_request_timeout_secs),
            "http_request_timeout_secs must be in 1..=300"
        );
        ensure!(self.bind.ip().is_loopback(), "bind must be loopback");
        ensure!(!self.model.trim().is_empty(), "model is required");
        ensure!(
            self.timeout_ms > 0 && self.hourly_seconds > 0,
            "intervals must be positive"
        );
        ensure!(
            self.max_page_bytes > 0
                && self.max_page_bytes < u64::MAX
                && self.max_index_bytes > 0
                && self.max_index_bytes < u64::MAX
                && self.max_snapshot_files > 0,
            "read limits must be positive and bounded"
        );
        for endpoint in &self.endpoints {
            self.validate_endpoint(endpoint)?;
        }
        Ok(())
    }
}
