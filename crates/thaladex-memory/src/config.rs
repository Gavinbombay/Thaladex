use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpProfile {
    #[default]
    Full,
    Lean,
}

/// Stage-2 reranker execution mode for 4-arm Rust vs. external neural ablation (`A7a` / `V05-R02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RerankMode {
    /// Disable Stage-2 reranking completely (0 HTTP calls, pure Stage-1 order).
    #[serde(alias = "none", alias = "stage1")]
    Off,
    /// Pure-Rust deterministic Stage-2 lexical/structural reranker (< 2 ms CPU, 0 VRAM).
    #[serde(alias = "rust", alias = "heuristic")]
    RustHeuristic,
    /// External HTTP POST /v1/rerank sidecar (e.g. Cadence v2.0.0 on :18629).
    #[serde(alias = "cadence", alias = "http")]
    External,
    /// Fuse RustHeuristic + External scores (with optional conditional margin skip).
    #[serde(alias = "hybrid", alias = "both")]
    Combined,
}

impl RerankMode {
    /// Parse a case-insensitive mode label (used by env/config/request overrides).
    pub fn parse_label(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "stage1" => Some(Self::Off),
            "rust_heuristic" | "rust" | "heuristic" => Some(Self::RustHeuristic),
            "external" | "cadence" | "http" => Some(Self::External),
            "combined" | "hybrid" | "both" => Some(Self::Combined),
            _ => None,
        }
    }
}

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
    #[serde(default = "default_oversized_payload_bytes")]
    pub oversized_payload_bytes: usize,
    #[serde(default = "default_max_payload_bytes")]
    pub max_payload_bytes: usize,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_candidates: Option<usize>,
    /// Weight of the normalized Stage-2 rerank score when blending with the
    /// normalized Stage-1 hybrid RRF score (`0.0..=1.0`, default `0.65`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_blend_weight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_api_key_env: Option<String>,
    #[serde(default)]
    pub mcp_profile: McpProfile,
    /// Optional Stage-2 reranker mode (`off | rust_heuristic | external | combined`).
    /// When omitted (`None`), defaults to `external` if `rerank_endpoint` is set else `off`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_mode: Option<RerankMode>,
    /// Optional decisive top-1 minus top-2 raw score margin (`0.0..=1.0`) in `combined`
    /// mode above which the external HTTP rerank call is skipped in favor of `rust_heuristic`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_conditional_margin: Option<f64>,
    /// Optional default length normalization mode for context compilation (`A6` / `V05-R01`).
    /// Overridden by `THALADEX_LENGTH_PENALTY_MODE` env var or explicit per-request value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_penalty_mode: Option<crate::compiler::LengthPenaltyMode>,
    /// Optional default context pack format when omitted from `/v1/context/compile` or MCP.
    /// Overridden by `THALADEX_DEFAULT_PACK_FORMAT` env var or explicit per-request `pack_format`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_pack_format: Option<crate::compiler::PackFormat>,
    /// Optional default per-episode smooth decay (`0.01..=1.0`, default `0.88`) when omitted
    /// from `/v1/context/compile` or MCP. Overridden by `THALADEX_DEFAULT_EPISODE_DECAY` or
    /// explicit per-request `episode_decay`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_episode_decay: Option<f64>,
    /// Optional bounded in-process `store_gen`-keyed compile LRU cache capacity (`0..=4096`).
    /// Overridden by `THALADEX_COMPILE_CACHE_ENTRIES` env var. Default `0` (disabled for
    /// 100% v0.4.0 compatibility).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compile_cache_entries: Option<usize>,
    /// Optional native Rust context proxy settings (`thaladex-memory CONFIG serve-proxy`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proxy: Option<ProxyConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proxy_reader: Option<ProxyReader>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProxyReader {
    pub reader_profile: Option<String>,
    pub reader_model: Option<String>,
    pub thinking: Option<crate::reader_state::EffectiveThinking>,
}

/// Loopback-only native context proxy options.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProxyConfig {
    #[serde(default = "default_proxy_ctx_size")]
    pub ctx_size: usize,
    #[serde(default = "default_proxy_compile_budget")]
    pub compile_budget: usize,
    #[serde(default = "default_proxy_tail_msgs")]
    pub tail_msgs: usize,
    #[serde(default = "default_proxy_tool_overhead")]
    pub tool_and_template_overhead: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_token: Option<String>,
}

fn default_proxy_ctx_size() -> usize {
    8192
}

fn default_proxy_compile_budget() -> usize {
    1200
}

fn default_proxy_tail_msgs() -> usize {
    4
}

fn default_proxy_tool_overhead() -> usize {
    256
}

impl ProxyConfig {
    pub fn validate(&self, config: &Config) -> Result<()> {
        if let Some(r) = &config.proxy_reader {
            crate::reader_state::resolve_reader_state(
                r.reader_profile.as_deref(),
                r.reader_model.as_deref(),
                r.thinking,
                None,
                None,
                None,
                None,
                self.ctx_size,
                self.tool_and_template_overhead,
                false,
            )?;
        }
        ensure!(self.ctx_size >= 512, "proxy.ctx_size must be at least 512");
        ensure!(self.compile_budget > 0, "proxy.compile_budget must be positive");
        ensure!(
            self.tail_msgs > 0 && self.tail_msgs <= 64,
            "proxy.tail_msgs must be in 1..=64"
        );
        if let Some(ref url) = self.upstream_url {
            config.validate_chat_endpoint(url)?;
        }
        if config.llm_endpoint.is_none()
            && self
                .upstream_url
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
            anyhow::bail!("proxy upstream requires proxy.upstream_url or llm_endpoint");
        }
        Ok(())
    }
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
            oversized_payload_bytes: default_oversized_payload_bytes(),
            max_payload_bytes: default_max_payload_bytes(),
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
            rerank_candidates: None,
            rerank_blend_weight: None,
            llm_endpoint: None,
            llm_model: None,
            llm_api_key_env: None,
            mcp_profile: McpProfile::Full,
            rerank_mode: None,
            rerank_conditional_margin: None,
            length_penalty_mode: None,
            default_pack_format: None,
            default_episode_decay: None,
            compile_cache_entries: None,
            proxy: None,
            proxy_reader: None,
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
pub fn default_oversized_payload_bytes() -> usize {
    16_384
}
pub fn default_max_payload_bytes() -> usize {
    10 * 1024 * 1024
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
    /// Effective RRF + rerank blend weight (`rerank_blend_weight`, default `0.65`).
    pub fn rerank_blend_weight(&self) -> f64 {
        self.rerank_blend_weight
            .filter(|w| w.is_finite())
            .map_or(crate::memory::DEFAULT_RERANK_BLEND_WEIGHT, |w| w.clamp(0.0, 1.0))
    }

    /// Resolve effective Stage-2 reranker mode with precedence:
    /// per-request override -> `THALADEX_RERANK_MODE` env var -> `config.rerank_mode` ->
    /// v0.4.0 default (`External` when `rerank_endpoint` is non-empty, else `Off`).
    pub fn effective_rerank_mode(&self, request_override: Option<RerankMode>) -> RerankMode {
        if let Some(mode) = request_override {
            return mode;
        }
        if let Ok(raw) = std::env::var("THALADEX_RERANK_MODE")
            && let Some(parsed) = RerankMode::parse_label(&raw)
        {
            return parsed;
        }
        if let Some(mode) = self.rerank_mode {
            return mode;
        }
        if self
            .rerank_endpoint
            .as_deref()
            .is_some_and(|ep| !ep.trim().is_empty())
        {
            RerankMode::External
        } else {
            RerankMode::Off
        }
    }

    /// Effective conditional skip margin for `RerankMode::Combined`:
    /// `THALADEX_RERANK_CONDITIONAL_MARGIN` env var -> `config.rerank_conditional_margin`.
    pub fn effective_rerank_conditional_margin(&self) -> Option<f64> {
        if let Ok(raw) = std::env::var("THALADEX_RERANK_CONDITIONAL_MARGIN")
            && let Ok(val) = raw.trim().parse::<f64>()
            && val.is_finite()
            && (0.0..=1.0).contains(&val)
        {
            return Some(val);
        }
        self.rerank_conditional_margin
            .filter(|m| m.is_finite() && (0.0..=1.0).contains(m))
    }

    /// Effective default length penalty mode: `THALADEX_LENGTH_PENALTY_MODE` env var,
    /// else `config.length_penalty_mode`, else `LengthPenaltyMode::CurrentV04`.
    pub fn effective_length_penalty_mode(&self) -> crate::compiler::LengthPenaltyMode {
        if let Ok(raw) = std::env::var("THALADEX_LENGTH_PENALTY_MODE")
            && let Some(parsed) = crate::compiler::LengthPenaltyMode::parse_label(&raw)
        {
            return parsed;
        }
        self.length_penalty_mode.unwrap_or_default()
    }

    /// Effective default pack format override when a request omits `pack_format`:
    /// `THALADEX_DEFAULT_PACK_FORMAT` env var, else `config.default_pack_format`.
    pub fn effective_default_pack_format(&self) -> Option<crate::compiler::PackFormat> {
        if let Ok(raw) = std::env::var("THALADEX_DEFAULT_PACK_FORMAT")
            && let Some(parsed) = crate::compiler::PackFormat::parse_label(&raw)
        {
            return Some(parsed);
        }
        self.default_pack_format
    }

    /// Effective default episode decay override when a request omits `episode_decay`:
    /// `THALADEX_DEFAULT_EPISODE_DECAY` env var, else `config.default_episode_decay`.
    pub fn effective_default_episode_decay(&self) -> Option<f64> {
        if let Ok(raw) = std::env::var("THALADEX_DEFAULT_EPISODE_DECAY")
            && let Ok(val) = raw.trim().parse::<f64>()
            && val.is_finite()
            && val > 0.0
        {
            return Some(val.clamp(0.01, 1.0));
        }
        self.default_episode_decay
            .filter(|d| d.is_finite() && *d > 0.0)
            .map(|d| d.clamp(0.01, 1.0))
    }

    /// Effective bounded compile LRU cache capacity: `THALADEX_COMPILE_CACHE_ENTRIES` env var,
    /// else `config.compile_cache_entries`, else `0` (disabled). Clamped to `<= 4096`.
    pub fn effective_compile_cache_entries(&self) -> usize {
        if let Ok(raw) = std::env::var("THALADEX_COMPILE_CACHE_ENTRIES")
            && let Ok(val) = raw.trim().parse::<usize>()
        {
            return val.min(4096);
        }
        self.compile_cache_entries.unwrap_or(0).min(4096)
    }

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

    pub fn validate_chat_endpoint(&self, endpoint: &str) -> Result<()> {
        self.validate_service_endpoint(endpoint, "/v1/chat/completions")
    }

    pub(crate) fn is_forbidden_ip(ip: std::net::IpAddr) -> bool {
        match ip {
            std::net::IpAddr::V4(v4) => {
                v4.is_link_local()
                    || v4 == std::net::Ipv4Addr::new(100, 100, 100, 200)
                    || v4.is_unspecified()
            }
            std::net::IpAddr::V6(v6) => {
                if let Some(v4) = v6.to_ipv4_mapped() {
                    return Self::is_forbidden_ip(std::net::IpAddr::V4(v4));
                }
                let segs = v6.segments();
                let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
                let aws_imds_v6 =
                    v6 == std::net::Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254);
                is_link_local || aws_imds_v6 || v6.is_unspecified()
            }
        }
    }

    pub(crate) fn host_matches_allowlist(allowlist: &[String], raw_host: &str, clean_host: &str) -> bool {
        allowlist.iter().any(|entry| {
            let clean_entry = entry.trim().trim_end_matches('.');
            clean_entry.eq_ignore_ascii_case(raw_host)
                || clean_entry.eq_ignore_ascii_case(clean_host)
        })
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
        let raw_host = url.host_str().context("endpoint host required")?;
        let unbracketed = raw_host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(raw_host);
        let clean_host = unbracketed.trim_end_matches('.');
        ensure!(!clean_host.is_empty(), "endpoint host required");

        let loopback = if let Ok(ip) = clean_host.parse::<std::net::IpAddr>() {
            ensure!(
                !Self::is_forbidden_ip(ip),
                "cloud metadata or link-local endpoints forbidden"
            );
            match ip {
                std::net::IpAddr::V4(v4) => v4 == std::net::Ipv4Addr::LOCALHOST,
                std::net::IpAddr::V6(v6) => v6 == std::net::Ipv6Addr::LOCALHOST,
            }
        } else {
            ensure!(
                !clean_host.starts_with("169.254.")
                    && !clean_host.eq_ignore_ascii_case("metadata")
                    && !clean_host.eq_ignore_ascii_case("metadata.google.internal")
                    && !clean_host.eq_ignore_ascii_case("metadata.goog")
                    && !clean_host.eq_ignore_ascii_case("instance-data")
                    && !clean_host.contains("169.254.169.254"),
                "cloud metadata endpoints forbidden"
            );
            clean_host.eq_ignore_ascii_case("localhost")
        };
        ensure!(
            loopback
                || Self::host_matches_allowlist(
                    &self.allowed_embedding_hosts,
                    raw_host,
                    clean_host
                ),
            "service host not allowed"
        );
        ensure!(
            loopback
                || url.scheme() == "https"
                || Self::host_matches_allowlist(
                    &self.allow_insecure_http_hosts,
                    raw_host,
                    clean_host
                ),
            "non-loopback HTTP requires explicit opt-in"
        );
        Ok(())
    }
    /// JSON can encode each byte as a six-byte Unicode escape. Reserve space
    /// for bounded identifiers and the transport envelope as well.
    pub fn payload_body_limit(&self) -> usize {
        self.max_payload_bytes.saturating_mul(6).saturating_add(16_384)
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
            self.max_payload_bytes > 0 && self.payload_body_limit() < isize::MAX as usize,
            "invalid payload byte limit"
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
        if let Some(ref endpoint) = self.rerank_endpoint {
            self.validate_rerank_endpoint(endpoint)?;
        }
        if let Some(cands) = self.rerank_candidates {
            ensure!(
                (1..=60).contains(&cands),
                "rerank_candidates must be between 1 and 60"
            );
        }
        if let Some(w) = self.rerank_blend_weight {
            ensure!(
                w.is_finite() && (0.0..=1.0).contains(&w),
                "rerank_blend_weight must be a finite number between 0.0 and 1.0"
            );
        }
        if let Some(m) = self.rerank_conditional_margin {
            ensure!(
                m.is_finite() && (0.0..=1.0).contains(&m),
                "rerank_conditional_margin must be a finite number between 0.0 and 1.0"
            );
        }
        if let Some(d) = self.default_episode_decay {
            ensure!(
                d.is_finite() && (0.01..=1.0).contains(&d),
                "default_episode_decay must be a finite number between 0.01 and 1.0"
            );
        }
        if let Some(cap) = self.compile_cache_entries {
            ensure!(
                cap <= 4096,
                "compile_cache_entries must be between 0 and 4096"
            );
        }
        if let Some(ref endpoint) = self.llm_endpoint {
            self.validate_chat_endpoint(endpoint)?;
        }
        if let Some(ref proxy) = self.proxy {
            proxy.validate(self)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_guards_block_ipv6_link_local_mapped_v4_imds_and_trailing_dot_metadata() {
        let mut cfg = Config::default();
        cfg.allowed_embedding_hosts = vec![
            "metadata.google.internal".into(),
            "metadata".into(),
            "100.100.100.200".into(),
            "[fe80::1]".into(),
            "[::ffff:169.254.169.254]".into(),
            "[fd00:ec2::254]".into(),
        ];
        cfg.allow_insecure_http_hosts = cfg.allowed_embedding_hosts.clone();

        for blocked in [
            "http://[fe80::1]/v1/rerank",
            "http://[::ffff:169.254.169.254]/v1/rerank",
            "http://[fd00:ec2::254]/v1/rerank",
            "http://100.100.100.200/v1/rerank",
            "http://metadata/v1/rerank",
            "http://metadata.google.internal./v1/rerank",
            "http://169.254.169.254/v1/rerank",
        ] {
            assert!(
                cfg.validate_rerank_endpoint(blocked).is_err(),
                "expected blocked endpoint: {blocked}"
            );
        }

        assert!(cfg.validate_rerank_endpoint("http://127.0.0.1:5820/v1/rerank").is_ok());
        assert!(cfg.validate_rerank_endpoint("http://[::1]:5820/v1/rerank").is_ok());
        assert!(cfg.validate_rerank_endpoint("http://localhost:5820/v1/rerank").is_ok());

        cfg.rerank_endpoint = Some("http://[::ffff:169.254.169.254]/v1/rerank".into());
        assert!(cfg.validate().is_err());

        cfg.rerank_endpoint = Some("http://127.0.0.1:5820/v1/rerank".into());
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn chat_endpoint_inherits_full_ssrf_and_path_guards() {
        let mut cfg = Config::default();
        cfg.allowed_embedding_hosts = vec![
            "metadata.google.internal".into(),
            "100.100.100.200".into(),
            "[fe80::1]".into(),
            "[::ffff:169.254.169.254]".into(),
            "[fd00:ec2::254]".into(),
        ];
        cfg.allow_insecure_http_hosts = cfg.allowed_embedding_hosts.clone();

        for blocked in [
            "http://[fe80::1]/v1/chat/completions",
            "http://[::ffff:169.254.169.254]/v1/chat/completions",
            "http://[fd00:ec2::254]/v1/chat/completions",
            "http://100.100.100.200/v1/chat/completions",
            "http://metadata.google.internal./v1/chat/completions",
            "http://169.254.169.254/v1/chat/completions",
            "http://127.0.0.1:5820/v1/rerank",
            "http://127.0.0.1:5820/v1/chat/completions?foo=bar",
            "https://untrusted.example/v1/chat/completions",
        ] {
            assert!(
                cfg.validate_chat_endpoint(blocked).is_err(),
                "expected blocked chat endpoint: {blocked}"
            );
        }

        assert!(
            cfg.validate_chat_endpoint("http://127.0.0.1:5820/v1/chat/completions")
                .is_ok()
        );
        assert!(
            cfg.validate_chat_endpoint("http://[::1]:5820/v1/chat/completions")
                .is_ok()
        );
        assert!(
            cfg.validate_chat_endpoint("http://localhost:5820/v1/chat/completions")
                .is_ok()
        );

        cfg.llm_endpoint = Some("http://[::ffff:169.254.169.254]/v1/chat/completions".into());
        assert!(cfg.validate().is_err());

        let with_creds = format!("http://{}:{}@127.0.0.1:5820/v1/chat/completions", "u", "p");
        assert!(cfg.validate_chat_endpoint(&with_creds).is_err());

        cfg.llm_endpoint = Some("http://127.0.0.1:5820/v1/chat/completions".into());
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn mcp_profile_defaults_to_full_and_parses_lean() {
        let cfg = Config::default();
        assert_eq!(cfg.mcp_profile, McpProfile::Full);

        let base = r#"
vault_root = "./vault"
state_root = "./state"
model = "bge-small-en-v1.5"
endpoints = []
timeout_ms = 2000
hourly_seconds = 3600
bind = "127.0.0.1:5890"
"#;
        let parsed_default: Config = toml::from_str(base).expect("parse default profile");
        assert_eq!(parsed_default.mcp_profile, McpProfile::Full);

        let lean_src = format!("{base}\nmcp_profile = \"lean\"\n");
        let parsed_lean: Config = toml::from_str(&lean_src).expect("parse lean");
        assert_eq!(parsed_lean.mcp_profile, McpProfile::Lean);

        let full_src = format!("{base}\nmcp_profile = \"full\"\n");
        let parsed_full: Config = toml::from_str(&full_src).expect("parse full");
        assert_eq!(parsed_full.mcp_profile, McpProfile::Full);

        let bad_src = format!("{base}\nmcp_profile = \"minimal\"\n");
        let bad = toml::from_str::<Config>(&bad_src);
        assert!(bad.is_err());
    }

    #[test]
    fn rerank_blend_weight_defaults_validates_and_clamps() {
        let mut cfg = Config::default();
        assert!((cfg.rerank_blend_weight() - 0.65).abs() < 1e-12);
        assert!(cfg.validate().is_ok());
        for ok in [0.0, 0.35, 1.0] {
            cfg.rerank_blend_weight = Some(ok);
            assert!(cfg.validate().is_ok(), "{ok} should validate");
            assert!((cfg.rerank_blend_weight() - ok).abs() < 1e-12);
        }
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            cfg.rerank_blend_weight = Some(bad);
            assert!(cfg.validate().is_err(), "{bad} should be rejected");
        }
        cfg.rerank_blend_weight = Some(f64::NAN);
        assert!((cfg.rerank_blend_weight() - 0.65).abs() < 1e-12);
        cfg.rerank_blend_weight = Some(3.0);
        assert!((cfg.rerank_blend_weight() - 1.0).abs() < 1e-12);
    }
}
