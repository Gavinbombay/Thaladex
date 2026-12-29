//! Native in-process OpenAI-compatible context proxy (`serve-proxy` Phase 2).

pub mod checkpoint;
pub mod listener;
mod session;
pub mod upstream;

use crate::{
    config::Config,
    index,
    memory::MemoryStore,
};
use anyhow::{Context, Result, ensure};
use session::ProxySessionState;
use std::{sync::Arc, time::Duration};
use upstream::{UpstreamClient, resolve_upstream_api_key, resolve_upstream_url};

pub use listener::run_listener;
pub use session::{offload_oversized_tool_output, ProxySessionState as ProxySession};

/// Start the native Rust context proxy HTTP listener on `config.bind` (loopback only).
pub fn run_serve_proxy(cfg: Config) -> Result<()> {
    ensure!(
        cfg.proxy.is_some(),
        "serve-proxy requires a [proxy] section in configuration"
    );
    let proxy = cfg.proxy.clone().unwrap();
    proxy.validate(&cfg)?;
    index::build(&cfg).context("build retrieval index for serve-proxy")?;
    let store = MemoryStore::open(&cfg.state_root).context("open memory store")?;
    let session = Arc::new(ProxySessionState::new(store)?);
    let upstream_url = resolve_upstream_url(&cfg, &proxy)?;
    let timeout = Duration::from_secs(cfg.http_request_timeout_secs);
    let api_key = resolve_upstream_api_key(&cfg);
    let upstream = Arc::new(UpstreamClient::new(&cfg, &upstream_url, timeout, api_key)?);
    run_listener(cfg, proxy, session, upstream)
}