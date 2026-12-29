use anyhow::{Context, Result, ensure};
use axum::{
    body::Body,
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header},
    response::Response,
};
use reqwest::Client;
use std::time::Duration;

const HOP_BY_HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "authorization",
];

pub struct UpstreamClient {
    client: Client,
    endpoint: String,
    api_key: Option<String>,
}

impl UpstreamClient {
    pub fn new(
        config: &crate::config::Config,
        endpoint: &str,
        timeout: Duration,
        api_key: Option<String>,
    ) -> Result<Self> {
        config.validate_chat_endpoint(endpoint)?;
        let client = Client::builder()
            .no_proxy()
            .timeout(timeout)
            .connect_timeout(Duration::from_secs(5))
            .pool_max_idle_per_host(4)
            .build()
            .context("build upstream HTTP client")?;
        Ok(Self {
            client,
            endpoint: endpoint.to_string(),
            api_key,
        })
    }

    pub fn validate_loopback_endpoint(endpoint: &str, config: &crate::config::Config) -> Result<()> {
        config.validate_chat_endpoint(endpoint)
    }

    fn copy_forward_headers(in_headers: &HeaderMap, out: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let mut builder = out;
        for (name, value) in in_headers.iter() {
            let key = name.as_str();
            if HOP_BY_HOP.iter().any(|h| key.eq_ignore_ascii_case(h)) {
                continue;
            }
            if let Ok(v) = value.to_str() {
                builder = builder.header(name.as_str(), v);
            }
        }
        builder
    }

    pub async fn forward_chat(
        &self,
        in_headers: &HeaderMap,
        body: &[u8],
    ) -> Result<Response, (StatusCode, String)> {
        let mut req = self
            .client
            .post(&self.endpoint)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(ref key) = self.api_key {
            req = req.bearer_auth(key);
        }
        req = Self::copy_forward_headers(in_headers, req);
        let upstream = req
            .body(body.to_vec())
            .send()
            .await
            .map_err(|e| (StatusCode::BAD_GATEWAY, format!("upstream request failed: {e}")))?;

        let status =
            StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let mut resp_headers = HeaderMap::new();
        for (name, value) in upstream.headers().iter() {
            let key = name.as_str();
            if HOP_BY_HOP.iter().any(|h| key.eq_ignore_ascii_case(h)) {
                continue;
            }
            if let (Ok(n), Ok(v)) = (
                HeaderName::from_bytes(name.as_str().as_bytes()),
                HeaderValue::from_bytes(value.as_bytes()),
            ) {
                resp_headers.append(n, v);
            }
        }

        let content_type = upstream
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_sse = content_type.contains("text/event-stream")
            || upstream
                .headers()
                .get("transfer-encoding")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
                && content_type.contains("event-stream");

        if is_sse {
            let stream = upstream.bytes_stream();
            use futures_util::StreamExt;
            let body_stream = stream.map(|chunk| {
                chunk
                    .map(|b| axum::body::Bytes::from(b.to_vec()))
                    .map_err(|e| std::io::Error::other(e.to_string()))
            });
            let mut response = Response::new(Body::from_stream(body_stream));
            *response.status_mut() = status;
            *response.headers_mut() = resp_headers;
            if !response.headers().contains_key(header::CONTENT_TYPE) {
                response
                    .headers_mut()
                    .insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            }
            return Ok(response);
        }

        let bytes = upstream
            .bytes()
            .await
            .map_err(|e| (StatusCode::BAD_GATEWAY, format!("upstream body read failed: {e}")))?;
        let mut response = Response::new(Body::from(bytes));
        *response.status_mut() = status;
        *response.headers_mut() = resp_headers;
        Ok(response)
    }
}

pub fn resolve_upstream_url(
    config: &crate::config::Config,
    proxy: &crate::config::ProxyConfig,
) -> Result<String> {
    let endpoint = proxy
        .upstream_url
        .as_deref()
        .or(config.llm_endpoint.as_deref())
        .filter(|s| !s.trim().is_empty())
        .context("proxy upstream URL required (proxy.upstream_url or llm_endpoint)")?;
    ensure!(
        config.validate_chat_endpoint(endpoint).is_ok(),
        "invalid upstream chat endpoint"
    );
    Ok(endpoint.to_string())
}

pub fn resolve_upstream_api_key(config: &crate::config::Config) -> Option<String> {
    config
        .llm_api_key_env
        .as_deref()
        .and_then(|env| std::env::var(env).ok())
        .filter(|s| !s.is_empty())
}