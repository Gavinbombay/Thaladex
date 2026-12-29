use super::session::Preflight;
use crate::config::Config;
use anyhow::{Context, Result, ensure};
use axum::{
    body::{Body, Bytes},
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header},
    response::Response,
};
use futures_util::stream;
use reqwest::{Client, Url};
use std::{
    net::{IpAddr, SocketAddr, ToSocketAddrs},
    sync::Arc,
    time::Duration,
};

const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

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
    endpoint: Url,
    api_key: Option<String>,
}

fn bad_gateway(message: &'static str) -> (StatusCode, String) {
    (StatusCode::BAD_GATEWAY, message.to_owned())
}

// Overrides take precedence over this resolver. Never fall back to a second DNS
// lookup, even if the transport were to request a different hostname.
struct DenyDns;

impl reqwest::dns::Resolve for DenyDns {
    fn resolve(&self, _: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async { Err("unvalidated upstream hostname".into()) })
    }
}

struct PinnedEndpoint {
    url: Url,
    addrs: Vec<SocketAddr>,
}

impl PinnedEndpoint {
    fn resolve(config: &Config, endpoint: &str) -> Result<Self> {
        Self::resolve_with(config, endpoint, |host, port| {
            Ok((host, port).to_socket_addrs()?.collect())
        })
    }

    fn resolve_with(
        config: &Config,
        endpoint: &str,
        lookup: impl FnOnce(&str, u16) -> Result<Vec<SocketAddr>>,
    ) -> Result<Self> {
        config.validate_chat_endpoint(endpoint)?;
        let url = Url::parse(endpoint)?;
        let host = url.host_str().context("missing upstream host")?;
        let port = url
            .port_or_known_default()
            .context("missing upstream port")?;
        let unbracketed = host.trim_start_matches('[').trim_end_matches(']');
        let addrs = match unbracketed.parse::<IpAddr>() {
            Ok(ip) => vec![SocketAddr::new(ip, port)],
            Err(_) => lookup(host, port).context("upstream resolution failed")?,
        };
        let clean = unbracketed.trim_end_matches('.');
        let allow_remote =
            Config::host_matches_allowlist(&config.allowed_embedding_hosts, host, clean)
                && (url.scheme() == "https"
                    || Config::host_matches_allowlist(
                        &config.allow_insecure_http_hosts,
                        host,
                        clean,
                    ));
        ensure!(
            !addrs.is_empty()
                && addrs.iter().all(|addr| {
                    addr.port() == port
                        && !Config::is_forbidden_ip(addr.ip())
                        && (addr.ip().is_loopback() || allow_remote)
                }),
            "upstream resolved to a prohibited address or no addresses"
        );
        Ok(Self { url, addrs })
    }
}

impl UpstreamClient {
    pub fn new(
        config: &crate::config::Config,
        endpoint: &str,
        timeout: Duration,
        api_key: Option<String>,
    ) -> Result<Self> {
        Self::from_pinned(PinnedEndpoint::resolve(config, endpoint)?, timeout, api_key)
    }

    fn from_pinned(
        pinned: PinnedEndpoint,
        timeout: Duration,
        api_key: Option<String>,
    ) -> Result<Self> {
        let host = pinned.url.host_str().context("missing upstream host")?;
        let client = Client::builder()
            .dns_resolver(Arc::new(DenyDns))
            .resolve_to_addrs(host, &pinned.addrs)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .tcp_nodelay(true)
            .timeout(timeout)
            .connect_timeout(Duration::from_secs(5))
            .pool_max_idle_per_host(4)
            .build()
            .context("build upstream HTTP client")?;
        Ok(Self {
            client,
            endpoint: pinned.url,
            api_key,
        })
    }

    pub fn validate_loopback_endpoint(
        endpoint: &str,
        config: &crate::config::Config,
    ) -> Result<()> {
        PinnedEndpoint::resolve(config, endpoint).map(|_| ())
    }

    fn copy_forward_headers(
        in_headers: &HeaderMap,
        out: reqwest::RequestBuilder,
    ) -> reqwest::RequestBuilder {
        let mut builder = out;
        for (name, value) in in_headers.iter() {
            let key = name.as_str();
            if key.starts_with("x-thaladex-")
                || HOP_BY_HOP.iter().any(|h| key.eq_ignore_ascii_case(h))
            {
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
        self.forward_with_capture(in_headers, body, None).await
    }

    pub(super) async fn forward_with_capture(
        &self,
        in_headers: &HeaderMap,
        body: &[u8],
        preflight: Option<Preflight>,
    ) -> Result<Response, (StatusCode, String)> {
        let req = self
            .client
            .post(self.endpoint.clone())
            .header(header::CONTENT_TYPE, "application/json")
            .body(body.to_vec());
        self.send(in_headers, req, preflight).await
    }

    pub(super) async fn models(
        &self,
        headers: &HeaderMap,
    ) -> Result<Response, (StatusCode, String)> {
        let mut url = self.endpoint.clone();
        url.set_path("/v1/models");
        url.set_query(None);
        self.send(headers, self.client.get(url), None).await
    }

    async fn send(
        &self,
        in_headers: &HeaderMap,
        mut req: reqwest::RequestBuilder,
        preflight: Option<Preflight>,
    ) -> Result<Response, (StatusCode, String)> {
        if let Some(ref key) = self.api_key {
            req = req.bearer_auth(key);
        }
        req = Self::copy_forward_headers(in_headers, req);
        let mut upstream = req
            .send()
            .await
            .map_err(|_| bad_gateway("upstream request failed"))?;

        let status =
            StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let mut resp_headers = HeaderMap::new();
        for (name, value) in upstream.headers().iter() {
            let key = name.as_str();
            if key.starts_with("x-thaladex-")
                || HOP_BY_HOP.iter().any(|h| key.eq_ignore_ascii_case(h))
            {
                continue;
            }
            if let (Ok(n), Ok(v)) = (
                HeaderName::from_bytes(name.as_str().as_bytes()),
                HeaderValue::from_bytes(value.as_bytes()),
            ) {
                resp_headers.append(n, v);
            }
        }

        let is_sse = upstream
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("text/event-stream"));

        // Some streaming servers omit the event-stream MIME type. Probe just the
        // field prefix on chunked responses, retaining every byte for forwarding.
        let mut bytes = Vec::new();
        let chunked = upstream
            .headers()
            .get(header::TRANSFER_ENCODING)
            .is_some_and(|v| v.as_bytes().eq_ignore_ascii_case(b"chunked"));
        let mut detected = false;
        if !is_sse && preflight.is_some() && chunked {
            const FIELDS: &[&[u8]] = &[b"data:", b":", b"event:", b"id:", b"retry:"];
            while let Some(chunk) = upstream
                .chunk()
                .await
                .map_err(|_| bad_gateway("upstream body read failed"))?
            {
                ensure_response_size(bytes.len(), chunk.len())?;
                bytes.extend_from_slice(&chunk);
                let prefix = bytes.trim_ascii_start();
                detected = FIELDS.iter().any(|field| prefix.starts_with(field));
                if detected
                    || bytes.len() >= 64
                    || !FIELDS.iter().any(|field| field.starts_with(prefix))
                {
                    break;
                }
            }
        }

        let body = if is_sse || detected {
            if detected {
                resp_headers.insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                );
            }
            stream_body(upstream, bytes, preflight.filter(|_| status.is_success()))
        } else {
            while let Some(chunk) = upstream
                .chunk()
                .await
                .map_err(|_| bad_gateway("upstream body read failed"))?
            {
                ensure_response_size(bytes.len(), chunk.len())?;
                bytes.extend_from_slice(&chunk);
            }
            if status.is_success()
                && let Some(ticket) = preflight
                && let Ok(json) = serde_json::from_slice::<serde_json::Value>(&bytes)
                && let Some(message) = json.pointer("/choices/0/message")
                && message["role"] == "assistant"
                && let Some(text) = message["content"].as_str()
                && text.len() <= MAX_CAPTURE_BYTES
            {
                ticket.finish(text.to_owned()).await;
            }
            Body::from(bytes)
        };
        let mut response = Response::new(body);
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

fn ensure_response_size(current: usize, extra: usize) -> Result<(), (StatusCode, String)> {
    if extra > MAX_RESPONSE_BYTES - current {
        return Err(bad_gateway("upstream response too large"));
    }
    Ok(())
}

fn stream_body(upstream: reqwest::Response, prefix: Vec<u8>, preflight: Option<Preflight>) -> Body {
    let prefix = (!prefix.is_empty()).then(|| Bytes::from(prefix));
    let capture = preflight.map(|ticket| (ticket, SseCapture::default()));
    Body::from_stream(stream::try_unfold(
        (upstream, prefix, capture),
        |(mut upstream, prefix, mut capture)| async move {
            let chunk = match prefix {
                Some(first) => Some(first),
                None => upstream
                    .chunk()
                    .await
                    .map_err(|_| std::io::Error::other("upstream body read failed"))?,
            };
            if let Some(chunk) = chunk {
                if let Some((_, parser)) = &mut capture
                    && parser.push(&chunk).is_none()
                {
                    capture = None;
                }
                return Ok::<_, std::io::Error>(Some((chunk, (upstream, None, capture))));
            }

            // Only clean transport EOF reaches this point. A read error or a
            // dropped response discards the ticket, even after a [DONE] line.
            if let Some((ticket, parser)) = capture
                && let Some(reply) = parser.finish()
            {
                ticket.finish(reply).await;
            }
            Ok(None)
        },
    ))
}

const MAX_CAPTURE_BYTES: usize = 512 * 1024;
const MAX_LINE_BYTES: usize = 64 * 1024;

#[derive(Default)]
struct SseCapture {
    line: Vec<u8>,
    reply: String,
    consumed: usize,
    done: bool,
    finished_choice: bool,
}

impl SseCapture {
    // None discards the entire capture. Never ingest a partial or malformed reply.
    fn push(&mut self, bytes: &[u8]) -> Option<()> {
        for part in bytes.split_inclusive(|&b| b == b'\n' || b == b'\r') {
            if self.done {
                break;
            }
            if part.len() > MAX_CAPTURE_BYTES - self.consumed
                || part.len() > MAX_LINE_BYTES - self.line.len()
            {
                return None;
            }
            self.consumed += part.len();
            self.line.extend_from_slice(part);
            if matches!(part.last(), Some(b'\n' | b'\r')) {
                self.parse_line()?;
                self.line.clear();
            }
        }
        Some(())
    }

    fn parse_line(&mut self) -> Option<()> {
        let Some(data) = self.line.strip_prefix(b"data:") else {
            return Some(());
        };
        let data = data.trim_ascii();
        if data == b"[DONE]" {
            self.done = true;
        } else if !data.is_empty() {
            let value: serde_json::Value = serde_json::from_slice(data).ok()?;
            if value.get("error").is_some() {
                return None;
            }
            if let Some(choice) = value.get("choices")?.get(0) {
                if let Some(content) = choice.pointer("/delta/content").filter(|v| !v.is_null()) {
                    self.reply.push_str(content.as_str()?);
                }
                self.finished_choice |= choice["finish_reason"].is_string();
            }
        }
        Some(())
    }

    fn finish(mut self) -> Option<String> {
        if !self.done && !self.line.is_empty() {
            self.parse_line()?;
        }
        (self.done || self.finished_choice).then_some(self.reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_empty_mixed_and_forbidden_dns_answers() {
        let mut config = Config::default();
        let endpoint = "https://localhost/v1/chat/completions";
        let local = "[::1]:443".parse().unwrap();
        let remote = "192.0.2.1:443".parse().unwrap();
        let metadata = "169.254.169.254:443".parse().unwrap();
        for answers in [
            vec![],
            vec![remote],
            vec![local, remote],
            vec![remote, local],
        ] {
            assert!(PinnedEndpoint::resolve_with(&config, endpoint, |_, _| Ok(answers)).is_err());
        }
        config.allowed_embedding_hosts.push("LOCALHOST.".into());
        assert!(
            PinnedEndpoint::resolve_with(&config, endpoint, |_, _| Ok(vec![local, remote])).is_ok()
        );
        assert!(
            PinnedEndpoint::resolve_with(&config, endpoint, |_, _| Ok(vec![local, metadata]))
                .is_err()
        );
    }

    #[tokio::test]
    async fn client_uses_pinned_answer_and_original_host_without_system_dns() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|headers: HeaderMap| async move {
                headers[header::HOST].to_str().unwrap().to_owned()
            }),
        );
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let config = Config {
            allowed_embedding_hosts: vec!["fixture.invalid".into()],
            allow_insecure_http_hosts: vec!["fixture.invalid".into()],
            ..Default::default()
        };
        let authority = format!("fixture.invalid:{}", addr.port());
        let url = format!("http://{authority}/v1/chat/completions");
        let pinned = PinnedEndpoint::resolve_with(&config, &url, |host, port| {
            assert_eq!(host, "fixture.invalid");
            assert_eq!(port, addr.port());
            Ok(vec![addr])
        })
        .unwrap();
        let client = UpstreamClient::from_pinned(pinned, Duration::from_secs(3), None).unwrap();
        let response = client.forward_chat(&HeaderMap::new(), b"{}").await.unwrap();
        let body = axum::body::to_bytes(response.into_body(), 128)
            .await
            .unwrap();
        assert_eq!(body, authority);
    }
}
