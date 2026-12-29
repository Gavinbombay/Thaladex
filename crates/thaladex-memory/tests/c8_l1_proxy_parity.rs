#![forbid(unsafe_code)]

use axum::{Json, Router, body::Body, http::HeaderMap, response::IntoResponse, routing::post};
use futures_util::stream;
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc, time::Duration};
use tempfile::TempDir;
use thaladex_memory::{
    compiler::estimate_tokens,
    config::Config,
    index,
    memory::{ExpandSpanRequest, MemoryStore},
    proxy::{ProxySession, listener, upstream::UpstreamClient},
};
use tokio::{net::TcpListener, sync::Notify, time::timeout};

const CHAT: &str = "/v1/chat/completions";
const FIRST: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"streamed\"}}]}\n\n";
const END: &str = "data: [DONE]\n\n";
fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
}

#[test]
fn all_shipped_configs_load() {
    for (dir, suffix) in [("configs", ".toml"), ("deploy", ".toml.example")] {
        let mut count = 0;
        for entry in fs::read_dir(root().join(dir)).unwrap() {
            let path = entry.unwrap().path();
            if path.to_string_lossy().ends_with(suffix) {
                let cfg =
                    Config::load(&path).unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
                assert!(cfg.bind.ip().is_loopback());
                count += 1;
            }
        }
        assert!(count > 0);
    }
}

struct Fixture {
    _dir: TempDir,
    session: Arc<ProxySession>,
    base: String,
    client: reqwest::Client,
    release: Arc<Notify>,
}
async fn serve(app: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}
impl Fixture {
    async fn new(auth_token: Option<&str>) -> Self {
        let release = Arc::new(Notify::new());
        let gate = release.clone();
        let chat = move |headers: HeaderMap, Json(body): Json<Value>| {
            let gate = gate.clone();
            async move {
                assert!(
                    !headers
                        .keys()
                        .any(|k| k.as_str().starts_with("x-thaladex-"))
                );
                if body["stream"] == true {
                    let chunks = stream::unfold(0, move |i| {
                        let gate = gate.clone();
                        async move {
                            let s = match i {
                                0 => FIRST,
                                1 => {
                                    gate.notified().await;
                                    END
                                }
                                _ => return None,
                            };
                            Some((Ok::<_, std::io::Error>(s), i + 1))
                        }
                    });
                    return (
                        [("content-type", "text/event-stream")],
                        Body::from_stream(chunks),
                    )
                        .into_response();
                }
                Json(json!({"choices":[{"message":{"role":"assistant","content":body["model"]}}],"sent":body})).into_response()
            }
        };
        let mock = Router::new().route(CHAT, post(chat)).route(
            "/v1/models",
            axum::routing::get(|| async { Json(json!({"data":[{"id":"local"}]})) }),
        );
        let url = format!("{}{CHAT}", serve(mock).await);
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::load(&root().join("configs/v10-proxy.toml")).unwrap();
        cfg.vault_root = dir.path().join("vault");
        cfg.state_root = dir.path().join("state");
        cfg.oversized_payload_bytes = 512;
        let p = cfg.proxy.as_mut().unwrap();
        p.upstream_url = Some(url.clone());
        if let Some(token) = auth_token {
            p.auth_token = Some(token.into());
        }
        p.ctx_size = 1024;
        p.tail_msgs = 1;
        cfg.proxy_reader.as_mut().unwrap().thinking =
            Some(thaladex_memory::reader_state::EffectiveThinking::Off);
        fs::create_dir(&cfg.vault_root).unwrap();
        let build_cfg = cfg.clone();
        tokio::task::spawn_blocking(move || {
            index::build(&build_cfg).unwrap();
        })
        .await
        .unwrap();
        let session =
            Arc::new(ProxySession::new(MemoryStore::open(&cfg.state_root).unwrap()).unwrap());
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap();
        let upstream = UpstreamClient::new(&cfg, &url, Duration::from_secs(10), None).unwrap();
        let app = listener::router(
            cfg.clone(),
            cfg.proxy.unwrap(),
            session.clone(),
            Arc::new(upstream),
        )
        .unwrap();
        Self {
            _dir: dir,
            session,
            base: serve(app).await,
            client,
            release,
        }
    }
    fn chat(&self, v: Value) -> reqwest::RequestBuilder {
        self.client.post(format!("{}{CHAT}", self.base)).json(&v)
    }
    async fn health(&self) -> Value {
        self.client
            .get(format!("{}/health", self.base))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap()
    }
    async fn proxy_status(&self, auth: Option<&str>) -> (reqwest::StatusCode, Value) {
        let mut req = self.client.get(format!("{}/v1/proxy/status", self.base));
        if let Some(token) = auth {
            req = req.header("Authorization", format!("Bearer {token}"));
        }
        let resp = req.send().await.unwrap();
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or(json!({}));
        (status, body)
    }
    fn texts(&self, layer: &str, corpus: &str) -> Vec<String> {
        self.session
            .with_store(|s| s.list_episodes(Some(layer), Some(corpus), 50))
            .unwrap()
            .into_iter()
            .map(|ep| ep.content)
            .collect()
    }
}

#[tokio::test]
async fn incremental_sse_withdrawal_and_health() {
    let f = Fixture::new(None).await;
    let health = f.health().await;
    assert_eq!(health["mode"], "native-rust-proxy");
    assert!(health.get("tombstone_epoch").is_none());
    assert!(health.get("store_gen").is_none());
    for k in ["uptime", "ok", "version"] {
        assert!(health.get(k).is_some());
    }
    let (status, status_body) = f.proxy_status(None).await;
    assert_eq!(status, 200);
    for k in ["uptime", "tombstone_epoch", "store_gen"] {
        assert!(status_body[k].is_u64())
    }
    for route in ["withdraw", "withdraw_source", ""] {
        let mut response = f
            .chat(json!({"stream":true,"messages":[{"role":"user","content":"hello"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.chunk().await.unwrap().unwrap(), FIRST);
        assert!(f.texts("agent_memory", "task").is_empty());
        if !route.is_empty() {
            let request = f
                .client
                .post(format!("{}/v1/memory/{route}", f.base))
                .json(&json!({"source_ref":"unrelated","layer":"agent_memory","corpus":"task"}));
            let r = timeout(Duration::from_millis(500), request.send())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(r.status(), 200);
        }
        f.release.notify_one();
        assert_eq!(response.text().await.unwrap(), END);
    }
    assert_eq!(f.texts("agent_memory", "task"), ["streamed"]);
    let (_, after) = f.proxy_status(None).await;
    assert!(after["tombstone_epoch"].as_u64().unwrap() >= 2);
}

#[tokio::test]
async fn proxy_status_requires_bearer_when_auth_token_configured() {
    const TOKEN: &str = "c8-l1-proxy-status-test-token";
    let f = Fixture::new(Some(TOKEN)).await;
    for auth in [None, Some("wrong-token")] {
        let (status, _) = f.proxy_status(auth).await;
        assert_eq!(
            status,
            reqwest::StatusCode::UNAUTHORIZED,
            "expected 401 for auth={auth:?}"
        );
    }
    let (status, body) = f.proxy_status(Some(TOKEN)).await;
    assert_eq!(status, 200);
    assert!(body["tombstone_epoch"].is_u64());
    assert!(body["store_gen"].is_u64());
}

#[tokio::test]
async fn adaptive_budget_history_and_reader_overrides() {
    let f = Fixture::new(None).await;
    let mut body = json!({"reader_profile":"small","reader_model":"local","max_completion_tokens":600,"messages":[
        {"role":"system","content":"Keep this instruction"},
        {"role":"user","content":"The orchid color is violet."},
        {"role":"user","content":"filler ".repeat(300)},
        {"role":"user","content":"What is the orchid color?"}]});
    let r: Value = f
        .chat(body.clone())
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let sent = &r["sent"];
    assert_eq!(sent["chat_template_kwargs"]["enable_thinking"], false);
    assert!(sent.get("reader_profile").is_none());
    let m = sent["messages"].as_array().unwrap();
    assert_eq!(m.len(), 3);
    assert_eq!(m[0], body["messages"][0]);
    assert_eq!(m[2], body["messages"][3]);
    assert!(
        m.iter()
            .map(|v| estimate_tokens(v["content"].as_str().unwrap()))
            .sum::<usize>()
            <= 168
    );
    assert!(
        f.texts("agent_memory", "task")
            .iter()
            .any(|s| s.contains("violet"))
    );
    body["thinking"] = json!(true);
    assert_eq!(f.chat(body.clone()).send().await.unwrap().status(), 400);
    body["thinking"] = json!("off");
    body["max_completion_tokens"] = json!(768);
    assert_eq!(f.chat(body).send().await.unwrap().status(), 400);
}

#[tokio::test]
async fn tool_pointer_expands_in_process() {
    let f = Fixture::new(None).await;
    let text = "tool output ".repeat(100);
    let r: Value = f
        .chat(json!({"messages":[{"role":"tool","content":text}]}))
        .header("x-thaladex-corpus", "tools")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let note = r["sent"]["messages"][0]["content"].as_str().unwrap();
    assert!(note.contains("memory_expand_span"));
    let source_ref = note
        .split_whitespace()
        .find(|v| v.starts_with("blob:sha256:"))
        .unwrap()
        .to_string();
    let span = f
        .session
        .with_store(|s| {
            s.expand_span(&ExpandSpanRequest {
                source_ref,
                layer: Some("agent_memory".into()),
                corpus: Some("tools".into()),
                ..Default::default()
            })
        })
        .unwrap();
    assert_eq!(span.chunks[0].content, text);
}

#[tokio::test]
async fn concurrent_scoped_capture_and_retrieval() {
    let f = Fixture::new(None).await;
    let run = |i: usize, compile: bool| {
        let mut messages = vec![json!({"role":"user","content":"orchid color"})];
        if compile {
            messages.insert(0, json!({"role":"user","content":"filler ".repeat(1000)}));
        }
        let mut req = f
            .chat(json!({"model":format!("orchid color shade{i}x"),"messages":messages}))
            .header("x-thaladex-layer", "projects")
            .header("x-thaladex-corpus", format!("team{}", i.min(4)));
        if i >= 4 {
            req = req.header("x-thaladex-session", format!("s{i}"));
        }
        async move {
            req.send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()
        }
    };
    futures_util::future::join_all((0..8).map(|i| run(i, false))).await;
    for i in 0..4 {
        assert_eq!(
            f.texts("projects", &format!("team{i}")),
            [format!("orchid color shade{i}x")]
        );
    }
    assert!(f.texts("projects", "team4").is_empty());
    let replies = futures_util::future::join_all((0..8).map(|i| run(i, true))).await;
    for (i, r) in replies.iter().enumerate() {
        let pack = r["sent"]["messages"][0]["content"].as_str().unwrap();
        assert!(pack.contains(&format!("shade{i}x")), "{pack}");
        for j in 0..8 {
            if j != i {
                assert!(!pack.contains(&format!("shade{j}x")));
            }
        }
    }
}

#[tokio::test]
async fn models_uses_pinned_upstream() {
    let f = Fixture::new(None).await;
    let r: Value = f
        .client
        .get(format!("{}/v1/models", f.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["data"][0]["id"], "local");
}
