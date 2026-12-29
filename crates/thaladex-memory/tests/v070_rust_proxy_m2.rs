#![forbid(unsafe_code)]

use axum::{
    Router,
    body::{Body, Bytes},
    http::header,
    routing::post,
};
use futures_util::stream;
use serde_json::{Value, json};
use std::{
    fs,
    os::unix::fs::{MetadataExt, symlink},
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};
use tempfile::tempdir;
use thaladex_memory::{
    config::Config,
    memory::{MemoryStore, NewEpisode},
    proxy::{ProxySession, checkpoint::validate_checkpoint, listener, upstream::UpstreamClient},
};
use tokio::{net::TcpListener, sync::mpsc, time::timeout};

const CHECKPOINT: &str = "proxy/withdrawal_checkpoint.json";
const CHAT: &str = "/v1/chat/completions";
const DONE: &str = "data: [DONE]\r\n\r\n";

fn session(root: &Path) -> anyhow::Result<ProxySession> {
    ProxySession::new(MemoryStore::open(root)?)
}

#[test]
fn restart_respects_both_durable_epoch_and_store_generation() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let path = root.join(CHECKPOINT);
    let mut epoch = 0;
    for _ in 0..3 {
        let session = session(root).unwrap();
        assert_eq!(session.tombstone_epoch(), epoch);
        session.bump_tombstone_after_withdraw().unwrap();
        assert!(session.tombstone_epoch() > epoch);
        epoch = session.tombstone_epoch();
        let doc: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(doc["tombstone_epoch"], epoch);
        assert_eq!(doc["store_gen"], session.store_gen());
        assert!(doc["schema"].is_string());
        assert!(doc["updated_at_utc"].as_str().unwrap().ends_with('Z'));
        validate_checkpoint(root).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
        assert_eq!(
            fs::metadata(root.join("proxy")).unwrap().mode() & 0o777,
            0o700
        );
        assert_eq!(fs::read_dir(root.join("proxy")).unwrap().count(), 1);
    }

    let store = MemoryStore::open(root).unwrap();
    for i in 0..5 {
        store
            .add_episode(&NewEpisode {
                layer: "agent_memory".into(),
                corpus: "task".into(),
                title: "seed".into(),
                content: format!("record {i}"),
                source: "test".into(),
            })
            .unwrap();
    }
    let generation = store.store_gen().unwrap() as u64;
    assert!(generation > epoch);
    let reopened = ProxySession::new(store).unwrap();
    assert_eq!(reopened.tombstone_epoch(), generation);
    reopened.bump_tombstone_after_withdraw().unwrap();
    assert_eq!(session(root).unwrap().tombstone_epoch(), generation + 1);
}

#[test]
fn refuses_link_substitution_on_restart_and_on_live_write() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let live = session(root).unwrap();
    live.bump_tombstone_after_withdraw().unwrap();
    let path = root.join(CHECKPOINT);
    let saved = root.join("saved");
    fs::rename(&path, &saved).unwrap();
    let original = fs::read(&saved).unwrap();

    let refused = || {
        assert!(validate_checkpoint(root).is_err());
        assert!(session(root).is_err());
        assert!(live.bump_tombstone_after_withdraw().is_err());
        assert_eq!(fs::read(&saved).unwrap(), original);
    };
    symlink(&saved, &path).unwrap();
    refused();
    fs::remove_file(&path).unwrap();
    fs::hard_link(&saved, &path).unwrap();
    refused();
    fs::remove_file(&path).unwrap();
    fs::rename(root.join("proxy"), root.join("other")).unwrap();
    symlink(root.join("other"), root.join("proxy")).unwrap();
    refused();
    assert!(!path.exists());
}

#[test]
fn corrupt_oversized_and_tampered_checkpoints_fail_closed() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    session(root)
        .unwrap()
        .bump_tombstone_after_withdraw()
        .unwrap();
    let path = root.join(CHECKPOINT);
    let mut doc: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    doc["tombstone_epoch"] = json!(42);
    for bytes in [
        serde_json::to_vec(&doc).unwrap(),
        b"{".to_vec(),
        vec![b' '; 65537],
    ] {
        fs::write(&path, bytes).unwrap();
        assert!(session(root).is_err());
    }
}

#[test]
fn literal_upstream_policy_covers_ipv4_and_ipv6() {
    for (host, allowed) in [
        ("127.0.0.1", true),
        ("[::1]", true),
        ("192.0.2.1", false),
        ("[2001:db8::1]", false),
    ] {
        let url = format!("http://{host}:8080{CHAT}");
        assert_eq!(
            UpstreamClient::validate_loopback_endpoint(&url, &Config::default()).is_ok(),
            allowed
        );
    }
}

fn delta(text: &str) -> String {
    format!(
        "data: {}\r\n\r\n",
        json!({"choices":[{"delta":{"content":text}}]})
    )
}

// Keeping the sender alive deliberately stalls the upstream between chunks.
struct Fixture {
    session: Arc<ProxySession>,
    base: String,
    client: reqwest::Client,
    tx: mpsc::Sender<std::io::Result<Bytes>>,
}

impl Fixture {
    async fn new(root: &Path, host: &str, mime: &'static str) -> Self {
        let (tx, rx) = mpsc::channel(8);
        let rx = Arc::new(std::sync::Mutex::new(Some(rx)));
        let upstream = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{host}:{}{CHAT}",
            upstream.local_addr().unwrap().port()
        );
        let mock = Router::new().route(
            CHAT,
            post(move || {
                let rx = rx.lock().unwrap().take().unwrap();
                async move {
                    let chunks = stream::unfold(rx, |mut rx| async move {
                        rx.recv().await.map(|item| (item, rx))
                    });
                    ([(header::CONTENT_TYPE, mime)], Body::from_stream(chunks))
                }
            }),
        );
        tokio::spawn(async move { axum::serve(upstream, mock).await.unwrap() });
        let proxy = serde_json::from_value(json!({})).unwrap();
        let cfg = Config {
            vault_root: root.join("vault"),
            state_root: root.join("state"),
            endpoints: vec![],
            llm_endpoint: Some(url.clone()),
            ..Default::default()
        };
        fs::create_dir_all(&cfg.vault_root).unwrap();
        let session = Arc::new(session(&cfg.state_root).unwrap());
        let pinned = UpstreamClient::new(&cfg, &url, Duration::from_secs(10), None).unwrap();
        let router = listener::router(cfg, proxy, session.clone(), Arc::new(pinned)).unwrap();
        let server = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", server.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(server, router).await.unwrap() });
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        Self {
            session,
            base,
            client,
            tx,
        }
    }

    async fn start(&self, first: &[u8]) -> reqwest::Response {
        self.tx
            .send(Ok(Bytes::copy_from_slice(first)))
            .await
            .unwrap();
        let response = self.client.post(format!("{}{CHAT}", self.base))
            .json(&json!({"stream":true,"model":"mock","messages":[{"role":"user","content":"hello"}]}))
            .send().await.unwrap();
        assert_eq!(response.status(), 200);
        assert!(
            response.headers()[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("text/event-stream")
        );
        response
    }
}

fn replies(session: &ProxySession) -> Vec<String> {
    session
        .with_store(|s| s.list_episodes(Some("agent_memory"), Some("task"), 20))
        .unwrap()
        .into_iter()
        .rev()
        .map(|ep| ep.content)
        .collect()
}

async fn read_prefix(response: &mut reqwest::Response, expected: &[u8]) {
    let mut bytes = Vec::new();
    timeout(Duration::from_secs(2), async {
        while bytes.len() < expected.len() {
            bytes.extend_from_slice(&response.chunk().await.unwrap().unwrap());
        }
    })
    .await
    .expect("upstream is still open, first bytes must arrive now");
    assert_eq!(bytes, expected);
}

#[tokio::test]
async fn streams_incrementally_and_records_only_at_clean_eof() {
    let dir = tempdir().unwrap();
    let fx = Fixture::new(dir.path(), "localhost", "text/event-stream; charset=utf-8").await;
    let data = format!(
        "{}{}{}{}",
        delta("Hello "),
        delta("世界"),
        DONE,
        delta("ignored")
    );
    let split = data.find('世').unwrap() + 1;
    let (first, rest) = data.as_bytes().split_at(split);
    let mut response = fx.start(first).await;
    read_prefix(&mut response, first).await;
    fx.tx.send(Ok(Bytes::copy_from_slice(rest))).await.unwrap();
    read_prefix(&mut response, rest).await;
    assert!(replies(&fx.session).is_empty());
    drop(fx.tx);
    assert!(response.chunk().await.unwrap().is_none());
    assert_eq!(replies(&fx.session), ["Hello 世界"]);
    assert!(fx.session.store_gen() > 0);
}

#[tokio::test]
async fn withdrawal_during_chunked_sse_is_immediate_and_suppresses_reply() {
    let dir = tempdir().unwrap();
    let fx = Fixture::new(dir.path(), "127.0.0.1", "application/octet-stream").await;
    let first = delta("before");
    let mut response = fx.start(first.as_bytes()).await;
    read_prefix(&mut response, first.as_bytes()).await;
    let epoch = fx.session.tombstone_epoch();
    let begin = Instant::now();
    let withdrawal = fx
        .client
        .post(format!("{}/v1/memory/withdraw_source", fx.base))
        .json(&json!({"source_ref":"unrelated","layer":"agent_memory","corpus":"task"}))
        .send()
        .await
        .unwrap();
    assert_eq!(withdrawal.status(), 200);
    withdrawal.bytes().await.unwrap();
    let elapsed = begin.elapsed();
    eprintln!("mid-stream withdrawal took {elapsed:?}");
    assert!(elapsed < Duration::from_millis(250));
    assert!(fx.session.tombstone_epoch() > epoch);
    assert_eq!(
        session(&dir.path().join("state"))
            .unwrap()
            .tombstone_epoch(),
        fx.session.tombstone_epoch()
    );
    let tail = format!("{}{DONE}", delta(" after"));
    fx.tx
        .send(Ok(Bytes::copy_from_slice(tail.as_bytes())))
        .await
        .unwrap();
    drop(fx.tx);
    assert_eq!(response.text().await.unwrap(), tail);
    assert!(replies(&fx.session).is_empty());
}

#[tokio::test]
async fn capture_limits_secrets_and_malformed_data_never_persist_partial_replies() {
    for middle in [
        delta(&"a".repeat(64 * 1024)),
        delta(&"b".repeat(32 * 1024)).repeat(16),
        format!("{}{}", delta("sk-"), delta(&"a".repeat(48))),
        "data: {broken}\n\n".to_owned(),
    ] {
        let dir = tempdir().unwrap();
        let fx = Fixture::new(dir.path(), "127.0.0.1", "text/event-stream").await;
        let data = format!("{}{middle}{}{DONE}", delta("prefix "), delta(" suffix"));
        let response = fx.start(data.as_bytes()).await;
        drop(fx.tx);
        assert_eq!(response.bytes().await.unwrap(), data);
        assert!(replies(&fx.session).is_empty());
    }
}

#[tokio::test]
async fn transport_failure_after_done_discards_capture() {
    let dir = tempdir().unwrap();
    let fx = Fixture::new(dir.path(), "127.0.0.1", "text/event-stream").await;
    let first = format!("{}{DONE}", delta("incomplete"));
    let mut response = fx.start(first.as_bytes()).await;
    read_prefix(&mut response, first.as_bytes()).await;
    fx.tx
        .send(Err(std::io::Error::other("upstream failure")))
        .await
        .unwrap();
    assert!(response.chunk().await.is_err());
    assert!(replies(&fx.session).is_empty());
}

#[tokio::test]
async fn chunked_capture_keeps_unicode_and_whitespace_at_episode_boundaries() {
    let dir = tempdir().unwrap();
    let fx = Fixture::new(dir.path(), "127.0.0.1", "text/plain").await;
    let text = format!("{}界  \n  end", "a".repeat(32767));
    let data = format!("{}{DONE}", delta(&text));
    let response = fx.start(data.as_bytes()).await;
    drop(fx.tx);
    assert_eq!(response.bytes().await.unwrap(), data);
    let chunks = replies(&fx.session);
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks.concat(), text);
}
