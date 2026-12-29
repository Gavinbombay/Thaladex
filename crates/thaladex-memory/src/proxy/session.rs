use super::checkpoint::Directory;
use crate::{
    log,
    memory::{
        BatchEpisodeInput, BatchIngestRequest, MAX_CONTENT_CHARS, MemoryStore, StorePayloadRequest,
    },
    redaction,
};
use anyhow::{Context, Result};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicI64, AtomicU64, Ordering},
};

#[derive(Clone)]
pub(super) struct Scope {
    pub layer: String,
    pub corpus: String,
}

/// In-process session state for native `serve-proxy`. Withdrawal never shares a lock with
/// upstream LLM forwarding: only brief `MemoryStore` mutex sections on the withdraw path.
pub struct ProxySessionState {
    pub tombstone_epoch: AtomicU64,
    store_gen: AtomicI64,
    store: Mutex<MemoryStore>,
    pub chat_requests: AtomicU64,
    pub chat_compiled: AtomicU64,
    pub chat_passthrough: AtomicU64,
    pub withdraw_requests: AtomicU64,
}

/// Store oversized assistant or tool output once in cold storage and return a compact pointer note.
pub fn offload_oversized_tool_output(
    store: &mut MemoryStore,
    content: &str,
    threshold: usize,
    layer: &str,
    corpus: &str,
    title: &str,
) -> Result<String, anyhow::Error> {
    if content.len() < threshold {
        return Ok(content.to_string());
    }
    redaction::check_secrets(content)?;
    let stored = store.store_payload(&StorePayloadRequest {
        layer: layer.into(),
        corpus: corpus.into(),
        title: title.into(),
        content: content.into(),
        content_type: "text/plain".into(),
        role: Some("assistant".into()),
        ..Default::default()
    })?;
    Ok(format!(
        "Oversized tool output stored at {} ({} bytes). Expand with memory_expand_span.",
        stored.source_ref, stored.total_bytes
    ))
}

impl ProxySessionState {
    pub fn new(store: MemoryStore) -> Result<Self, anyhow::Error> {
        let generation = store.store_gen()?;
        let epoch = Directory::open(store.state_root())?
            .load_epoch()?
            .max(u64::try_from(generation)?);
        Ok(Self {
            tombstone_epoch: AtomicU64::new(epoch),
            store_gen: AtomicI64::new(generation),
            store: Mutex::new(store),
            chat_requests: AtomicU64::new(0),
            chat_compiled: AtomicU64::new(0),
            chat_passthrough: AtomicU64::new(0),
            withdraw_requests: AtomicU64::new(0),
        })
    }

    pub fn tombstone_epoch(&self) -> u64 {
        self.tombstone_epoch.load(Ordering::SeqCst)
    }

    pub(super) fn preflight(self: &Arc<Self>, request_id: u64, scope: Scope) -> Preflight {
        Preflight {
            session: self.clone(),
            epoch: self.tombstone_epoch(),
            generation: self.store_gen(),
            request_id,
            scope,
        }
    }

    pub fn store_gen(&self) -> i64 {
        self.store_gen.load(Ordering::Relaxed)
    }

    pub fn refresh_store_gen(&self) {
        if let Ok(store) = self.store.lock()
            && let Ok(generation) = store.store_gen()
        {
            self.store_gen.store(generation, Ordering::Relaxed);
        }
    }

    pub fn bump_tombstone_after_withdraw(&self) -> Result<()> {
        self.with_withdrawal(|_| Ok(()))
    }

    // Linearize withdrawal, epoch publication and checkpoint writes with reply admission.
    pub(super) fn with_withdrawal<T>(
        &self,
        withdraw: impl FnOnce(&MemoryStore) -> Result<T>,
    ) -> Result<T> {
        self.with_store(|store| {
            let dir = Directory::open(store.state_root())?;
            let next = self
                .tombstone_epoch()
                .max(dir.load_epoch()?)
                .checked_add(1)
                .context("withdrawal watermark exhausted")?;
            let report = withdraw(store)?;
            // Even if the subsequent checkpoint write fails, invalidate in-flight replies.
            self.tombstone_epoch.store(next, Ordering::SeqCst);
            self.withdraw_requests.fetch_add(1, Ordering::Relaxed);
            let generation = store.store_gen()?;
            self.store_gen.store(generation, Ordering::Relaxed);
            let epoch = next.max(u64::try_from(generation)?);
            self.tombstone_epoch.store(epoch, Ordering::SeqCst);
            dir.persist(epoch, generation)?;
            Ok(report)
        })
    }

    pub fn with_store<T, F>(&self, f: F) -> Result<T, anyhow::Error>
    where
        F: FnOnce(&mut MemoryStore) -> Result<T, anyhow::Error>,
    {
        let mut guard = self
            .store
            .lock()
            .map_err(|_| anyhow::anyhow!("memory store lock poisoned"))?;
        f(&mut guard)
    }
}
pub(super) struct Preflight {
    session: Arc<ProxySessionState>,
    pub(super) epoch: u64,
    generation: i64,
    request_id: u64,
    scope: Scope,
}

impl Preflight {
    pub async fn finish(self, content: String) {
        if !matches!(
            tokio::task::spawn_blocking(move || self.persist(&content)).await,
            Ok(Ok(()))
        ) {
            log::warn("proxy", format_args!("assistant reply persistence failed"));
        }
    }

    fn persist(self, content: &str) -> Result<()> {
        // Check the assembled reply before splitting, including secrets across delta or chunk seams.
        if content.trim().is_empty() || redaction::check_secrets(content).is_err() {
            return Ok(());
        }
        let event_id = format!(
            "stream-{}-{}-{}",
            std::process::id(),
            self.request_id,
            chrono::Utc::now().timestamp_micros()
        );
        let mut episodes = Vec::new();
        self.scope.append_chunks(
            &mut episodes,
            "assistant",
            "Assistant reply",
            &event_id,
            content,
        );
        self.session.with_store(|store| {
            // Unrelated ingests can change store_gen. Only a withdrawal invalidates the reply.
            if self.session.tombstone_epoch() != self.epoch {
                log::warn(
                    "proxy",
                    format_args!(
                        "assistant reply suppressed after withdrawal (preflight store_gen={})",
                        self.generation
                    ),
                );
                return Ok(());
            }
            store.ingest_batch(
                &BatchIngestRequest {
                    episodes,
                    facts: vec![],
                },
                None,
                "",
            )?;
            self.session
                .store_gen
                .store(store.store_gen()?, Ordering::Relaxed);
            Ok(())
        })
    }
}

impl Scope {
    pub(super) fn append_chunks(
        &self,
        episodes: &mut Vec<BatchEpisodeInput>,
        role: &str,
        title: &str,
        event_id: &str,
        content: &str,
    ) {
        let start = episodes.len();
        let mut remaining = content;
        while !remaining.is_empty() {
            let end = remaining
                .char_indices()
                .nth(MAX_CONTENT_CHARS)
                .map_or(remaining.len(), |(i, _)| i);
            let (part, rest) = remaining.split_at(end);
            episodes.push(BatchEpisodeInput {
                layer: self.layer.clone(),
                corpus: self.corpus.clone(),
                title: title.into(),
                content: part.into(),
                source: "context_proxy".into(),
                producer_id: Some("context_proxy".into()),
                event_id: Some(event_id.into()),
                chunk_pos: Some((episodes.len() - start) as i64),
                role: Some(role.into()),
                ..Default::default()
            });
            remaining = rest;
        }
    }
}
