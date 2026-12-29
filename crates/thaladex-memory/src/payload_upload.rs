//! Bounded in-memory staging for chunked MCP/HTTP payload uploads. Bytes stay in RAM
//! until `commit` runs full pre-write secret redaction via [`MemoryStore::store_payload`].
use crate::{
    config::Config,
    memory::{self, MemoryStore, validate_label},
    payload_store::{self, StorePayloadRequest, StorePayloadResult},
    redaction,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    io::Read,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

pub const MAX_CHUNK_DATA_BYTES: usize = 65_536;
pub const MAX_CONCURRENT_UPLOADS: usize = 8;
pub const MAX_STAGED_BYTES_TOTAL: usize = 32 * 1024 * 1024;
/// Recommended upper bound for a single MCP stdio JSON line carrying one chunk.
pub const MCP_CHUNK_STDIO_LINE_BUDGET: usize = 64 * 1024;

fn default_layer() -> String {
    "agent_memory".into()
}

fn default_corpus() -> String {
    "default".into()
}

impl Default for PayloadUploadChunkRequest {
    fn default() -> Self {
        Self {
            op: PayloadUploadOp::Begin,
            layer: default_layer(),
            corpus: default_corpus(),
            title: None,
            content_type: None,
            source_ref: None,
            event_time: None,
            source_time_basis: None,
            role: None,
            expected_bytes: None,
            expected_sha256: None,
            upload_id: None,
            seq: None,
            data: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PayloadUploadOp {
    Begin,
    Append,
    Commit,
    Abort,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadUploadChunkRequest {
    pub op: PayloadUploadOp,
    #[serde(default = "default_layer")]
    pub layer: String,
    #[serde(default = "default_corpus")]
    pub corpus: String,
    pub title: Option<String>,
    pub content_type: Option<String>,
    pub source_ref: Option<String>,
    pub event_time: Option<String>,
    pub source_time_basis: Option<String>,
    pub role: Option<String>,
    pub expected_bytes: Option<u64>,
    pub expected_sha256: Option<String>,
    pub upload_id: Option<String>,
    pub seq: Option<u64>,
    pub data: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadUploadBeginResult {
    pub op: &'static str,
    pub upload_id: String,
    pub max_chunk_bytes: usize,
    pub next_seq: u64,
}

#[derive(Debug, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadUploadAppendResult {
    pub op: &'static str,
    pub upload_id: String,
    pub seq: u64,
    pub staged_bytes: usize,
    pub next_seq: u64,
}

#[derive(Debug, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadUploadAbortResult {
    pub op: &'static str,
    pub upload_id: String,
    pub aborted: bool,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum PayloadUploadChunkResponse {
    Begin(PayloadUploadBeginResult),
    Append(PayloadUploadAppendResult),
    Commit(StorePayloadResult),
    Abort(PayloadUploadAbortResult),
}

#[derive(Clone, Debug)]
struct StagedMeta {
    layer: String,
    corpus: String,
    title: String,
    content_type: String,
    source_ref: Option<String>,
    event_time: Option<String>,
    source_time_basis: Option<String>,
    role: Option<String>,
    expected_bytes: Option<usize>,
    expected_sha256: Option<String>,
    max_payload_bytes: usize,
}

struct StagedUpload {
    meta: StagedMeta,
    buf: String,
    next_seq: u64,
}

struct Registry {
    uploads: HashMap<String, StagedUpload>,
    total_staged_bytes: usize,
}

impl Registry {
    fn new() -> Self {
        Self {
            uploads: HashMap::new(),
            total_staged_bytes: 0,
        }
    }
}

fn registry_map() -> &'static Mutex<HashMap<PathBuf, Registry>> {
    static REGISTRIES: OnceLock<Mutex<HashMap<PathBuf, Registry>>> = OnceLock::new();
    REGISTRIES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn new_upload_id() -> Result<String> {
    let mut buf = [0u8; 16];
    std::fs::File::open("/dev/urandom")
        .context("open /dev/urandom")?
        .read_exact(&mut buf)
        .context("read upload id")?;
    Ok(buf.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn check_metadata_secrets<'a>(values: impl IntoIterator<Item = Option<&'a str>>) -> Result<()> {
    for value in values.into_iter().flatten() {
        redaction::check_secrets(value)?;
    }
    Ok(())
}

fn validate_begin_metadata(req: &PayloadUploadChunkRequest, max_payload_bytes: usize) -> Result<()> {
    validate_label(&req.layer, "layer")?;
    validate_label(&req.corpus, "corpus")?;
    let title = req
        .title
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .context("title required")?;
    ensure!(
        !title.chars().any(char::is_control) && title.chars().count() <= 256,
        "invalid title"
    );
    let content_type = req
        .content_type
        .as_deref()
        .unwrap_or("text/plain");
    ensure!(
        !content_type.trim().is_empty()
            && content_type.chars().count() <= memory::MAX_LABEL_CHARS
            && !content_type.chars().any(char::is_control),
        "invalid content_type"
    );
    for (field, value, cap) in [
        ("source_ref", req.source_ref.as_deref(), memory::MAX_LABEL_CHARS),
        (
            "source_time_basis",
            req.source_time_basis.as_deref(),
            memory::MAX_LABEL_CHARS,
        ),
        ("role", req.role.as_deref(), memory::MAX_LABEL_CHARS),
        (
            "event_time",
            req.event_time.as_deref(),
            memory::MAX_TIMESTAMP_CHARS,
        ),
    ] {
        if let Some(value) = value {
            ensure!(
                !value.trim().is_empty()
                    && value.chars().count() <= cap
                    && !value.chars().any(char::is_control),
                "invalid payload {field}"
            );
        }
    }
    if let Some(expected) = req.expected_bytes {
        let expected = expected as usize;
        ensure!(
            expected > 0 && expected <= max_payload_bytes,
            "expected_bytes out of range"
        );
    }
    if let Some(sha) = req.expected_sha256.as_deref() {
        payload_store::parse_sha(sha)?;
    }
    check_metadata_secrets([
        Some(req.layer.as_str()),
        Some(req.corpus.as_str()),
        Some(title),
        Some(content_type),
        req.source_ref.as_deref(),
        req.event_time.as_deref(),
        req.source_time_basis.as_deref(),
        req.role.as_deref(),
    ])?;
    Ok(())
}

fn root_key(state_root: &Path) -> PathBuf {
    state_root.canonicalize().unwrap_or_else(|_| state_root.to_path_buf())
}

pub fn handle_upload_chunk(
    config: &Config,
    store: &MemoryStore,
    req: &PayloadUploadChunkRequest,
) -> Result<PayloadUploadChunkResponse> {
    let key = root_key(&config.state_root);
    let mut map = registry_map().lock().expect("payload upload registry");
    let registry = map.entry(key).or_insert_with(Registry::new);
    match req.op {
        PayloadUploadOp::Begin => op_begin(registry, config, req),
        PayloadUploadOp::Append => op_append(registry, config, req),
        PayloadUploadOp::Commit => op_commit(registry, store, req),
        PayloadUploadOp::Abort => op_abort(registry, req),
    }
}

fn op_begin(
    registry: &mut Registry,
    config: &Config,
    req: &PayloadUploadChunkRequest,
) -> Result<PayloadUploadChunkResponse> {
    validate_begin_metadata(req, config.max_payload_bytes)?;
    ensure!(
        registry.uploads.len() < MAX_CONCURRENT_UPLOADS,
        "too many concurrent payload uploads"
    );
    let title = req.title.as_ref().expect("title checked").clone();
    let upload_id = new_upload_id()?;
    let expected_bytes = req.expected_bytes.map(|v| v as usize);
    registry.uploads.insert(
        upload_id.clone(),
        StagedUpload {
            meta: StagedMeta {
                layer: req.layer.clone(),
                corpus: req.corpus.clone(),
                title,
                content_type: req
                    .content_type
                    .clone()
                    .unwrap_or_else(|| "text/plain".into()),
                source_ref: req.source_ref.clone(),
                event_time: req.event_time.clone(),
                source_time_basis: req.source_time_basis.clone(),
                role: req.role.clone(),
                expected_bytes,
                expected_sha256: req
                    .expected_sha256
                    .as_ref()
                    .map(|s| payload_store::parse_sha(s))
                    .transpose()?,
                max_payload_bytes: config.max_payload_bytes,
            },
            buf: String::new(),
            next_seq: 0,
        },
    );
    Ok(PayloadUploadChunkResponse::Begin(PayloadUploadBeginResult {
        op: "begin",
        upload_id,
        max_chunk_bytes: MAX_CHUNK_DATA_BYTES,
        next_seq: 0,
    }))
}

fn op_append(
    registry: &mut Registry,
    config: &Config,
    req: &PayloadUploadChunkRequest,
) -> Result<PayloadUploadChunkResponse> {
    let upload_id = req
        .upload_id
        .as_deref()
        .filter(|s| !s.is_empty())
        .context("upload_id required")?;
    ensure!(
        upload_id.len() <= 128 && upload_id.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid upload_id"
    );
    let seq = req.seq.context("seq required")?;
    let data = req.data.as_deref().context("data required")?;
    ensure!(!data.is_empty(), "chunk data must not be empty");
    let chunk_len = data.len();
    ensure!(
        chunk_len <= MAX_CHUNK_DATA_BYTES,
        "chunk exceeds max_chunk_bytes"
    );
    let upload = registry
        .uploads
        .get_mut(upload_id)
        .with_context(|| format!("unknown upload_id '{upload_id}'"))?;
    ensure!(seq == upload.next_seq, "unexpected chunk seq");
    let new_total = upload
        .buf
        .len()
        .checked_add(chunk_len)
        .context("staged overflow")?;
    ensure!(
        new_total <= upload.meta.max_payload_bytes,
        "payload exceeds max_payload_bytes"
    );
    if let Some(expected) = upload.meta.expected_bytes {
        ensure!(new_total <= expected, "staged bytes exceed expected_bytes");
    }
    ensure!(
        registry
            .total_staged_bytes
            .checked_add(chunk_len)
            .is_some_and(|t| t <= MAX_STAGED_BYTES_TOTAL),
        "total staged bytes exceeds limit"
    );
    registry.total_staged_bytes += chunk_len;
    upload.buf.push_str(data);
    upload.next_seq += 1;
    let staged_bytes = upload.buf.len();
    let next_seq = upload.next_seq;
    let _ = config;
    Ok(PayloadUploadChunkResponse::Append(PayloadUploadAppendResult {
        op: "append",
        upload_id: upload_id.to_string(),
        seq,
        staged_bytes,
        next_seq,
    }))
}

fn op_commit(
    registry: &mut Registry,
    store: &MemoryStore,
    req: &PayloadUploadChunkRequest,
) -> Result<PayloadUploadChunkResponse> {
    let upload_id = req
        .upload_id
        .as_deref()
        .filter(|s| !s.is_empty())
        .context("upload_id required")?;
    let upload = registry
        .uploads
        .remove(upload_id)
        .with_context(|| format!("unknown upload_id '{upload_id}'"))?;
    registry.total_staged_bytes = registry.total_staged_bytes.saturating_sub(upload.buf.len());
    let meta = upload.meta;
    let content = upload.buf;
    ensure!(!content.is_empty(), "payload must not be empty");
    if let Some(expected) = meta.expected_bytes {
        ensure!(
            content.len() == expected,
            "expected_bytes mismatch"
        );
    }
    let sha = payload_store::digest(content.as_bytes());
    if let Some(expected_sha) = meta.expected_sha256.as_deref() {
        ensure!(sha == expected_sha, "expected_sha256 mismatch");
    }
    let store_req = StorePayloadRequest {
        layer: meta.layer,
        corpus: meta.corpus,
        title: meta.title,
        content,
        source_ref: meta.source_ref,
        content_type: meta.content_type,
        event_time: meta.event_time,
        source_time_basis: meta.source_time_basis,
        role: meta.role,
    };
    let result = store.store_payload(&store_req)?;
    Ok(PayloadUploadChunkResponse::Commit(result))
}

fn op_abort(
    registry: &mut Registry,
    req: &PayloadUploadChunkRequest,
) -> Result<PayloadUploadChunkResponse> {
    let upload_id = req
        .upload_id
        .as_deref()
        .filter(|s| !s.is_empty())
        .context("upload_id required")?;
    let removed = registry.uploads.remove(upload_id);
    if let Some(upload) = removed {
        registry.total_staged_bytes = registry.total_staged_bytes.saturating_sub(upload.buf.len());
    }
    Ok(PayloadUploadChunkResponse::Abort(PayloadUploadAbortResult {
        op: "abort",
        upload_id: upload_id.to_string(),
        aborted: true,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_id_is_32_hex_chars() {
        let id = new_upload_id().unwrap();
        assert_eq!(id.len(), 32);
        assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
    }
}