//! Content-addressed UTF-8 payloads. Only the memory store can publish bytes,
//! after checking redaction and taking the SQLite writer lock.
use anyhow::{Context, Result, ensure};
use rustix::fs::{
    AtFlags, FileType, Mode, OFlags, RenameFlags, ResolveFlags, mkdirat, openat, openat2,
    renameat_with, statat, unlinkat,
};
use rustix::io::Errno;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, Permissions},
    io::{self, Read, Seek, SeekFrom, Write},
    os::unix::fs::{MetadataExt, PermissionsExt},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

const CHUNK_BYTES: usize = 4096;
const MAX_CHUNKS: usize = 32;
const MAX_CHARS: usize = 65_536;
pub(crate) const PREFIX: &str = "blob:sha256:";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StorePayloadRequest {
    pub layer: String,
    pub corpus: String,
    pub title: String,
    pub content: String,
    /// Optional logical label. The returned source_ref is always content-addressed.
    pub source_ref: Option<String>,
    pub content_type: String,
    pub event_time: Option<String>,
    pub source_time_basis: Option<String>,
    pub role: Option<String>,
}

impl Default for StorePayloadRequest {
    fn default() -> Self {
        Self {
            layer: "agent_memory".into(),
            corpus: "default".into(),
            title: String::new(),
            content: String::new(),
            source_ref: None,
            content_type: "text/plain".into(),
            event_time: None,
            source_time_basis: None,
            role: None,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct StorePayloadResult {
    pub source_ref: String,
    pub sha256: String,
    pub pointer_episode_id: i64,
    pub total_bytes: usize,
    pub line_count: usize,
    pub chunk_count: usize,
    pub deduplicated: bool,
    pub oversized: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReadPayloadSpanRequest {
    #[serde(alias = "sha256")]
    pub source_ref: String,
    pub layer: String,
    pub corpus: String,
    pub chunk_start: usize,
    pub chunk_end: Option<usize>,
    pub verify_sha256: bool,
}

impl Default for ReadPayloadSpanRequest {
    fn default() -> Self {
        Self {
            source_ref: String::new(),
            layer: "agent_memory".into(),
            corpus: "default".into(),
            chunk_start: 0,
            chunk_end: None,
            verify_sha256: true,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PayloadChunk {
    pub chunk_pos: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub line_start: usize,
    pub line_end: usize,
    pub content: String,
    pub chunk_sha256: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct PayloadSpanResult {
    pub source_ref: String,
    pub sha256: String,
    pub status: String,
    pub withdrawn: bool,
    pub chunks: Vec<PayloadChunk>,
    pub total_chunks: usize,
    pub total_bytes: usize,
    pub line_count: usize,
    pub has_more_before: bool,
    pub has_more_after: bool,
    pub completeness_status: String,
}

pub(crate) fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(crate) fn parse_sha(source: &str) -> Result<String> {
    let sha = source.strip_prefix(PREFIX).unwrap_or(source);
    ensure!(
        sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid payload SHA-256"
    );
    Ok(sha.to_ascii_lowercase())
}

/// Byte ranges are half-open. Line ranges are one-based and inclusive.
/// A line longer than CHUNK_BYTES can span multiple chunks.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Offset {
    byte_start: usize,
    byte_end: usize,
    line_start: usize,
    pub line_end: usize,
    chunk_sha256: String,
}

impl Offset {
    pub(crate) fn line_start(&self) -> usize {
        self.line_start
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChunkLineRange {
    pub chunk_pos: i64,
    pub line_start: usize,
    pub line_end: usize,
}

pub(crate) const CHUNK_LINE_MAP_CAP: usize = 32;

pub(crate) fn chunk_line_map(index: &[Offset], cap: usize) -> Vec<ChunkLineRange> {
    index
        .iter()
        .enumerate()
        .take(cap)
        .map(|(pos, off)| ChunkLineRange {
            chunk_pos: i64::try_from(pos).unwrap_or(i64::MAX),
            line_start: off.line_start(),
            line_end: off.line_end,
        })
        .collect()
}

pub(crate) fn chunk_pos_for_line(index: &[Offset], line: usize) -> Option<usize> {
    index.iter().position(|off| {
        line >= off.line_start() && line <= off.line_end
    })
}

pub(crate) fn expand_span_range_hint(
    index: &[Offset],
    total_lines: usize,
    chunk_start: i64,
    chunk_end: i64,
) -> String {
    let max_chunk_pos = index.len().saturating_sub(1);
    let max_i64 = i64::try_from(max_chunk_pos).unwrap_or(i64::MAX);
    let mut hint = format!(
        "Valid chunk_pos range is 0..={max_i64} ({total_lines} lines)."
    );
    let line_like = chunk_start > max_i64
        && chunk_start >= 1
        && usize::try_from(chunk_start)
            .ok()
            .is_some_and(|line| line <= total_lines);
    if line_like {
        let line = usize::try_from(chunk_start).unwrap_or(1);
        if let Some(pos) = chunk_pos_for_line(index, line) {
            let off = &index[pos];
            let pos_i64 = i64::try_from(pos).unwrap_or(i64::MAX);
            hint.push_str(&format!(
                " Line {line} is in chunk_pos {pos_i64} (lines {}..={}).",
                off.line_start(),
                off.line_end
            ));
        }
    } else if chunk_start > max_i64 || chunk_end > max_i64 {
        hint.push_str(" chunk_start/chunk_end are chunk positions, not line numbers.");
    }
    hint
}

// A short chunk ends at the last newline in its window or just before
// a split UTF-8 character. The next chunk must extend beyond that window,
// so each disjoint pair consumes at least CHUNK_BYTES + 1 bytes.
pub(crate) fn max_payload_chunks(bytes: usize) -> usize {
    2 * (bytes / (CHUNK_BYTES + 1)) + usize::from(!bytes.is_multiple_of(CHUNK_BYTES + 1))
}

pub(crate) fn offsets(text: &str) -> Vec<Offset> {
    let mut offsets = Vec::new();
    let mut start = 0;
    let mut line = 1;
    while start < text.len() {
        let mut end = text.floor_char_boundary((start + CHUNK_BYTES).min(text.len()));
        if end < text.len()
            && let Some(pos) = text[start..end].rfind('\n')
        {
            end = start + pos + 1;
        }
        let part = &text[start..end];
        let breaks = part.bytes().filter(|b| *b == b'\n').count();
        offsets.push(Offset {
            byte_start: start,
            byte_end: end,
            line_start: line,
            line_end: line + breaks - usize::from(part.ends_with('\n')),
            chunk_sha256: digest(part.as_bytes()),
        });
        line += breaks;
        start = end;
    }
    offsets
}

struct Blob {
    dir: File,
    name: String,
}

impl Blob {
    fn at(root: &Path, sha: &str, create: bool) -> Result<Self> {
        ensure!(parse_sha(sha)? == sha, "invalid blob name");
        let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC | OFlags::NOFOLLOW;
        let path = std::path::absolute(root)?;
        ensure!(fs::symlink_metadata(&path)?.is_dir(), "invalid blob root");
        let mut dir = File::from(openat2(
            File::open("/")?,
            path.strip_prefix("/")?,
            flags,
            Mode::empty(),
            ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
        )?);
        for name in ["blobs", "sha256", &sha[..2]] {
            if create {
                match mkdirat(&dir, name, Mode::from_raw_mode(0o700)) {
                    Ok(()) => dir.sync_all()?,
                    Err(Errno::EXIST) => {}
                    Err(err) => return Err(err.into()),
                }
            }
            dir = File::from(
                openat(&dir, name, flags, Mode::empty())
                    .context("blob directory missing or symlinked")?,
            );
            if create && dir.metadata()?.mode() & 0o7777 != 0o700 {
                dir.set_permissions(Permissions::from_mode(0o700))?;
            }
        }
        Ok(Self {
            dir,
            name: format!("{sha}.blob"),
        })
    }

    fn open(&self) -> Result<Option<File>> {
        // statat with SYMLINK_NOFOLLOW is symlink_metadata relative to our pinned directory.
        match statat(&self.dir, self.name.as_str(), AtFlags::SYMLINK_NOFOLLOW) {
            Err(Errno::NOENT) => return Ok(None),
            Err(err) => return Err(err.into()),
            Ok(st) => ensure!(
                FileType::from_raw_mode(st.st_mode) == FileType::RegularFile,
                "invalid blob file (symlinks forbidden)"
            ),
        }
        let file = File::from(openat(
            &self.dir,
            self.name.as_str(),
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK,
            Mode::empty(),
        )?);
        let meta = file.metadata()?;
        ensure!(meta.is_file() && meta.nlink() == 1, "invalid blob file");
        Ok(Some(file))
    }

    fn publish(&self, bytes: &[u8]) -> Result<()> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let temp = format!(
            ".{}.{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let mut file = File::from(openat(
            &self.dir,
            temp.as_str(),
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::from_raw_mode(0o600),
        )?);
        let result = (|| -> Result<()> {
            file.set_permissions(Permissions::from_mode(0o600))?;
            file.write_all(bytes)?;
            file.sync_all()?;
            renameat_with(
                &self.dir,
                temp.as_str(),
                &self.dir,
                self.name.as_str(),
                RenameFlags::NOREPLACE,
            )?;
            Ok(())
        })();
        if result.is_err() {
            let _ = unlinkat(&self.dir, temp.as_str(), AtFlags::empty());
        }
        result?;
        self.dir.sync_all()?;
        Ok(())
    }
}

fn verify(file: &File, sha: &str, size: usize) -> Result<()> {
    let mut hasher = Sha256::new();
    let count = io::copy(&mut file.take(size as u64 + 1), &mut hasher)?;
    ensure!(
        count == size as u64 && format!("{:x}", hasher.finalize()) == sha,
        "blob SHA-256 integrity mismatch"
    );
    Ok(())
}

/// Returns true if a verified copy was already present.
pub(crate) fn put(root: &Path, sha: &str, bytes: &[u8]) -> Result<bool> {
    let blob = Blob::at(root, sha, true)?;
    if let Some(file) = blob.open()? {
        verify(&file, sha, bytes.len())?;
        if file.metadata()?.mode() & 0o7777 != 0o600 {
            file.set_permissions(Permissions::from_mode(0o600))?;
        }
        return Ok(true);
    }
    blob.publish(bytes)?;
    Ok(false)
}

pub(crate) fn remove(root: &Path, sha: &str) -> Result<()> {
    let blob = match Blob::at(root, sha, false) {
        Err(e) if e.downcast_ref::<Errno>() == Some(&Errno::NOENT) => return Ok(()),
        result => result?,
    };
    if blob.open()?.is_some() {
        unlinkat(&blob.dir, blob.name.as_str(), AtFlags::empty())?;
        blob.dir.sync_all()?;
    }
    Ok(())
}

pub(crate) fn read_chunks(
    root: &Path,
    sha: &str,
    size: usize,
    index: &[Offset],
    req: &ReadPayloadSpanRequest,
) -> Result<Vec<PayloadChunk>> {
    let mut file = Blob::at(root, sha, false)?
        .open()?
        .context("payload blob missing")?;
    ensure!(
        file.metadata()?.len() == size as u64,
        "blob integrity size mismatch"
    );
    if req.verify_sha256 {
        verify(&file, sha, size)?;
    }
    let start = req.chunk_start.min(index.len());
    let end = req
        .chunk_end
        .unwrap_or(start)
        .saturating_add(1)
        .min(start + MAX_CHUNKS)
        .min(index.len());
    let mut remaining = MAX_CHARS;
    let mut chunks = Vec::new();
    for (pos, offset) in index.iter().enumerate().take(end).skip(start) {
        let len = offset
            .byte_end
            .checked_sub(offset.byte_start)
            .context("invalid chunk offsets")?;
        ensure!(
            (1..=CHUNK_BYTES).contains(&len) && offset.byte_end <= size,
            "invalid chunk extent"
        );
        file.seek(SeekFrom::Start(offset.byte_start as u64))?;
        let mut bytes = vec![0; len];
        file.read_exact(&mut bytes)?;
        // Even with full verification disabled, authenticate the bytes actually returned.
        ensure!(
            digest(&bytes) == offset.chunk_sha256,
            "chunk SHA-256 integrity mismatch"
        );
        let content = String::from_utf8(bytes)?;
        let Some(left) = remaining.checked_sub(content.chars().count()) else {
            break;
        };
        remaining = left;
        chunks.push(PayloadChunk {
            chunk_pos: pos,
            byte_start: offset.byte_start,
            byte_end: offset.byte_end,
            line_start: offset.line_start,
            line_end: offset.line_end,
            content,
            chunk_sha256: offset.chunk_sha256.clone(),
        });
    }
    Ok(chunks)
}
