use crate::{chunk::Kind, config::Config, embedding::Embedder};
use anyhow::{Context, Result, ensure};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};
use walkdir::WalkDir;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Page {
    #[serde(default)]
    pub kind: Kind,
    pub path: String,
    pub text: String,
    pub digest: String,
    pub modified: u64,
    pub vector: Option<Vec<f32>>,
    pub metadata: crate::chunk::Frontmatter,
}
#[derive(Debug)]
pub struct Index {
    pub schema: u32,
    pub model: String,
    pub dimension: Option<usize>,
    pub built_at: String,
    pub code_roots: Vec<PathBuf>,
    pub pages: Vec<Page>,
    pub chunks: Vec<crate::chunk::Chunk>,
    pub edges: Vec<crate::chunk::Edge>,
    pub database: Option<tempfile::NamedTempFile>,
}

/// Reject links in every existing path component, including configured roots.
pub fn no_links(path: &Path) -> Result<()> {
    let absolute = std::path::absolute(path)?;
    let mut current = PathBuf::new();
    for component in absolute.components() {
        ensure!(
            !matches!(component, Component::ParentDir),
            "parent path forbidden"
        );
        current.push(component);
        match fs::symlink_metadata(&current) {
            Ok(meta) => ensure!(!meta.file_type().is_symlink(), "symlink forbidden"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}
pub fn member(root: &Path, name: &str) -> Result<PathBuf> {
    valid_relative(name)?;
    ensure!(name.ends_with(".md"), "only Markdown pages supported");
    let path = root.join(name);
    no_links(&path)?;
    Ok(path)
}
fn valid_relative(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty()
            && Path::new(name)
                .components()
                .all(|c| matches!(c, Component::Normal(_))),
        "invalid page path"
    );
    Ok(())
}
/// Linux directory-relative opens keep concurrent link replacement from escaping the root.
pub fn open_page(root: &Path, name: &str, append: bool) -> Result<File> {
    member(root, name)?;
    open_source(root, name, append)
}

fn open_source(root: &Path, name: &str, append: bool) -> Result<File> {
    use rustix::fs::{Mode, OFlags, ResolveFlags, mkdirat, openat2};
    valid_relative(name)?;
    let absolute = std::path::absolute(root)?;
    let slash = File::open("/")?;
    let root_fd = openat2(
        &slash,
        absolute.strip_prefix("/")?,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
    )?;
    // A single directory-relative read resolves the entire source path under
    // the pinned root, even if directories are concurrently renamed.
    if !append {
        let file = File::from(openat2(
            &root_fd,
            name,
            OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
            ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
        )?);
        verify_source(&file)?;
        return Ok(file);
    }
    let mut directory = File::from(root_fd);
    let parts: Vec<_> = Path::new(name).components().collect();
    for component in &parts[..parts.len() - 1] {
        let path = Path::new(component.as_os_str());
        if append {
            match mkdirat(&directory, path, Mode::from_raw_mode(0o700)) {
                Ok(()) => {}
                Err(rustix::io::Errno::EXIST) => {}
                Err(e) => return Err(e.into()),
            }
        }
        directory = File::from(openat2(
            &directory,
            path,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
            ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
        )?);
    }
    let flags = if append {
        OFlags::WRONLY | OFlags::APPEND | OFlags::CREATE
    } else {
        OFlags::RDONLY
    };
    let mode = if append {
        Mode::from_raw_mode(0o600)
    } else {
        Mode::empty()
    };
    let file = File::from(openat2(
        &directory,
        Path::new(parts.last().context("page name")?.as_os_str()),
        flags | OFlags::NONBLOCK | OFlags::CLOEXEC,
        mode,
        ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
    )?);
    verify_source(&file)?;
    Ok(file)
}

fn verify_source(file: &File) -> Result<()> {
    let metadata = file.metadata()?;
    ensure!(metadata.is_file(), "page must be a regular file");
    ensure!(metadata.nlink() == 1, "hard-linked page forbidden");
    Ok(())
}

/// Allocate at most limit + 1 bytes, including for files that grow during a read.
pub fn read_bounded(reader: impl Read, limit: u64) -> Result<Vec<u8>> {
    ensure!(limit > 0 && limit < u64::MAX, "invalid read limit");
    let mut bytes = Vec::new();
    reader.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "file exceeds configured byte limit"
    );
    Ok(bytes)
}

fn private_directory(path: &Path) -> Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    Ok(())
}

/// Pin the state directory and reject symlinks at every component on the actual open.
pub(crate) fn open_state_file(root: &Path, name: &str, create: bool) -> Result<File> {
    use rustix::fs::{Mode, OFlags, ResolveFlags, openat2};
    let slash = File::open("/")?;
    let absolute = std::path::absolute(root)?;
    let directory = openat2(
        &slash,
        absolute.strip_prefix("/")?,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
    )?;
    let flags = if create {
        OFlags::RDWR | OFlags::CREATE
    } else {
        OFlags::RDONLY
    };
    let mode = if create {
        Mode::from_raw_mode(0o600)
    } else {
        Mode::empty()
    };
    let file = File::from(openat2(
        &directory,
        name,
        flags | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        mode,
        ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
    )?);
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file() && metadata.nlink() == 1,
        "state file must be regular and singly linked"
    );
    if create {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    Ok(file)
}

const MAX_CACHED_INDEXES: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct IndexCacheKey {
    canonical_state_root: PathBuf,
    dev: u64,
    ino: u64,
    len: u64,
    mtime: i64,
    mtime_nsec: i64,
    model: String,
    code_roots: Vec<PathBuf>,
    max_page_bytes: u64,
    max_snapshot_files: usize,
}

struct CachedIndexEntry {
    index: Arc<Index>,
    last_used: u64,
}

struct IndexCacheState {
    entries: HashMap<IndexCacheKey, CachedIndexEntry>,
    clock: u64,
}

fn index_cache() -> &'static Mutex<IndexCacheState> {
    static CACHE: OnceLock<Mutex<IndexCacheState>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(IndexCacheState {
            entries: HashMap::new(),
            clock: 0,
        })
    })
}

pub fn load(config: &Config) -> Result<Index> {
    load_generation(config, true)
}

/// Load the vault/code index through an immutable process-wide `Arc<Index>` cache
/// keyed by `(canonical_state_root, dev, ino, len, mtime, model, code_roots, limits)`.
/// Every call still validates `config` and opens `index.sqlite3` via `open_state_file`
/// (preserving `O_NOFOLLOW`, `nlink == 1`, and size-bound checks), avoiding repeated
/// 64 MiB temp-file copies and SQLite deserialization when the file is unchanged.
/// Return `(mtime_sec, mtime_nsec, len, ino)` for the built vault `index.sqlite3`
/// file when present, `Some((0, 0, 0, 0))` when the vault has no indexable pages
/// and no index file, or `None` when a non-empty vault has not yet built its index.
pub fn vault_index_fingerprint(config: &Config) -> Option<(i64, i64, u64, u64)> {
    let path = config.state_root.join("index.sqlite3");
    if let Ok(meta) = fs::metadata(&path) {
        return Some((meta.mtime(), meta.mtime_nsec(), meta.len(), meta.ino()));
    }
    if vault_is_empty_without_index(config) {
        return Some((0, 0, 0, 0));
    }
    None
}

pub fn load_shared(config: &Config) -> Result<Arc<Index>> {
    config.validate()?;
    let file = open_state_file(&config.state_root, "index.sqlite3", false)?;
    let meta = file.metadata()?;
    ensure!(
        meta.len() <= config.max_index_bytes,
        "state file exceeds size limit"
    );
    let canonical_state_root = fs::canonicalize(&config.state_root)
        .or_else(|_| std::path::absolute(&config.state_root))
        .unwrap_or_else(|_| config.state_root.clone());
    let key = IndexCacheKey {
        canonical_state_root: canonical_state_root.clone(),
        dev: meta.dev(),
        ino: meta.ino(),
        len: meta.len(),
        mtime: meta.mtime(),
        mtime_nsec: meta.mtime_nsec(),
        model: config.model.clone(),
        code_roots: config.absolute_code_roots()?,
        max_page_bytes: config.max_page_bytes,
        max_snapshot_files: config.max_snapshot_files,
    };

    {
        let mut cache = index_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let next_clock = cache.clock.saturating_add(1);
        if let Some(entry) = cache.entries.get_mut(&key) {
            entry.last_used = next_clock;
            let hit = Arc::clone(&entry.index);
            cache.clock = next_clock;
            return Ok(hit);
        }
    }

    let bytes = read_bounded(file, config.max_index_bytes)?;
    let fresh = Arc::new(crate::store::load(config, &bytes)?);

    let mut cache = index_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let next_clock = cache.clock.saturating_add(1);
    if let Some(existing) = cache.entries.get_mut(&key) {
        existing.last_used = next_clock;
        let hit = Arc::clone(&existing.index);
        cache.clock = next_clock;
        return Ok(hit);
    }
    cache
        .entries
        .retain(|k, _| k.canonical_state_root != canonical_state_root);
    while cache.entries.len() >= MAX_CACHED_INDEXES {
        if let Some(oldest) = cache
            .entries
            .iter()
            .min_by_key(|(_, v)| v.last_used)
            .map(|(k, _)| k.clone())
        {
            cache.entries.remove(&oldest);
        } else {
            break;
        }
    }
    cache.clock = next_clock;
    cache.entries.insert(
        key,
        CachedIndexEntry {
            index: Arc::clone(&fresh),
            last_used: next_clock,
        },
    );
    Ok(fresh)
}

/// Fast-path check for compile callers: returns `true` only when `code_roots` is empty,
/// `index.sqlite3` does not exist yet, `vault_root` passes symlink checks and is a valid
/// directory, and `vault_root` contains zero `.md` files.
pub fn vault_is_empty_without_index(config: &Config) -> bool {
    if !config.code_roots.is_empty() || config.state_root.join("index.sqlite3").exists() {
        return false;
    }
    if no_links(&config.vault_root).is_err() || !config.vault_root.is_dir() {
        return false;
    }
    for entry in WalkDir::new(&config.vault_root)
        .follow_links(false)
        .max_depth(MAX_VAULT_DEPTH)
    {
        let Ok(entry) = entry else {
            return false;
        };
        if entry.file_type().is_symlink() {
            return false;
        }
        if entry.file_type().is_file()
            && entry
                .path()
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("md"))
        {
            return false;
        }
    }
    true
}

fn load_generation(config: &Config, require_current_roots: bool) -> Result<Index> {
    config.validate()?;
    let file = open_state_file(&config.state_root, "index.sqlite3", false)?;
    let bytes = read_bounded(file, config.max_index_bytes)?;
    if require_current_roots {
        crate::store::load(config, &bytes)
    } else {
        crate::store::load_for_rebuild(config, &bytes)
    }
}

#[derive(Debug)]
pub(crate) struct BuildBusy;
impl std::fmt::Display for BuildBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("index build already in progress")
    }
}
impl std::error::Error for BuildBusy {}

const MAX_VAULT_DEPTH: usize = 128;

fn count_vault_entry(visited: &mut usize, depth: usize, max_entries: usize) -> Result<()> {
    if depth != 0 {
        *visited += 1;
        ensure!(*visited <= max_entries, "vault entry count limit exceeded");
    }
    ensure!(depth <= MAX_VAULT_DEPTH, "vault depth limit exceeded");
    Ok(())
}

struct SnapshotFile {
    kind: Kind,
    path: String,
    snapshot: PathBuf,
    modified: u64,
}
#[derive(Default)]
struct SnapshotCollector {
    files: Vec<SnapshotFile>,
    bytes: u64,
    visited: usize,
}
impl SnapshotCollector {
    fn copy(&mut self, config: &Config, root: &Path, snapshot: &Path, kind: Kind) -> Result<()> {
        let max_entries = if config.code_roots.is_empty() {
            config.max_vault_entries
        } else {
            config.max_vault_entries.min(100_000)
        };
        let mut entries = WalkDir::new(root)
            .follow_links(false)
            .follow_root_links(false)
            .max_open(MAX_VAULT_DEPTH + 2)
            .into_iter();
        while let Some(entry) = entries.next() {
            let entry = entry?;
            // Count all visited names before filtering. Also count each code
            // root so multiple empty repositories cannot bypass the budget.
            if kind == Kind::Code && entry.depth() == 0 {
                count_vault_entry(&mut self.visited, 1, max_entries)?;
                ensure!(entry.file_type().is_dir(), "code root must be a directory");
                continue;
            }
            count_vault_entry(&mut self.visited, entry.depth(), max_entries)?;
            let name = entry.file_name().to_string_lossy();
            let ignored = match kind {
                Kind::Vault => name.starts_with('.'),
                Kind::Code => crate::code::ignored(&name),
            };
            if ignored {
                if entry.file_type().is_dir() {
                    entries.skip_current_dir();
                }
                continue;
            }
            ensure!(
                !entry.file_type().is_symlink(),
                "{} symlink forbidden",
                kind.as_str()
            );
            let supported = match kind {
                Kind::Vault => entry.path().extension().is_some_and(|e| e == "md"),
                Kind::Code => crate::code::supported(entry.path()),
            };
            if !entry.file_type().is_file() || !supported {
                continue;
            }
            ensure!(
                self.files.len() < config.max_snapshot_files,
                "snapshot file count limit exceeded"
            );
            let relative = entry.path().strip_prefix(root)?;
            let name = relative.to_str().context("non UTF-8 source path")?;
            let dest = snapshot.join(relative);
            private_directory(dest.parent().context("snapshot parent")?)?;
            let source = match kind {
                Kind::Vault => open_page(root, name, false)?,
                Kind::Code => open_source(root, name, false)?,
            };
            let modified = source
                .metadata()?
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)?
                .as_secs();
            let bytes = read_bounded(source, config.max_page_bytes)?;
            self.bytes = self
                .bytes
                .checked_add(bytes.len() as u64)
                .context("snapshot size overflow")?;
            ensure!(
                self.bytes <= config.max_index_bytes,
                "snapshot total byte limit exceeded"
            );
            let mut destination = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&dest)?;
            destination.set_permissions(fs::Permissions::from_mode(0o600))?;
            destination.write_all(&bytes)?;
            let path = match kind {
                Kind::Vault => name.to_owned(),
                Kind::Code => entry
                    .path()
                    .to_str()
                    .context("non UTF-8 source path")?
                    .to_owned(),
            };
            self.files.push(SnapshotFile {
                kind,
                path,
                snapshot: dest,
                modified,
            });
        }
        Ok(())
    }
}

pub fn build(config: &Config) -> Result<Index> {
    build_with_lock(config, true)
}

// HTTP work must not queue behind another process's rebuild.
pub(crate) fn try_build(config: &Config) -> Result<Index> {
    build_with_lock(config, false)
}

fn build_with_lock(config: &Config, wait: bool) -> Result<Index> {
    config.validate()?;
    no_links(&config.vault_root)?;
    no_links(&config.state_root)?;
    private_directory(&config.state_root)?;
    let vault = fs::canonicalize(&config.vault_root)?;
    let state = fs::canonicalize(&config.state_root)?;
    ensure!(
        !state.starts_with(&vault) && !vault.starts_with(&state),
        "vault and state roots must not overlap"
    );
    let lock = open_state_file(&state, "build.lock", true)?;
    if wait {
        FileExt::lock_exclusive(&lock)?;
    } else if let Err(err) = FileExt::try_lock_exclusive(&lock) {
        if err.kind() == fs2::lock_contended_error().kind() {
            return Err(BuildBusy.into());
        }
        return Err(err.into());
    }
    let previous = load_generation(config, false).ok();
    let snapshot = tempfile::Builder::new()
        .prefix("snapshot-")
        .tempdir_in(&state)?;
    fs::set_permissions(snapshot.path(), fs::Permissions::from_mode(0o700))?;
    let configured_roots = config.absolute_code_roots()?;
    let mut code_roots = Vec::new();
    for root in &configured_roots {
        no_links(root)?;
        // Keep the configured absolute path instead of following a potential
        // symlink replacement through canonicalize. open_source verifies all
        // components again at open time.
        ensure!(root.is_dir(), "code root must be a directory");
        ensure!(
            root.file_name()
                .is_some_and(|name| !crate::code::ignored(&name.to_string_lossy())),
            "code root must not be an ignored directory"
        );
        ensure!(
            !root.starts_with(&state) && !state.starts_with(root),
            "code and state roots must not overlap"
        );
        code_roots.push(root.clone());
    }
    code_roots.sort();
    ensure!(
        !code_roots
            .windows(2)
            .any(|pair| pair[1].starts_with(&pair[0])),
        "code roots must not overlap"
    );
    let mut collector = SnapshotCollector::default();
    collector.copy(config, &vault, snapshot.path(), Kind::Vault)?;
    for (i, root) in code_roots.iter().enumerate() {
        collector.copy(
            config,
            root,
            &snapshot.path().join(".code").join(i.to_string()),
            Kind::Code,
        )?;
    }
    let embedder = Embedder::new(config)?;
    // Probe discovers the current dimension even if all pages are cached.
    let probe = embedder.embed("memory index dimension probe", None);
    let mut dimension = probe
        .as_ref()
        .map(Vec::len)
        .or_else(|| previous.as_ref().and_then(|p| p.dimension));
    let mut pages = Vec::new();
    let mut chunks = Vec::new();
    let mut edges = Vec::new();
    let mut cached = HashMap::new();
    if let Some(previous) = previous.as_ref().filter(|p| p.dimension == dimension) {
        for chunk in &previous.chunks {
            cached
                .entry(chunk.digest.as_str())
                .or_insert(chunk.vector.as_ref());
        }
    }
    collector.files.sort_by(|a, b| {
        (a.kind == Kind::Code)
            .cmp(&(b.kind == Kind::Code))
            .then(a.snapshot.cmp(&b.snapshot))
    });
    for file in collector.files {
        let path = file.path;
        let text = String::from_utf8(read_bounded(
            File::open(file.snapshot)?,
            config.max_page_bytes,
        )?)?;
        let digest = format!("{:x}", Sha256::digest(text.as_bytes()));
        let (metadata, mut page_chunks) = match file.kind {
            Kind::Vault => {
                let (metadata, _) = crate::chunk::frontmatter(&text)?;
                edges.extend(crate::chunk::edges(&path, &text, &metadata));
                (
                    metadata,
                    crate::chunk::split(
                        &path,
                        &text,
                        config.max_chunk_tokens,
                        config.chunk_overlap_tokens,
                    )?,
                )
            }
            Kind::Code => (
                crate::chunk::Frontmatter::default(),
                crate::code::split(
                    &path,
                    &text,
                    config.max_chunk_tokens,
                    config.chunk_overlap_tokens,
                )?,
            ),
        };
        let mut uncached_indices: Vec<usize> = Vec::new();
        let mut uncached_texts: Vec<String> = Vec::new();
        for (ci, chunk) in page_chunks.iter_mut().enumerate() {
            if let Some(hit) = cached
                .get(chunk.digest.as_str())
                .and_then(|v| *v)
                .filter(|v| Some(v.len()) == dimension)
                .cloned()
            {
                chunk.vector = Some(hit);
            } else {
                uncached_indices.push(ci);
                uncached_texts.push(crate::chunk::contextual_breadcrumb(
                    &chunk.path,
                    &chunk.heading_path,
                    &chunk.text,
                ));
            }
        }
        if !uncached_texts.is_empty() {
            let refs: Vec<&str> = uncached_texts.iter().map(String::as_str).collect();
            let embedded = embedder.embed_batch(&refs, dimension);
            for (ci, maybe_vec) in uncached_indices.into_iter().zip(embedded) {
                if let Some(vec) = maybe_vec {
                    if dimension.is_none() {
                        dimension = Some(vec.len());
                    }
                    page_chunks[ci].vector = Some(vec);
                }
            }
        }
        let vector = page_chunks.first().and_then(|c| c.vector.clone());
        chunks.extend(page_chunks);
        pages.push(Page {
            kind: file.kind,
            path,
            text,
            digest,
            modified: file.modified,
            vector,
            metadata,
        });
    }
    let index = Index {
        schema: 3,
        model: config.model.clone(),
        dimension,
        built_at: chrono::Utc::now().to_rfc3339(),
        code_roots: configured_roots,
        pages,
        chunks,
        edges,
        database: None,
    };
    let database_path = snapshot.path().join("build.sqlite3");
    crate::store::write(&database_path, &index)?;
    let database_file = File::open(&database_path)?;
    ensure!(
        database_file.metadata()?.len() <= config.max_index_bytes,
        "serialized index exceeds byte limit"
    );
    database_file.sync_all()?;
    no_links(&state.join("index.sqlite3"))?;
    fs::rename(&database_path, state.join("index.sqlite3"))?;
    File::open(&state)?.sync_all()?;
    load(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vault_entry_budget_has_inclusive_count_and_depth_limits() {
        let mut visited = 0;
        count_vault_entry(&mut visited, 0, 2).unwrap();
        assert_eq!(visited, 0);
        count_vault_entry(&mut visited, 1, 2).unwrap();
        count_vault_entry(&mut visited, MAX_VAULT_DEPTH, 2).unwrap();
        assert_eq!(visited, 2);
        assert!(count_vault_entry(&mut visited, 1, 2).is_err());
        assert!(count_vault_entry(&mut 0, MAX_VAULT_DEPTH + 1, 2).is_err());
    }
}
