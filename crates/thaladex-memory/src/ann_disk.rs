//! Pure-Rust, zero-unsafe disk-backed quantized Vamana + asymmetric quantized
//! `.tseg` segment engine for million-scale vector search under bounded RAM.
//!
//! Architecture:
//! - Immutable `.tseg` binary segments (`magic = b"TDXSEG01"`, version 1) with
//!   canonical checked section offsets and a trailing 32-byte SHA-256 checksum
//!   verified on open.
//! - Streaming two-pass out-of-core builder ([`DiskSegmentBuilder`]) that keeps
//!   exact `f32` vectors strictly on disk while training spherical k-means++
//!   coarse centroids on a bounded reservoir and building a Vamana-style
//!   alpha-pruned navigable routing graph over the coarse centroids.
//! - Compact contiguous per-partition quantized storage supporting both 1-bit
//!   binary + asymmetric 4-bit ([`QuantMode::BinaryAsym4`]) and 1-bit binary +
//!   symmetric `i8` ([`QuantMode::BinarySymI8`]) codes.
//! - Bounded-RAM query execution ([`DiskSegment`] and [`DiskSegmentStore`]):
//!   - Stage 0: Vamana beam search over coarse centroids in RAM.
//!   - Stage 1: Contiguous partition quantized scoring backed by a strict
//!     `max_ram_bytes` LRU partition block cache.
//!   - Stage 2: Exact `f32` cosine rescoring for only the top `rescore_k`
//!     candidates read directly from disk via safe positioned I/O.

use crate::ann::{
    AnnIndex, AnnKey, dot_i8_i32, hamming_distance, int8_l2_norm, quantize_binary_into,
    quantize_int8, quantize_sym_i8_packed_into,
};
use anyhow::{Context, Result, anyhow};
use sha2::{Digest, Sha256};
use std::{
    cmp::Ordering as CmpOrdering,
    collections::{BinaryHeap, HashMap, HashSet, VecDeque},
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};
use tempfile::NamedTempFile;

/// Magic bytes identifying a Thaladex disk ANN segment file.
pub const TSEG_MAGIC: &[u8; 8] = b"TDXSEG01";

/// Current binary format version for `.tseg` files.
pub const TSEG_VERSION: u32 = 1;

/// Fixed size of the `.tseg` binary header in bytes.
pub const TSEG_HEADER_SIZE: usize = 128;

/// Fixed size of the trailing SHA-256 footer in bytes.
pub const TSEG_FOOTER_SIZE: usize = 32;

/// Maximum supported vector dimension in `.tseg` files.
pub const MAX_SEGMENT_DIM: u32 = 16_384;

/// Maximum supported Vamana routing graph degree.
pub const MAX_GRAPH_DEGREE: u16 = 128;

/// Default Vamana routing graph degree.
pub const DEFAULT_GRAPH_DEGREE: u16 = 24;

/// Default RAM budget for a segment or store (128 MiB).
pub const DEFAULT_MAX_RAM_BYTES: usize = 128 * 1024 * 1024;

/// Maximum number of coarse partitions per segment.
pub const MAX_PARTITIONS: usize = 2_048;

/// Hard upper bound on `top_k` per query to prevent unbounded transient allocations.
pub const MAX_SEARCH_TOP_K: usize = 4_096;

/// Hard upper bound on exact-rescore shortlist size per query.
pub const MAX_SEARCH_RESCORE_K: usize = 4_096;

/// Default deterministic seed for reservoir sampling and clustering.
const DEFAULT_SEED: u64 = 0x5444_5853_4547_3031;

/// Padding sentinel in Vamana adjacency lists.
const EMPTY_NEIGHBOR: u32 = u32::MAX;

/// Quantization layout stored alongside 1-bit binary codes in `.tseg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum QuantMode {
    /// 1-bit binary codes + asymmetric 4-bit per-vector codes (`min: f32`, `scale: f32`, packed nibbles).
    BinaryAsym4 = 1,
    /// 1-bit binary codes + symmetric `i8` per-vector codes (`inv_norm: f32`, `[i8; dim]`).
    BinarySymI8 = 2,
}

impl QuantMode {
    /// Parse a raw `quant_mode` header tag.
    pub fn from_u8(raw: u8) -> Result<Self> {
        match raw {
            1 => Ok(Self::BinaryAsym4),
            2 => Ok(Self::BinarySymI8),
            other => Err(anyhow!("unsupported .tseg quant_mode {other}")),
        }
    }

    /// Quantized record byte stride for a vector of dimension `dim`.
    pub fn quant_stride(self, dim: u32) -> Result<u64> {
        let d = u64::from(dim);
        match self {
            Self::BinaryAsym4 => {
                let packed = d.div_ceil(2);
                8u64.checked_add(packed)
                    .ok_or_else(|| anyhow!("quant stride overflow"))
            }
            Self::BinarySymI8 => 4u64
                .checked_add(d)
                .ok_or_else(|| anyhow!("quant stride overflow")),
        }
    }
}

/// Parsed 128-byte `.tseg` segment header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskSegmentHeader {
    pub version: u32,
    pub dim: u32,
    pub count: u64,
    pub graph_degree: u16,
    pub quant_mode: QuantMode,
    pub flags: u8,
    pub entry_point: u32,
    pub num_partitions: u32,
    pub centroids_offset: u64,
    pub graph_offset: u64,
    pub partitions_offset: u64,
    pub ids_offset: u64,
    pub binary_offset: u64,
    pub quant_offset: u64,
    pub exact_offset: u64,
    pub footer_offset: u64,
}

impl DiskSegmentHeader {
    /// Compute canonical layout header for the given segment parameters.
    fn canonical(
        dim: u32,
        count: u64,
        graph_degree: u16,
        quant_mode: QuantMode,
        entry_point: u32,
        num_partitions: u32,
    ) -> Result<Self> {
        if dim == 0 || dim > MAX_SEGMENT_DIM {
            return Err(anyhow!(
                "invalid segment dim {dim} (expected 1..={MAX_SEGMENT_DIM})"
            ));
        }
        if count == 0 {
            if num_partitions != 0 || entry_point != 0 {
                return Err(anyhow!(
                    "empty segment must have num_partitions == 0 and entry_point == 0"
                ));
            }
        } else {
            if num_partitions == 0 || u64::from(num_partitions) > count {
                return Err(anyhow!(
                    "invalid num_partitions {num_partitions} for count {count}"
                ));
            }
            if (num_partitions as usize) > MAX_PARTITIONS {
                return Err(anyhow!(
                    "invalid num_partitions {num_partitions} (exceeds MAX_PARTITIONS {MAX_PARTITIONS})"
                ));
            }
            if graph_degree == 0 || graph_degree > MAX_GRAPH_DEGREE {
                return Err(anyhow!(
                    "invalid graph_degree {graph_degree} (expected 1..={MAX_GRAPH_DEGREE})"
                ));
            }
            if entry_point >= num_partitions {
                return Err(anyhow!(
                    "entry_point {entry_point} out of bounds for num_partitions {num_partitions}"
                ));
            }
        }

        let d = u64::from(dim);
        let k = u64::from(num_partitions);
        let r = u64::from(graph_degree);
        let words_per_vec = d.div_ceil(64);
        let quant_stride = quant_mode.quant_stride(dim)?;

        let centroids_bytes = k
            .checked_mul(d)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("centroids_bytes overflow"))?;
        let graph_bytes = k
            .checked_mul(r)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("graph_bytes overflow"))?;
        let partitions_bytes = if num_partitions == 0 {
            0u64
        } else {
            k.checked_add(1)
                .and_then(|v| v.checked_mul(8))
                .ok_or_else(|| anyhow!("partitions_bytes overflow"))?
        };
        let ids_bytes = count
            .checked_mul(8)
            .ok_or_else(|| anyhow!("ids_bytes overflow"))?;
        let binary_bytes = count
            .checked_mul(words_per_vec)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| anyhow!("binary_bytes overflow"))?;
        let quant_bytes = count
            .checked_mul(quant_stride)
            .ok_or_else(|| anyhow!("quant_bytes overflow"))?;
        let exact_bytes = count
            .checked_mul(d)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("exact_bytes overflow"))?;

        let centroids_offset = TSEG_HEADER_SIZE as u64;
        let graph_offset = centroids_offset
            .checked_add(centroids_bytes)
            .ok_or_else(|| anyhow!("graph_offset overflow"))?;
        let partitions_offset = graph_offset
            .checked_add(graph_bytes)
            .ok_or_else(|| anyhow!("partitions_offset overflow"))?;
        let ids_offset = partitions_offset
            .checked_add(partitions_bytes)
            .ok_or_else(|| anyhow!("ids_offset overflow"))?;
        let binary_offset = ids_offset
            .checked_add(ids_bytes)
            .ok_or_else(|| anyhow!("binary_offset overflow"))?;
        let quant_offset = binary_offset
            .checked_add(binary_bytes)
            .ok_or_else(|| anyhow!("quant_offset overflow"))?;
        let exact_offset = quant_offset
            .checked_add(quant_bytes)
            .ok_or_else(|| anyhow!("exact_offset overflow"))?;
        let footer_offset = exact_offset
            .checked_add(exact_bytes)
            .ok_or_else(|| anyhow!("footer_offset overflow"))?;
        let _total_len = footer_offset
            .checked_add(TSEG_FOOTER_SIZE as u64)
            .ok_or_else(|| anyhow!("total segment length overflow"))?;

        Ok(Self {
            version: TSEG_VERSION,
            dim,
            count,
            graph_degree,
            quant_mode,
            flags: 0,
            entry_point,
            num_partitions,
            centroids_offset,
            graph_offset,
            partitions_offset,
            ids_offset,
            binary_offset,
            quant_offset,
            exact_offset,
            footer_offset,
        })
    }

    /// Encode header into canonical 128-byte little-endian representation.
    pub fn to_bytes(&self) -> [u8; TSEG_HEADER_SIZE] {
        let mut buf = [0u8; TSEG_HEADER_SIZE];
        buf[0..8].copy_from_slice(TSEG_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.dim.to_le_bytes());
        buf[16..24].copy_from_slice(&self.count.to_le_bytes());
        buf[24..26].copy_from_slice(&self.graph_degree.to_le_bytes());
        buf[26] = self.quant_mode as u8;
        buf[27] = self.flags;
        buf[28..32].copy_from_slice(&self.entry_point.to_le_bytes());
        buf[32..36].copy_from_slice(&self.num_partitions.to_le_bytes());
        buf[36..44].copy_from_slice(&self.centroids_offset.to_le_bytes());
        buf[44..52].copy_from_slice(&self.graph_offset.to_le_bytes());
        buf[52..60].copy_from_slice(&self.partitions_offset.to_le_bytes());
        buf[60..68].copy_from_slice(&self.ids_offset.to_le_bytes());
        buf[68..76].copy_from_slice(&self.binary_offset.to_le_bytes());
        buf[76..84].copy_from_slice(&self.quant_offset.to_le_bytes());
        buf[84..92].copy_from_slice(&self.exact_offset.to_le_bytes());
        buf[92..100].copy_from_slice(&self.footer_offset.to_le_bytes());
        buf
    }

    /// Decode and strictly validate a 128-byte `.tseg` header against `file_len`.
    pub fn from_bytes(buf: &[u8; TSEG_HEADER_SIZE], file_len: u64) -> Result<Self> {
        let min_len = (TSEG_HEADER_SIZE + TSEG_FOOTER_SIZE) as u64;
        if file_len < min_len {
            return Err(anyhow!(
                "segment file truncated: {file_len} bytes < minimum {min_len}"
            ));
        }
        if &buf[0..8] != TSEG_MAGIC {
            return Err(anyhow!("invalid .tseg magic header"));
        }
        let version = read_u32_le(buf, 8);
        if version != TSEG_VERSION {
            return Err(anyhow!(
                "unsupported .tseg version {version} (expected {TSEG_VERSION})"
            ));
        }
        let dim = read_u32_le(buf, 12);
        let count = read_u64_le(buf, 16);
        let graph_degree = read_u16_le(buf, 24);
        let quant_mode = QuantMode::from_u8(buf[26])?;
        let flags = buf[27];
        if flags != 0 {
            return Err(anyhow!("unsupported .tseg flags {flags:#x}"));
        }
        let entry_point = read_u32_le(buf, 28);
        let num_partitions = read_u32_le(buf, 32);
        let centroids_offset = read_u64_le(buf, 36);
        let graph_offset = read_u64_le(buf, 44);
        let partitions_offset = read_u64_le(buf, 52);
        let ids_offset = read_u64_le(buf, 60);
        let binary_offset = read_u64_le(buf, 68);
        let quant_offset = read_u64_le(buf, 76);
        let exact_offset = read_u64_le(buf, 84);
        let footer_offset = read_u64_le(buf, 92);
        if buf[100..128].iter().any(|&b| b != 0) {
            return Err(anyhow!("non-zero reserved bytes in .tseg header"));
        }

        let expected = Self::canonical(
            dim,
            count,
            graph_degree,
            quant_mode,
            entry_point,
            num_partitions,
        )?;
        if centroids_offset != expected.centroids_offset
            || graph_offset != expected.graph_offset
            || partitions_offset != expected.partitions_offset
            || ids_offset != expected.ids_offset
            || binary_offset != expected.binary_offset
            || quant_offset != expected.quant_offset
            || exact_offset != expected.exact_offset
            || footer_offset != expected.footer_offset
        {
            return Err(anyhow!("corrupt or non-canonical .tseg section offsets"));
        }

        let expected_file_len = expected
            .footer_offset
            .checked_add(TSEG_FOOTER_SIZE as u64)
            .ok_or_else(|| anyhow!("footer_offset overflow"))?;
        if file_len != expected_file_len {
            return Err(anyhow!(
                "segment file size mismatch: actual {file_len} bytes != expected {expected_file_len}"
            ));
        }

        Ok(expected)
    }

    /// Number of 64-bit words per binary-quantized vector.
    #[inline]
    pub fn words_per_vec(&self) -> usize {
        (self.dim as usize).div_ceil(64)
    }

    /// Byte stride of one quantized vector entry in the `quant` section.
    #[inline]
    pub fn quant_stride(&self) -> usize {
        self.quant_mode
            .quant_stride(self.dim)
            .expect("validated header stride") as usize
    }
}

/// Configuration for building an immutable `.tseg` segment.
#[derive(Debug, Clone)]
pub struct DiskSegmentBuildConfig {
    /// Vector dimension (`1..=16384`).
    pub dim: usize,
    /// Vamana routing graph max out-degree (`1..=128`, default `24`).
    pub graph_degree: u16,
    /// Quantization layout stored alongside 1-bit binary codes.
    pub quant_mode: QuantMode,
    /// Optional explicit coarse partition count (`None` selects adaptively).
    pub num_partitions: Option<usize>,
    /// Number of spherical Lloyd iterations after k-means++ initialization.
    pub kmeans_iters: usize,
    /// Vamana RobustPrune diversity parameter (`>= 1.0`, default `1.2`).
    pub vamana_alpha: f32,
    /// Maximum number of vectors retained in the training reservoir.
    pub reservoir_size: usize,
    /// Directory for temporary streaming scratch files during build.
    pub temp_dir: Option<PathBuf>,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Worker thread count (`0` = auto up to 8 threads).
    pub build_threads: usize,
}

impl DiskSegmentBuildConfig {
    /// Create a default configuration for vectors of dimension `dim`.
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            graph_degree: DEFAULT_GRAPH_DEGREE,
            quant_mode: QuantMode::BinaryAsym4,
            num_partitions: None,
            kmeans_iters: 6,
            vamana_alpha: 1.2,
            reservoir_size: 16_384,
            temp_dir: None,
            seed: DEFAULT_SEED,
            build_threads: 0,
        }
    }
}

/// Summary returned after publishing a `.tseg` segment.
#[derive(Debug, Clone)]
pub struct DiskSegmentBuildReport {
    pub path: PathBuf,
    pub count: u64,
    pub dim: u32,
    pub num_partitions: u32,
    pub graph_degree: u16,
    pub quant_mode: QuantMode,
    pub disk_bytes: u64,
    pub sha256_hex: String,
}

/// Configuration for opening an existing `.tseg` segment.
#[derive(Debug, Clone)]
pub struct DiskSegmentOpenConfig {
    /// Strict upper bound on resident metadata + partition block cache RAM.
    pub max_ram_bytes: usize,
    /// Verify the trailing SHA-256 footer over the entire file on open.
    pub verify_checksum: bool,
}

impl Default for DiskSegmentOpenConfig {
    fn default() -> Self {
        Self {
            max_ram_bytes: DEFAULT_MAX_RAM_BYTES,
            verify_checksum: true,
        }
    }
}

/// Per-query search tuning knobs (`0` = adaptive default).
#[derive(Debug, Clone, Copy, Default)]
pub struct DiskSearchParams {
    /// Number of coarse partitions to probe (`0` = adaptive).
    pub nprobe: usize,
    /// Vamana beam search width over coarse centroids (`0` = adaptive).
    pub beam_width: usize,
    /// Number of top quantized candidates rescored against exact on-disk `f32` (`0` = adaptive).
    pub rescore_k: usize,
}

/// Single search result hit from a disk segment or multi-segment store.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiskSearchHit {
    pub record_id: i64,
    pub score: f32,
}

/// Per-query execution statistics from [`DiskSegment::search_with_params`].
#[derive(Debug, Clone, Default)]
pub struct DiskSearchStats {
    pub elapsed_ms: f64,
    pub partitions_probed: usize,
    pub candidates_quant_scored: usize,
    pub disk_reads_exact: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
}

/// Aggregate telemetry reported by [`DiskSegmentStore::telemetry`].
#[derive(Debug, Clone, Default)]
pub struct DiskStoreTelemetry {
    pub segment_count: usize,
    pub total_vectors: u64,
    pub delta_vectors: usize,
    pub estimated_ram_bytes: usize,
    pub disk_bytes: u64,
    pub last_search_ms: f64,
    pub disk_reads_exact: u64,
    pub total_searches: u64,
}

// ---------------------------------------------------------------------------
// Safe file open (O_NOFOLLOW) and positioned I/O helpers (0 unsafe)
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn open_readonly_nofollow(path: &Path) -> Result<File> {
    use rustix::fs::{Mode, OFlags, open as rustix_open};
    let fd = rustix_open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK,
        Mode::empty(),
    )
    .map_err(|err| anyhow!("failed to open segment {} safely: {err}", path.display()))?;
    let file = File::from(fd);
    let meta = file
        .metadata()
        .with_context(|| format!("failed to stat segment {}", path.display()))?;
    if !meta.is_file() {
        return Err(anyhow!(
            "segment path {} is not a regular file",
            path.display()
        ));
    }
    Ok(file)
}

#[cfg(not(unix))]
fn open_readonly_nofollow(path: &Path) -> Result<File> {
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("failed to stat segment {}", path.display()))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(anyhow!(
            "segment path {} must be a regular non-symlink file",
            path.display()
        ));
    }
    File::open(path).with_context(|| format!("failed to open segment {}", path.display()))
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) {
    if let Some(parent) = path.parent()
        && let Ok(dir) = File::open(parent)
    {
        let _ = dir.sync_all();
    }
}

#[cfg(not(unix))]
fn sync_parent_dir(_path: &Path) {}

struct PositionalFile {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
}

impl PositionalFile {
    fn new(file: File) -> Self {
        Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
        }
    }

    #[cfg(unix)]
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> Result<()> {
        use std::os::unix::fs::FileExt;
        self.file
            .read_exact_at(buf, offset)
            .with_context(|| format!("positioned read failed at offset {offset}"))
    }

    #[cfg(not(unix))]
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> Result<()> {
        let mut guard = self
            .file
            .lock()
            .map_err(|_| anyhow!("segment file lock poisoned"))?;
        guard.seek(SeekFrom::Start(offset))?;
        guard
            .read_exact(buf)
            .with_context(|| format!("positioned read failed at offset {offset}"))
    }
}

#[cfg(unix)]
fn write_all_at(file: &mut File, buf: &[u8], offset: u64) -> Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(buf, offset)
        .with_context(|| format!("positioned write failed at offset {offset}"))
}

#[cfg(not(unix))]
fn write_all_at(file: &mut File, buf: &[u8], offset: u64) -> Result<()> {
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(buf)
        .with_context(|| format!("positioned write failed at offset {offset}"))
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & math / quantization primitives
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    #[inline]
    fn gen_range_u64(&mut self, upper: u64) -> u64 {
        if upper <= 1 {
            return 0;
        }
        self.next_u64() % upper
    }
}

#[inline]
fn read_u16_le(buf: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([buf[offset], buf[offset + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
}

#[inline]
fn read_u64_le(buf: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
        buf[offset + 4],
        buf[offset + 5],
        buf[offset + 6],
        buf[offset + 7],
    ])
}

#[inline]
fn read_f32_le(buf: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
}

fn normalize_l2_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    if src.len() != dst.len() || src.is_empty() {
        return Err(anyhow!(
            "vector dimension mismatch: got {}, expected {}",
            src.len(),
            dst.len()
        ));
    }
    let mut norm_sq = 0.0_f64;
    for &x in src {
        if !x.is_finite() {
            return Err(anyhow!("vector contains non-finite value"));
        }
        norm_sq += f64::from(x) * f64::from(x);
    }
    if norm_sq <= 0.0 || !norm_sq.is_finite() {
        return Err(anyhow!("vector must have non-zero finite L2 norm"));
    }
    let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
    for (out, &x) in dst.iter_mut().zip(src.iter()) {
        *out = x * inv_norm;
    }
    Ok(())
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn dot_f32_le_bytes(query: &[f32], le_bytes: &[u8]) -> f32 {
    let (chunks, _) = le_bytes.as_chunks::<4>();
    debug_assert_eq!(query.len(), chunks.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let (q_groups, q_rem) = query.as_chunks::<4>();
    let (b_groups, b_rem) = chunks.as_chunks::<4>();
    for (qg, bg) in q_groups.iter().zip(b_groups.iter()) {
        s0 += qg[0] * f32::from_le_bytes(bg[0]);
        s1 += qg[1] * f32::from_le_bytes(bg[1]);
        s2 += qg[2] * f32::from_le_bytes(bg[2]);
        s3 += qg[3] * f32::from_le_bytes(bg[3]);
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&q, b) in q_rem.iter().zip(b_rem.iter()) {
        sum += q * f32::from_le_bytes(*b);
    }
    sum
}

/// Encode a normalized vector into `min_val: f32`, `scale: f32`, and `ceil(dim/2)` packed 4-bit nibbles.
fn quantize_asym4_into(vec: &[f32], out: &mut [u8]) {
    let packed_len = vec.len().div_ceil(2);
    debug_assert_eq!(out.len(), 8 + packed_len);
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for &x in vec {
        if x < min_val {
            min_val = x;
        }
        if x > max_val {
            max_val = x;
        }
    }
    let range = max_val - min_val;
    let (scale, inv_scale) = if range > 0.0 && range.is_finite() {
        (range / 15.0, 15.0 / range)
    } else {
        (0.0, 0.0)
    };
    out[0..4].copy_from_slice(&min_val.to_le_bytes());
    out[4..8].copy_from_slice(&scale.to_le_bytes());
    let dst = &mut out[8..];
    for (pair_idx, pair) in vec.chunks(2).enumerate() {
        let lo = ((pair[0] - min_val) * inv_scale).round().clamp(0.0, 15.0) as u8;
        let hi = if pair.len() > 1 {
            ((pair[1] - min_val) * inv_scale).round().clamp(0.0, 15.0) as u8
        } else {
            0u8
        };
        dst[pair_idx] = (lo & 0x0F) | ((hi & 0x0F) << 4);
    }
}

/// Prepared query representation for fast asymmetric 4-bit scoring.
struct Asym4Query {
    q_sum: f32,
    q_scale: f32,
    /// Query quantized to signed 12-bit integers (`-2047..=2047`), padded to even length.
    q_i16_even: Vec<i16>,
}

impl Asym4Query {
    fn new(query: &[f32]) -> Self {
        let mut q_sum = 0.0_f32;
        let mut max_abs = 0.0_f32;
        for &x in query {
            q_sum += x;
            let ax = x.abs();
            if ax > max_abs {
                max_abs = ax;
            }
        }
        let even_len = query.len().div_ceil(2) * 2;
        let mut q_i16_even = vec![0i16; even_len];
        let q_scale = if max_abs > 0.0 {
            let inv = 2047.0 / max_abs;
            for (dst, &x) in q_i16_even.iter_mut().zip(query.iter()) {
                *dst = (x * inv).round().clamp(-2047.0, 2047.0) as i16;
            }
            max_abs / 2047.0
        } else {
            0.0
        };
        Self {
            q_sum,
            q_scale,
            q_i16_even,
        }
    }

    #[inline]
    fn score(&self, record: &[u8]) -> f32 {
        let min_val = read_f32_le(record, 0);
        let scale = read_f32_le(record, 4);
        let packed = &record[8..];
        let q = &self.q_i16_even;
        debug_assert_eq!(packed.len() * 2, q.len());

        let mut acc0 = 0i32;
        let mut acc1 = 0i32;
        let mut acc2 = 0i32;
        let mut acc3 = 0i32;

        let (p_chunks, p_rem) = packed.as_chunks::<4>();
        let (q_chunks, q_rem) = q.as_chunks::<8>();
        for (pc, qc) in p_chunks.iter().zip(q_chunks.iter()) {
            let b0 = pc[0];
            let b1 = pc[1];
            let b2 = pc[2];
            let b3 = pc[3];
            acc0 += i32::from(qc[0]) * i32::from(b0 & 0x0F) + i32::from(qc[1]) * i32::from(b0 >> 4);
            acc1 += i32::from(qc[2]) * i32::from(b1 & 0x0F) + i32::from(qc[3]) * i32::from(b1 >> 4);
            acc2 += i32::from(qc[4]) * i32::from(b2 & 0x0F) + i32::from(qc[5]) * i32::from(b2 >> 4);
            acc3 += i32::from(qc[6]) * i32::from(b3 & 0x0F) + i32::from(qc[7]) * i32::from(b3 >> 4);
        }
        let mut total = (acc0 + acc1) + (acc2 + acc3);
        for (idx, &b) in p_rem.iter().enumerate() {
            let qi = idx * 2;
            total += i32::from(q_rem[qi]) * i32::from(b & 0x0F)
                + i32::from(q_rem[qi + 1]) * i32::from(b >> 4);
        }
        min_val * self.q_sum + (scale * self.q_scale) * (total as f32)
    }
}

/// Prepared query representation for symmetric `i8` scoring.
struct SymI8Query {
    q_i8: Vec<i8>,
    q_inv_norm: f32,
}

impl SymI8Query {
    fn new(query: &[f32]) -> Self {
        let (q_i8, _) = quantize_int8(query);
        let norm = int8_l2_norm(&q_i8);
        let q_inv_norm = if norm > 0.0 && norm.is_finite() {
            1.0 / norm
        } else {
            0.0
        };
        Self { q_i8, q_inv_norm }
    }

    #[inline]
    fn score(&self, record: &[u8]) -> f32 {
        let inv_norm = read_f32_le(record, 0);
        if inv_norm == 0.0 || self.q_inv_norm == 0.0 {
            return 0.0;
        }
        let raw = &record[4..];
        let dot = dot_i8_u8(&self.q_i8, raw);
        (dot as f32) * self.q_inv_norm * inv_norm
    }
}

#[inline]
fn dot_i8_u8(a: &[i8], b_raw: &[u8]) -> i32 {
    debug_assert_eq!(a.len(), b_raw.len());
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    let mut s4 = 0i32;
    let mut s5 = 0i32;
    let mut s6 = 0i32;
    let mut s7 = 0i32;

    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b_raw.as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += i32::from(ac[0]) * i32::from(bc[0] as i8);
        s1 += i32::from(ac[1]) * i32::from(bc[1] as i8);
        s2 += i32::from(ac[2]) * i32::from(bc[2] as i8);
        s3 += i32::from(ac[3]) * i32::from(bc[3] as i8);
        s4 += i32::from(ac[4]) * i32::from(bc[4] as i8);
        s5 += i32::from(ac[5]) * i32::from(bc[5] as i8);
        s6 += i32::from(ac[6]) * i32::from(bc[6] as i8);
        s7 += i32::from(ac[7]) * i32::from(bc[7] as i8);
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += i32::from(x) * i32::from(y as i8);
    }
    sum
}

// ---------------------------------------------------------------------------
// Spherical K-Means++ & Vamana alpha-pruned routing graph
// ---------------------------------------------------------------------------

fn resolve_threads(requested: usize) -> usize {
    if requested > 0 {
        return requested;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8)
}

fn choose_num_partitions(count: u64, explicit: Option<usize>) -> usize {
    if count == 0 {
        return 0;
    }
    if let Some(k) = explicit {
        return k.max(1).min(count as usize).min(MAX_PARTITIONS);
    }
    if count <= 64 {
        return 1;
    }
    let heuristic = ((count as f64).sqrt() * 2.0) as usize;
    heuristic
        .clamp(1, MAX_PARTITIONS)
        .min((count as usize / 16).max(1))
}

fn train_spherical_kmeans(
    samples: &[f32],
    n_samples: usize,
    dim: usize,
    k: usize,
    iters: usize,
    seed: u64,
    threads: usize,
) -> Vec<f32> {
    assert!(n_samples >= k && k >= 1);
    let mut rng = SplitMix64::new(seed);
    let mut centroids = vec![0.0_f32; k * dim];

    // 1. K-means++ initialization on the unit hypersphere.
    let first = rng.gen_range_u64(n_samples as u64) as usize;
    centroids[0..dim].copy_from_slice(&samples[first * dim..(first + 1) * dim]);

    let mut min_dist_sq = vec![f32::INFINITY; n_samples];
    for c_idx in 0..k {
        let c_vec = &centroids[c_idx * dim..(c_idx + 1) * dim];
        if threads > 1 && n_samples >= 512 {
            let chunk = n_samples.div_ceil(threads);
            std::thread::scope(|s| {
                for (t_idx, dist_slice) in min_dist_sq.chunks_mut(chunk).enumerate() {
                    let start = t_idx * chunk;
                    s.spawn(move || {
                        for (local_i, d_slot) in dist_slice.iter_mut().enumerate() {
                            let s_idx = start + local_i;
                            let v = &samples[s_idx * dim..(s_idx + 1) * dim];
                            let d2 = (2.0 - 2.0 * dot_f32(v, c_vec)).max(0.0);
                            if d2 < *d_slot {
                                *d_slot = d2;
                            }
                        }
                    });
                }
            });
        } else {
            for (s_idx, d_slot) in min_dist_sq.iter_mut().enumerate() {
                let v = &samples[s_idx * dim..(s_idx + 1) * dim];
                let d2 = (2.0 - 2.0 * dot_f32(v, c_vec)).max(0.0);
                if d2 < *d_slot {
                    *d_slot = d2;
                }
            }
        }

        if c_idx + 1 == k {
            break;
        }
        let total: f64 = min_dist_sq.iter().map(|&d| f64::from(d)).sum();
        let next_idx = if total <= 0.0 || !total.is_finite() {
            rng.gen_range_u64(n_samples as u64) as usize
        } else {
            let target = rng.next_f64() * total;
            let mut acc = 0.0_f64;
            let mut chosen = n_samples - 1;
            for (idx, &d) in min_dist_sq.iter().enumerate() {
                acc += f64::from(d);
                if acc >= target {
                    chosen = idx;
                    break;
                }
            }
            chosen
        };
        centroids[(c_idx + 1) * dim..(c_idx + 2) * dim]
            .copy_from_slice(&samples[next_idx * dim..(next_idx + 1) * dim]);
    }

    if k == 1 {
        // Compute exact mean of samples and normalize.
        let mut mean = vec![0.0_f64; dim];
        for s_idx in 0..n_samples {
            let v = &samples[s_idx * dim..(s_idx + 1) * dim];
            for (m, &x) in mean.iter_mut().zip(v.iter()) {
                *m += f64::from(x);
            }
        }
        let norm = mean.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 0.0 {
            for (dst, m) in centroids.iter_mut().zip(mean.iter()) {
                *dst = (*m / norm) as f32;
            }
        }
        return centroids;
    }

    // 2. Spherical Lloyd iterations with deterministic parallel reduction.
    let mut assignments = vec![0u32; n_samples];
    let mut best_sims = vec![f32::NEG_INFINITY; n_samples];
    for _ in 0..iters {
        let centroids_ref = &centroids;
        if threads > 1 && n_samples >= 256 {
            let chunk = n_samples.div_ceil(threads);
            std::thread::scope(|s| {
                for (t_idx, (a_slice, sim_slice)) in assignments
                    .chunks_mut(chunk)
                    .zip(best_sims.chunks_mut(chunk))
                    .enumerate()
                {
                    let start = t_idx * chunk;
                    s.spawn(move || {
                        for (local_i, (a_out, sim_out)) in
                            a_slice.iter_mut().zip(sim_slice.iter_mut()).enumerate()
                        {
                            let s_idx = start + local_i;
                            let v = &samples[s_idx * dim..(s_idx + 1) * dim];
                            let mut best_c = 0u32;
                            let mut best_sim = f32::NEG_INFINITY;
                            for c_idx in 0..k {
                                let c = &centroids_ref[c_idx * dim..(c_idx + 1) * dim];
                                let sim = dot_f32(v, c);
                                if sim > best_sim {
                                    best_sim = sim;
                                    best_c = c_idx as u32;
                                }
                            }
                            *a_out = best_c;
                            *sim_out = best_sim;
                        }
                    });
                }
            });
        } else {
            for s_idx in 0..n_samples {
                let v = &samples[s_idx * dim..(s_idx + 1) * dim];
                let mut best_c = 0u32;
                let mut best_sim = f32::NEG_INFINITY;
                for c_idx in 0..k {
                    let c = &centroids_ref[c_idx * dim..(c_idx + 1) * dim];
                    let sim = dot_f32(v, c);
                    if sim > best_sim {
                        best_sim = sim;
                        best_c = c_idx as u32;
                    }
                }
                assignments[s_idx] = best_c;
                best_sims[s_idx] = best_sim;
            }
        }

        let mut sums = vec![0.0_f64; k * dim];
        let mut counts = vec![0u64; k];
        for s_idx in 0..n_samples {
            let c_idx = assignments[s_idx] as usize;
            counts[c_idx] += 1;
            let dst = &mut sums[c_idx * dim..(c_idx + 1) * dim];
            let v = &samples[s_idx * dim..(s_idx + 1) * dim];
            for (acc, &x) in dst.iter_mut().zip(v.iter()) {
                *acc += f64::from(x);
            }
        }

        // Order samples by worst similarity in case any centroid needs reseeding.
        let mut worst_candidates: Option<Vec<usize>> = None;
        let mut worst_cursor = 0usize;
        for c_idx in 0..k {
            if counts[c_idx] == 0 {
                let order = worst_candidates.get_or_insert_with(|| {
                    let mut idxs: Vec<usize> = (0..n_samples).collect();
                    idxs.sort_by(|&a, &b| {
                        best_sims[a]
                            .total_cmp(&best_sims[b])
                            .then_with(|| a.cmp(&b))
                    });
                    idxs
                });
                let pick = order[worst_cursor % order.len()];
                worst_cursor += 1;
                centroids[c_idx * dim..(c_idx + 1) * dim]
                    .copy_from_slice(&samples[pick * dim..(pick + 1) * dim]);
            } else {
                let sum_slice = &sums[c_idx * dim..(c_idx + 1) * dim];
                let norm = sum_slice.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm > 0.0 {
                    let inv = 1.0 / norm;
                    let dst = &mut centroids[c_idx * dim..(c_idx + 1) * dim];
                    for (out, &acc) in dst.iter_mut().zip(sum_slice.iter()) {
                        *out = (acc * inv) as f32;
                    }
                }
            }
        }
    }

    centroids
}

fn robust_prune(
    centroids: &[f32],
    dim: usize,
    node: usize,
    candidates: &[(u32, f32)],
    max_degree: usize,
    alpha: f32,
) -> Vec<u32> {
    // Candidates are `(neighbor_id, squared_l2_dist)` sorted ascending by distance.
    let mut sorted: Vec<(u32, f32)> = candidates
        .iter()
        .copied()
        .filter(|&(id, _)| id as usize != node)
        .collect();
    sorted.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    sorted.dedup_by_key(|item| item.0);

    let mut out = Vec::with_capacity(max_degree);
    let mut pruned = vec![false; sorted.len()];

    for i in 0..sorted.len() {
        if pruned[i] {
            continue;
        }
        let (p_star, _d_u_pstar) = sorted[i];
        out.push(p_star);
        if out.len() >= max_degree {
            break;
        }
        let p_star_vec = &centroids[p_star as usize * dim..(p_star as usize + 1) * dim];
        for j in (i + 1)..sorted.len() {
            if pruned[j] {
                continue;
            }
            let (cand, d_u_cand) = sorted[j];
            let cand_vec = &centroids[cand as usize * dim..(cand as usize + 1) * dim];
            let d_pstar_cand = (2.0 - 2.0 * dot_f32(p_star_vec, cand_vec)).max(0.0);
            if alpha * d_pstar_cand <= d_u_cand {
                pruned[j] = true;
            }
        }
    }

    // Backfill closest pruned neighbors if graph would otherwise be sparse.
    let min_deg = (max_degree / 2).min(sorted.len());
    if out.len() < min_deg {
        for &(cand, _) in &sorted {
            if out.len() >= min_deg {
                break;
            }
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
    }

    out
}

fn build_vamana_graph(
    centroids: &[f32],
    k: usize,
    dim: usize,
    degree: usize,
    alpha: f32,
    threads: usize,
) -> (u32, Vec<u32>) {
    if k == 0 {
        return (0, Vec::new());
    }
    if k == 1 {
        return (0, vec![EMPTY_NEIGHBOR; degree]);
    }

    // Compute medoid entry point (centroid closest to the normalized mean).
    let mut mean = vec![0.0_f64; dim];
    for c_idx in 0..k {
        let v = &centroids[c_idx * dim..(c_idx + 1) * dim];
        for (m, &x) in mean.iter_mut().zip(v.iter()) {
            *m += f64::from(x);
        }
    }
    let norm = mean.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mean_f32: Vec<f32> = if norm > 0.0 {
        mean.iter().map(|&x| (x / norm) as f32).collect()
    } else {
        centroids[0..dim].to_vec()
    };
    let mut entry_point = 0u32;
    let mut best_medoid_sim = f32::NEG_INFINITY;
    for c_idx in 0..k {
        let sim = dot_f32(&mean_f32, &centroids[c_idx * dim..(c_idx + 1) * dim]);
        if sim > best_medoid_sim {
            best_medoid_sim = sim;
            entry_point = c_idx as u32;
        }
    }

    let pool_cap = (degree * 4).min(k - 1);
    let mut candidate_pools: Vec<Vec<(u32, f32)>> = vec![Vec::new(); k];

    // Step 1: Discover top-`pool_cap` candidate neighbors per centroid in parallel.
    if threads > 1 && k >= 64 {
        let chunk = k.div_ceil(threads);
        std::thread::scope(|s| {
            for (t_idx, pool_slice) in candidate_pools.chunks_mut(chunk).enumerate() {
                let start = t_idx * chunk;
                s.spawn(move || {
                    let mut dists = Vec::with_capacity(k);
                    for (local_i, out_pool) in pool_slice.iter_mut().enumerate() {
                        let u = start + local_i;
                        let u_vec = &centroids[u * dim..(u + 1) * dim];
                        dists.clear();
                        for v in 0..k {
                            if v == u {
                                continue;
                            }
                            let v_vec = &centroids[v * dim..(v + 1) * dim];
                            let d2 = (2.0 - 2.0 * dot_f32(u_vec, v_vec)).max(0.0);
                            dists.push((v as u32, d2));
                        }
                        if dists.len() > pool_cap {
                            dists.select_nth_unstable_by(pool_cap, |a, b| {
                                a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
                            });
                            dists.truncate(pool_cap);
                        }
                        dists.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                        *out_pool = dists.clone();
                    }
                });
            }
        });
    } else {
        let mut dists = Vec::with_capacity(k);
        for (u, out_pool) in candidate_pools.iter_mut().enumerate() {
            let u_vec = &centroids[u * dim..(u + 1) * dim];
            dists.clear();
            for v in 0..k {
                if v == u {
                    continue;
                }
                let v_vec = &centroids[v * dim..(v + 1) * dim];
                let d2 = (2.0 - 2.0 * dot_f32(u_vec, v_vec)).max(0.0);
                dists.push((v as u32, d2));
            }
            if dists.len() > pool_cap {
                dists.select_nth_unstable_by(pool_cap, |a, b| {
                    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
                });
                dists.truncate(pool_cap);
            }
            dists.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            *out_pool = dists.clone();
        }
    }

    // Step 2: Apply Vamana RobustPrune on each node.
    let mut adj: Vec<Vec<u32>> = (0..k)
        .map(|u| robust_prune(centroids, dim, u, &candidate_pools[u], degree, alpha))
        .collect();

    // Step 3: Add reverse edges to guarantee bidirectional navigability.
    let mut reverse_edges: Vec<Vec<u32>> = vec![Vec::new(); k];
    for (u, neighbors) in adj.iter().enumerate() {
        for &v in neighbors {
            reverse_edges[v as usize].push(u as u32);
        }
    }
    for v in 0..k {
        if reverse_edges[v].is_empty() {
            continue;
        }
        let mut merged = adj[v].clone();
        merged.extend(reverse_edges[v].iter().copied());
        merged.sort_unstable();
        merged.dedup();
        if merged.len() <= degree {
            adj[v] = merged;
        } else {
            let v_vec = &centroids[v * dim..(v + 1) * dim];
            let cands: Vec<(u32, f32)> = merged
                .into_iter()
                .map(|nbr| {
                    let n_vec = &centroids[nbr as usize * dim..(nbr as usize + 1) * dim];
                    let d2 = (2.0 - 2.0 * dot_f32(v_vec, n_vec)).max(0.0);
                    (nbr, d2)
                })
                .collect();
            adj[v] = robust_prune(centroids, dim, v, &cands, degree, alpha);
        }
    }

    // Pack into fixed-stride `k * degree` matrix padded with `EMPTY_NEIGHBOR`.
    let mut flat = vec![EMPTY_NEIGHBOR; k * degree];
    for (u, neighbors) in adj.iter().enumerate() {
        let row = &mut flat[u * degree..(u + 1) * degree];
        for (dst, &nbr) in row.iter_mut().zip(neighbors.iter()) {
            *dst = nbr;
        }
    }
    (entry_point, flat)
}

#[derive(Debug, Clone, Copy)]
struct ScoredId {
    score: f32,
    id: u32,
}

impl PartialEq for ScoredId {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for ScoredId {}

impl PartialOrd for ScoredId {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredId {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.id.cmp(&self.id))
    }
}

#[derive(Debug, Clone, Copy)]
struct MinScoredSlot {
    score: f32,
    slot: u64,
    record_id: i64,
}

impl PartialEq for MinScoredSlot {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for MinScoredSlot {}

impl PartialOrd for MinScoredSlot {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinScoredSlot {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Reversed ordering so BinaryHeap behaves as a min-heap on `score`.
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.record_id.cmp(&other.record_id))
            .then_with(|| self.slot.cmp(&other.slot))
    }
}

struct RoutingGraph<'a> {
    centroids: &'a [f32],
    graph: &'a [u32],
    k: usize,
    dim: usize,
    degree: usize,
    entry_point: u32,
}

/// Greedy Vamana beam search over coarse centroids, returning top `nprobe` `(partition_id, sim)`.
fn vamana_beam_search_f32(
    routing: &RoutingGraph<'_>,
    query: &[f32],
    nprobe: usize,
    beam_width: usize,
) -> Vec<(u32, f32)> {
    let centroids = routing.centroids;
    let graph = routing.graph;
    let k = routing.k;
    let dim = routing.dim;
    let degree = routing.degree;
    let entry_point = routing.entry_point;
    if k == 0 || nprobe == 0 {
        return Vec::new();
    }
    let want = nprobe.min(k);
    let beam = beam_width.max(want).min(k);

    // For small K where beam covers a substantial fraction of centroids, scan directly.
    if k <= beam.saturating_mul(2) {
        let mut all: Vec<(u32, f32)> = (0..k)
            .map(|c| {
                let sim = dot_f32(query, &centroids[c * dim..(c + 1) * dim]);
                (c as u32, sim)
            })
            .collect();
        if all.len() > want {
            all.select_nth_unstable_by(want, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            all.truncate(want);
        }
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        return all;
    }

    let mut visited = vec![0u64; k.div_ceil(64)];
    let mark_visited = |bits: &mut [u64], id: u32| -> bool {
        let idx = (id as usize) >> 6;
        let mask = 1u64 << (id & 63);
        let already = (bits[idx] & mask) != 0;
        bits[idx] |= mask;
        !already
    };

    let entry_sim = dot_f32(
        query,
        &centroids[entry_point as usize * dim..(entry_point as usize + 1) * dim],
    );
    mark_visited(&mut visited, entry_point);

    let mut frontier = BinaryHeap::with_capacity(beam * 2);
    frontier.push(ScoredId {
        score: entry_sim,
        id: entry_point,
    });

    // Maintained sorted descending by score, length capped at `beam`.
    let mut results: Vec<(u32, f32)> = Vec::with_capacity(beam + 1);
    results.push((entry_point, entry_sim));

    while let Some(curr) = frontier.pop() {
        if results.len() >= beam && curr.score < results[beam - 1].1 {
            break;
        }
        let row_start = curr.id as usize * degree;
        let neighbors = &graph[row_start..row_start + degree];
        for &nbr in neighbors {
            if nbr == EMPTY_NEIGHBOR {
                break;
            }
            if !mark_visited(&mut visited, nbr) {
                continue;
            }
            let sim = dot_f32(
                query,
                &centroids[nbr as usize * dim..(nbr as usize + 1) * dim],
            );
            let worst_beam = if results.len() < beam {
                f32::NEG_INFINITY
            } else {
                results[beam - 1].1
            };
            if sim > worst_beam {
                let pos = results
                    .binary_search_by(|item| sim.total_cmp(&item.1).then_with(|| item.0.cmp(&nbr)))
                    .unwrap_or_else(|e| e);
                results.insert(pos, (nbr, sim));
                if results.len() > beam {
                    results.pop();
                }
                frontier.push(ScoredId {
                    score: sim,
                    id: nbr,
                });
            }
        }
    }

    results.truncate(want);
    results
}

/// Fast quantized centroid table for Pass 2 Vamana assignment of 1M+ vectors.
struct CentroidsI8 {
    dim: usize,
    k: usize,
    codes: Vec<i8>,
    inv_norms: Vec<f32>,
}

impl CentroidsI8 {
    fn from_f32(centroids: &[f32], k: usize, dim: usize) -> Self {
        let mut codes = vec![0i8; k * dim];
        let mut inv_norms = vec![0.0_f32; k];
        for c in 0..k {
            let src = &centroids[c * dim..(c + 1) * dim];
            let (q, _) = quantize_int8(src);
            let mut sq = 0i64;
            for &v in &q {
                sq += i64::from(v) * i64::from(v);
            }
            codes[c * dim..(c + 1) * dim].copy_from_slice(&q);
            inv_norms[c] = if sq > 0 {
                1.0 / (sq as f64).sqrt() as f32
            } else {
                0.0
            };
        }
        Self {
            dim,
            k,
            codes,
            inv_norms,
        }
    }

    #[inline]
    fn score(&self, q_i8: &[i8], c: usize) -> f32 {
        let dot = dot_i8_i32(q_i8, &self.codes[c * self.dim..(c + 1) * self.dim]);
        (dot as f32) * self.inv_norms[c]
    }

    /// Assign a vector to its nearest centroid using Vamana routing over `i8` centroids
    /// with exact `f32` tiebreak over the top 4 candidates.
    fn assign_nearest(
        &self,
        centroids_f32: &[f32],
        graph: &[u32],
        degree: usize,
        entry_point: u32,
        vec_f32: &[f32],
        visited_scratch: &mut [u64],
    ) -> u32 {
        if self.k <= 1 {
            return 0;
        }
        let (q_i8, _) = quantize_int8(vec_f32);
        let beam = 12usize.min(self.k);

        if self.k <= 64 {
            let mut best_c = 0u32;
            let mut best_sim = f32::NEG_INFINITY;
            for c in 0..self.k {
                let sim = dot_f32(vec_f32, &centroids_f32[c * self.dim..(c + 1) * self.dim]);
                if sim > best_sim {
                    best_sim = sim;
                    best_c = c as u32;
                }
            }
            return best_c;
        }

        visited_scratch.fill(0);
        let mark_visited = |bits: &mut [u64], id: u32| -> bool {
            let idx = (id as usize) >> 6;
            let mask = 1u64 << (id & 63);
            let already = (bits[idx] & mask) != 0;
            bits[idx] |= mask;
            !already
        };

        let entry_sim = self.score(&q_i8, entry_point as usize);
        mark_visited(visited_scratch, entry_point);

        let mut frontier = BinaryHeap::with_capacity(beam * 2);
        frontier.push(ScoredId {
            score: entry_sim,
            id: entry_point,
        });
        let mut results: Vec<(u32, f32)> = Vec::with_capacity(beam + 1);
        results.push((entry_point, entry_sim));

        while let Some(curr) = frontier.pop() {
            if results.len() >= beam && curr.score < results[beam - 1].1 {
                break;
            }
            let row_start = curr.id as usize * degree;
            let neighbors = &graph[row_start..row_start + degree];
            for &nbr in neighbors {
                if nbr == EMPTY_NEIGHBOR {
                    break;
                }
                if !mark_visited(visited_scratch, nbr) {
                    continue;
                }
                let sim = self.score(&q_i8, nbr as usize);
                let worst = if results.len() < beam {
                    f32::NEG_INFINITY
                } else {
                    results[beam - 1].1
                };
                if sim > worst {
                    let pos = results
                        .binary_search_by(|item| {
                            sim.total_cmp(&item.1).then_with(|| item.0.cmp(&nbr))
                        })
                        .unwrap_or_else(|e| e);
                    results.insert(pos, (nbr, sim));
                    if results.len() > beam {
                        results.pop();
                    }
                    frontier.push(ScoredId {
                        score: sim,
                        id: nbr,
                    });
                }
            }
        }

        // Exact f32 tiebreak over top 4 routed centroids.
        let mut best_c = results[0].0;
        let mut best_f32 = f32::NEG_INFINITY;
        for &(cid, _) in results.iter().take(4) {
            let sim = dot_f32(
                vec_f32,
                &centroids_f32[cid as usize * self.dim..(cid as usize + 1) * self.dim],
            );
            if sim > best_f32 {
                best_f32 = sim;
                best_c = cid;
            }
        }
        best_c
    }
}

// ---------------------------------------------------------------------------
// Streaming / Bounded-RAM DiskSegmentBuilder
// ---------------------------------------------------------------------------

/// Streaming, bounded-RAM builder for immutable `.tseg` disk segments.
///
/// Exact `f32` vectors are streamed directly to a temporary staging file during
/// [`push`](Self::push) so RAM stays bounded even when building million-vector
/// segments.
pub struct DiskSegmentBuilder {
    config: DiskSegmentBuildConfig,
    temp_dir: PathBuf,
    staging: BufWriter<File>,
    count: u64,
    reservoir: Vec<f32>,
    reservoir_count: usize,
    rng: SplitMix64,
    norm_scratch: Vec<f32>,
    record_bytes_scratch: Vec<u8>,
}

impl DiskSegmentBuilder {
    /// Create a new streaming `.tseg` builder.
    pub fn new(config: DiskSegmentBuildConfig) -> Result<Self> {
        if config.dim == 0 || config.dim > MAX_SEGMENT_DIM as usize {
            return Err(anyhow!(
                "invalid builder dim {} (expected 1..={MAX_SEGMENT_DIM})",
                config.dim
            ));
        }
        if config.graph_degree == 0 || config.graph_degree > MAX_GRAPH_DEGREE {
            return Err(anyhow!(
                "invalid graph_degree {} (expected 1..={MAX_GRAPH_DEGREE})",
                config.graph_degree
            ));
        }
        if !config.vamana_alpha.is_finite() || config.vamana_alpha < 1.0 {
            return Err(anyhow!(
                "invalid vamana_alpha {} (expected finite >= 1.0)",
                config.vamana_alpha
            ));
        }
        let temp_dir = config.temp_dir.clone().unwrap_or_else(std::env::temp_dir);
        fs::create_dir_all(&temp_dir).with_context(|| {
            format!(
                "failed to create builder temp directory {}",
                temp_dir.display()
            )
        })?;
        let staging_file = tempfile::tempfile_in(&temp_dir)
            .with_context(|| format!("failed to create staging file in {}", temp_dir.display()))?;
        let staging = BufWriter::with_capacity(4 * 1024 * 1024, staging_file);
        let record_len = 8 + config.dim * 4;
        Ok(Self {
            norm_scratch: vec![0.0_f32; config.dim],
            record_bytes_scratch: vec![0u8; record_len],
            rng: SplitMix64::new(config.seed),
            config,
            temp_dir,
            staging,
            count: 0,
            reservoir: Vec::new(),
            reservoir_count: 0,
        })
    }

    /// Number of vectors pushed so far.
    pub fn len(&self) -> u64 {
        self.count
    }

    /// Returns `true` if no vectors have been pushed.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Stream one vector `(record_id, vec)` into the staging file.
    ///
    /// Vectors are L2-normalized before writing. Rejects mismatched dimensions,
    /// non-finite values, and zero-norm vectors.
    pub fn push(&mut self, record_id: i64, vec: &[f32]) -> Result<()> {
        normalize_l2_into(vec, &mut self.norm_scratch)?;
        self.record_bytes_scratch[0..8].copy_from_slice(&record_id.to_le_bytes());
        for (i, &x) in self.norm_scratch.iter().enumerate() {
            let off = 8 + i * 4;
            self.record_bytes_scratch[off..off + 4].copy_from_slice(&x.to_le_bytes());
        }
        self.staging.write_all(&self.record_bytes_scratch)?;

        // Bounded reservoir sampling (Algorithm R).
        let cap = self.config.reservoir_size.max(1);
        if self.reservoir_count < cap {
            self.reservoir.extend_from_slice(&self.norm_scratch);
            self.reservoir_count += 1;
        } else {
            let slot = self.rng.gen_range_u64(self.count + 1);
            if (slot as usize) < cap {
                let off = slot as usize * self.config.dim;
                self.reservoir[off..off + self.config.dim].copy_from_slice(&self.norm_scratch);
            }
        }
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| anyhow!("segment vector count overflow"))?;
        Ok(())
    }

    /// Finalize, checksum, fsync, and atomically publish the `.tseg` segment at `output_path`.
    pub fn finish(mut self, output_path: impl AsRef<Path>) -> Result<DiskSegmentBuildReport> {
        let output_path = output_path.as_ref().to_path_buf();
        let parent_dir = output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent_dir).with_context(|| {
            format!("failed to create parent directory {}", parent_dir.display())
        })?;

        self.staging.flush()?;
        let mut staging_file = self
            .staging
            .into_inner()
            .map_err(|err| anyhow!("failed to flush staging buffer: {err}"))?;

        let dim = self.config.dim;
        let dim_u32 = dim as u32;
        let count = self.count;
        let threads = resolve_threads(self.config.build_threads);

        // Handle empty segment cleanly.
        if count == 0 {
            let header = DiskSegmentHeader::canonical(
                dim_u32,
                0,
                self.config.graph_degree,
                self.config.quant_mode,
                0,
                0,
            )?;
            let mut temp_out = NamedTempFile::new_in(parent_dir)?;
            let header_bytes = header.to_bytes();
            temp_out.as_file_mut().write_all(&header_bytes)?;
            let digest = Sha256::digest(header_bytes);
            temp_out.as_file_mut().write_all(&digest)?;
            temp_out.as_file_mut().sync_all()?;
            temp_out.persist(&output_path).map_err(|err| {
                anyhow!(
                    "failed to atomically persist empty segment {}: {}",
                    output_path.display(),
                    err.error
                )
            })?;
            sync_parent_dir(&output_path);
            return Ok(DiskSegmentBuildReport {
                path: output_path,
                count: 0,
                dim: dim_u32,
                num_partitions: 0,
                graph_degree: self.config.graph_degree,
                quant_mode: self.config.quant_mode,
                disk_bytes: (TSEG_HEADER_SIZE + TSEG_FOOTER_SIZE) as u64,
                sha256_hex: hex_encode(&digest),
            });
        }

        // Step 1: Train spherical k-means++ coarse centroids on the bounded reservoir.
        let k = choose_num_partitions(count, self.config.num_partitions)
            .min(self.reservoir_count)
            .max(1);
        let centroids = train_spherical_kmeans(
            &self.reservoir,
            self.reservoir_count,
            dim,
            k,
            self.config.kmeans_iters,
            self.config.seed ^ 0xA5A5_5A5A_1234_5678,
            threads,
        );
        // Free reservoir immediately to keep peak RSS low during Pass 2 & Pass 3.
        drop(self.reservoir);
        self.reservoir_count = 0;

        // Step 2: Build Vamana alpha-pruned navigable routing graph over coarse centroids.
        let degree = usize::from(self.config.graph_degree);
        let (entry_point, graph) = build_vamana_graph(
            &centroids,
            k,
            dim,
            degree,
            self.config.vamana_alpha,
            threads,
        );
        let centroids_i8 = CentroidsI8::from_f32(&centroids, k, dim);

        // Step 3 (Pass 2): Stream staging file, assign nearest centroid in parallel,
        // and scatter into `num_buckets` contiguous partition-range temp buckets.
        let exact_total_bytes = count.saturating_mul(dim as u64).saturating_mul(4);
        let target_bucket_bytes = 24u64 * 1024 * 1024;
        let num_buckets = ((exact_total_bytes.div_ceil(target_bucket_bytes)) as usize)
            .clamp(1, 64)
            .min(k);
        let parts_per_bucket = k.div_ceil(num_buckets);

        let mut bucket_writers: Vec<BufWriter<File>> = Vec::with_capacity(num_buckets);
        let mut bucket_counts: Vec<u64> = vec![0; num_buckets];
        let mut partition_counts: Vec<u64> = vec![0; k];
        for _ in 0..num_buckets {
            let f = tempfile::tempfile_in(&self.temp_dir)?;
            bucket_writers.push(BufWriter::with_capacity(128 * 1024, f));
        }

        staging_file.seek(SeekFrom::Start(0))?;
        let mut staging_reader = BufReader::with_capacity(4 * 1024 * 1024, staging_file);
        let staging_rec_len = 8 + dim * 4;
        let chunk_vecs = 8_192usize.min(count as usize).max(1);
        let mut raw_chunk = vec![0u8; chunk_vecs * staging_rec_len];
        let mut vecs_f32 = vec![0.0_f32; chunk_vecs * dim];
        let mut ids_chunk = vec![0i64; chunk_vecs];
        let mut assigned_chunk = vec![0u32; chunk_vecs];

        let mut remaining = count;
        while remaining > 0 {
            let take = (remaining as usize).min(chunk_vecs);
            let byte_len = take * staging_rec_len;
            staging_reader.read_exact(&mut raw_chunk[..byte_len])?;

            for i in 0..take {
                let rec = &raw_chunk[i * staging_rec_len..(i + 1) * staging_rec_len];
                ids_chunk[i] = i64::from_le_bytes(rec[0..8].try_into().expect("8-byte id"));
                let dst = &mut vecs_f32[i * dim..(i + 1) * dim];
                let (f_chunks, _) = rec[8..].as_chunks::<4>();
                for (out, bytes) in dst.iter_mut().zip(f_chunks.iter()) {
                    *out = f32::from_le_bytes(*bytes);
                }
            }

            // Parallel Vamana routing over coarse centroids.
            let assigned_slice = &mut assigned_chunk[..take];
            let vecs_slice = &vecs_f32[..take * dim];
            if threads > 1 && take >= 128 && k > 1 {
                let per_thread = take.div_ceil(threads);
                std::thread::scope(|s| {
                    for (t_idx, a_part) in assigned_slice.chunks_mut(per_thread).enumerate() {
                        let start = t_idx * per_thread;
                        let centroids_ref = &centroids;
                        let centroids_i8_ref = &centroids_i8;
                        let graph_ref = &graph;
                        s.spawn(move || {
                            let mut visited = vec![0u64; k.div_ceil(64)];
                            for (local_i, a_out) in a_part.iter_mut().enumerate() {
                                let v_idx = start + local_i;
                                let v = &vecs_slice[v_idx * dim..(v_idx + 1) * dim];
                                *a_out = centroids_i8_ref.assign_nearest(
                                    centroids_ref,
                                    graph_ref,
                                    degree,
                                    entry_point,
                                    v,
                                    &mut visited,
                                );
                            }
                        });
                    }
                });
            } else {
                let mut visited = vec![0u64; k.div_ceil(64)];
                for i in 0..take {
                    let v = &vecs_slice[i * dim..(i + 1) * dim];
                    assigned_slice[i] = centroids_i8.assign_nearest(
                        &centroids,
                        &graph,
                        degree,
                        entry_point,
                        v,
                        &mut visited,
                    );
                }
            }

            // Scatter records into super-buckets in deterministic order.
            for i in 0..take {
                let p = assigned_slice[i] as usize;
                partition_counts[p] += 1;
                let b = (p / parts_per_bucket).min(num_buckets - 1);
                bucket_counts[b] += 1;
                let w = &mut bucket_writers[b];
                w.write_all(&assigned_slice[i].to_le_bytes())?;
                let rec = &raw_chunk[i * staging_rec_len..(i + 1) * staging_rec_len];
                w.write_all(rec)?;
            }
            remaining -= take as u64;
        }

        // Drop staging file right now to reclaim temporary disk space before building `.tseg`.
        drop(staging_reader);
        drop(raw_chunk);
        drop(vecs_f32);
        drop(ids_chunk);
        drop(assigned_chunk);
        drop(centroids_i8);

        let mut bucket_files: Vec<File> = Vec::with_capacity(num_buckets);
        for mut w in bucket_writers {
            w.flush()?;
            let f = w
                .into_inner()
                .map_err(|err| anyhow!("failed to flush bucket writer: {err}"))?;
            bucket_files.push(f);
        }

        // Compute exact partition prefix offsets.
        let mut partition_offsets = vec![0u64; k + 1];
        for p in 0..k {
            partition_offsets[p + 1] = partition_offsets[p] + partition_counts[p];
        }
        debug_assert_eq!(partition_offsets[k], count);

        let header = DiskSegmentHeader::canonical(
            dim_u32,
            count,
            self.config.graph_degree,
            self.config.quant_mode,
            entry_point,
            k as u32,
        )?;
        let words_per_vec = header.words_per_vec();
        let binary_stride = words_per_vec * 8;
        let quant_stride = header.quant_stride();
        let exact_stride = dim * 4;
        let total_file_len = header.footer_offset + TSEG_FOOTER_SIZE as u64;

        // Step 4 (Pass 3): Write final `.tseg` via NamedTempFile in output directory.
        let mut temp_out = NamedTempFile::new_in(parent_dir).with_context(|| {
            format!(
                "failed to create temporary segment in {}",
                parent_dir.display()
            )
        })?;
        temp_out.as_file_mut().set_len(total_file_len)?;

        // Write header, centroids, Vamana graph, and partition directory.
        let mut meta_buf = Vec::with_capacity(header.ids_offset as usize);
        meta_buf.extend_from_slice(&header.to_bytes());
        for &c in &centroids {
            meta_buf.extend_from_slice(&c.to_le_bytes());
        }
        for &nbr in &graph {
            meta_buf.extend_from_slice(&nbr.to_le_bytes());
        }
        for &off in &partition_offsets {
            meta_buf.extend_from_slice(&off.to_le_bytes());
        }
        debug_assert_eq!(meta_buf.len() as u64, header.ids_offset);
        write_all_at(temp_out.as_file_mut(), &meta_buf, 0)?;
        drop(meta_buf);

        // Consume one bucket at a time (keeping RAM bounded to ~1 bucket ~24-36 MiB).
        let bucket_rec_len = 4 + staging_rec_len;
        let quant_mode = self.config.quant_mode;
        let mut global_slot_cursor = 0u64;

        for (b_idx, mut b_file) in bucket_files.into_iter().enumerate() {
            let b_count = bucket_counts[b_idx] as usize;
            if b_count == 0 {
                drop(b_file);
                continue;
            }
            let p_start = b_idx * parts_per_bucket;
            let p_end = ((b_idx + 1) * parts_per_bucket).min(k);
            let local_parts = p_end - p_start;

            b_file.seek(SeekFrom::Start(0))?;
            let mut b_raw = vec![0u8; b_count * bucket_rec_len];
            b_file.read_exact(&mut b_raw)?;
            // Reclaim bucket temp disk immediately.
            drop(b_file);

            // Counting sort bucket records by `partition_id` (stable, deterministic).
            let mut local_offsets = vec![0usize; local_parts + 1];
            for p in p_start..p_end {
                local_offsets[p - p_start + 1] =
                    local_offsets[p - p_start] + partition_counts[p] as usize;
            }
            debug_assert_eq!(local_offsets[local_parts], b_count);

            let mut local_cursors = local_offsets[..local_parts].to_vec();
            let mut sorted_ids = vec![0i64; b_count];
            let mut sorted_exact = vec![0u8; b_count * exact_stride];
            for i in 0..b_count {
                let rec = &b_raw[i * bucket_rec_len..(i + 1) * bucket_rec_len];
                let p = read_u32_le(rec, 0) as usize;
                let dst_idx = local_cursors[p - p_start];
                local_cursors[p - p_start] += 1;
                sorted_ids[dst_idx] = i64::from_le_bytes(rec[4..12].try_into().expect("8-byte id"));
                sorted_exact[dst_idx * exact_stride..(dst_idx + 1) * exact_stride]
                    .copy_from_slice(&rec[12..]);
            }
            drop(b_raw);

            // Build `ids`, `binary`, and `quant` buffers in parallel across the sorted bucket.
            let mut ids_buf = vec![0u8; b_count * 8];
            for (i, &id) in sorted_ids.iter().enumerate() {
                ids_buf[i * 8..(i + 1) * 8].copy_from_slice(&id.to_le_bytes());
            }
            drop(sorted_ids);

            let mut binary_buf = vec![0u8; b_count * binary_stride];
            let mut quant_buf = vec![0u8; b_count * quant_stride];

            let quantize_range = |exact_slice: &[u8], bin_slice: &mut [u8], q_slice: &mut [u8]| {
                let n_local = exact_slice.len() / exact_stride;
                let mut vec_tmp = vec![0.0_f32; dim];
                let mut words_tmp = vec![0u64; words_per_vec];
                for i in 0..n_local {
                    let e_bytes = &exact_slice[i * exact_stride..(i + 1) * exact_stride];
                    let (f_chunks, _) = e_bytes.as_chunks::<4>();
                    for (out, b) in vec_tmp.iter_mut().zip(f_chunks.iter()) {
                        *out = f32::from_le_bytes(*b);
                    }
                    quantize_binary_into(&vec_tmp, &mut words_tmp);
                    let b_dst = &mut bin_slice[i * binary_stride..(i + 1) * binary_stride];
                    for (w_idx, &w) in words_tmp.iter().enumerate() {
                        b_dst[w_idx * 8..(w_idx + 1) * 8].copy_from_slice(&w.to_le_bytes());
                    }
                    let q_dst = &mut q_slice[i * quant_stride..(i + 1) * quant_stride];
                    match quant_mode {
                        QuantMode::BinaryAsym4 => quantize_asym4_into(&vec_tmp, q_dst),
                        QuantMode::BinarySymI8 => quantize_sym_i8_packed_into(&vec_tmp, q_dst),
                    }
                }
            };

            if threads > 1 && b_count >= 256 {
                let per_thread = b_count.div_ceil(threads);
                std::thread::scope(|s| {
                    for ((e_part, b_part), q_part) in sorted_exact
                        .chunks(per_thread * exact_stride)
                        .zip(binary_buf.chunks_mut(per_thread * binary_stride))
                        .zip(quant_buf.chunks_mut(per_thread * quant_stride))
                    {
                        s.spawn(move || quantize_range(e_part, b_part, q_part));
                    }
                });
            } else {
                quantize_range(&sorted_exact, &mut binary_buf, &mut quant_buf);
            }

            // Write all 4 contiguous section slices for this bucket into `.tseg`.
            let ids_off = header.ids_offset + global_slot_cursor * 8;
            let bin_off = header.binary_offset + global_slot_cursor * binary_stride as u64;
            let q_off = header.quant_offset + global_slot_cursor * quant_stride as u64;
            let exact_off = header.exact_offset + global_slot_cursor * exact_stride as u64;

            let out_f = temp_out.as_file_mut();
            write_all_at(out_f, &ids_buf, ids_off)?;
            write_all_at(out_f, &binary_buf, bin_off)?;
            write_all_at(out_f, &quant_buf, q_off)?;
            write_all_at(out_f, &sorted_exact, exact_off)?;

            global_slot_cursor += b_count as u64;
        }
        debug_assert_eq!(global_slot_cursor, count);

        // Step 5 (Pass 4): Stream-hash bytes `0..footer_offset` with SHA-256 and write footer.
        let out_f = temp_out.as_file_mut();
        out_f.seek(SeekFrom::Start(0))?;
        let digest = sha256_prefix(out_f, header.footer_offset)?;
        write_all_at(out_f, &digest, header.footer_offset)?;
        out_f.sync_all()?;

        temp_out.persist(&output_path).map_err(|err| {
            anyhow!(
                "failed to atomically persist segment {}: {}",
                output_path.display(),
                err.error
            )
        })?;
        sync_parent_dir(&output_path);

        Ok(DiskSegmentBuildReport {
            path: output_path,
            count,
            dim: dim_u32,
            num_partitions: k as u32,
            graph_degree: self.config.graph_degree,
            quant_mode: self.config.quant_mode,
            disk_bytes: total_file_len,
            sha256_hex: hex_encode(&digest),
        })
    }
}

fn sha256_prefix(file: &mut File, byte_len: u64) -> Result<[u8; 32]> {
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut remaining = byte_len;
    while remaining > 0 {
        let to_read = remaining.min(buf.len() as u64) as usize;
        file.read_exact(&mut buf[..to_read])?;
        hasher.update(&buf[..to_read]);
        remaining -= to_read as u64;
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(out)
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

// ---------------------------------------------------------------------------
// Bounded-RAM LRU Partition Block Cache
// ---------------------------------------------------------------------------

struct PartitionBlock {
    record_ids: Vec<i64>,
    quant_bytes: Vec<u8>,
    approx_bytes: usize,
}

impl PartitionBlock {
    fn new(record_ids: Vec<i64>, quant_bytes: Vec<u8>) -> Self {
        let approx_bytes = record_ids
            .capacity()
            .saturating_mul(8)
            .saturating_add(quant_bytes.capacity())
            .saturating_add(96);
        Self {
            record_ids,
            quant_bytes,
            approx_bytes,
        }
    }
}

struct PartitionLruCache {
    budget_bytes: usize,
    used_bytes: usize,
    tick: u64,
    entries: HashMap<u32, (u64, Arc<PartitionBlock>)>,
    queue: VecDeque<(u32, u64)>,
}

impl PartitionLruCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
            queue: VecDeque::new(),
        }
    }

    fn get(&mut self, partition_id: u32) -> Option<Arc<PartitionBlock>> {
        let result = {
            let block = self.entries.get_mut(&partition_id)?;
            self.tick = self.tick.wrapping_add(1);
            block.0 = self.tick;
            Arc::clone(&block.1)
        };
        self.queue.push_back((partition_id, self.tick));
        if self.queue.len() > self.entries.len().saturating_mul(4).max(64) {
            self.compact_queue();
        }
        Some(result)
    }

    fn insert(&mut self, partition_id: u32, block: Arc<PartitionBlock>) {
        if block.approx_bytes > self.budget_bytes {
            return;
        }
        if let Some((_, old)) = self.entries.remove(&partition_id) {
            self.used_bytes = self.used_bytes.saturating_sub(old.approx_bytes);
        }
        while self.used_bytes.saturating_add(block.approx_bytes) > self.budget_bytes {
            if !self.evict_one() {
                break;
            }
        }
        if self.used_bytes.saturating_add(block.approx_bytes) <= self.budget_bytes {
            self.tick = self.tick.wrapping_add(1);
            self.used_bytes += block.approx_bytes;
            self.entries
                .insert(partition_id, (self.tick, Arc::clone(&block)));
            self.queue.push_back((partition_id, self.tick));
        }
    }

    fn set_budget(&mut self, new_budget: usize) {
        self.budget_bytes = new_budget;
        while self.used_bytes > self.budget_bytes {
            if !self.evict_one() {
                break;
            }
        }
    }

    fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    fn evict_one(&mut self) -> bool {
        while let Some((pid, stamped)) = self.queue.pop_front() {
            let is_live = self
                .entries
                .get(&pid)
                .map(|(cur, _)| *cur == stamped)
                .unwrap_or(false);
            if is_live && let Some((_, removed)) = self.entries.remove(&pid) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.approx_bytes);
                return true;
            }
        }
        // Fallback if queue was empty while entries existed.
        if let Some(&pid) = self.entries.keys().next()
            && let Some((_, removed)) = self.entries.remove(&pid)
        {
            self.used_bytes = self.used_bytes.saturating_sub(removed.approx_bytes);
            return true;
        }
        false
    }

    fn compact_queue(&mut self) {
        let mut live: Vec<(u64, u32)> = self
            .entries
            .iter()
            .map(|(&pid, &(t, _))| (t, pid))
            .collect();
        live.sort_unstable_by_key(|&(t, _)| t);
        self.queue.clear();
        for (t, pid) in live {
            self.queue.push_back((pid, t));
        }
    }
}

// ---------------------------------------------------------------------------
// Immutable DiskSegment Reader
// ---------------------------------------------------------------------------

/// Immutable, disk-backed quantized Vamana `.tseg` segment reader.
pub struct DiskSegment {
    path: PathBuf,
    header: DiskSegmentHeader,
    disk_bytes: u64,
    file: PositionalFile,
    centroids: Vec<f32>,
    graph: Vec<u32>,
    partition_offsets: Vec<u64>,
    resident_ram_bytes: usize,
    cache: Mutex<PartitionLruCache>,
    total_exact_reads: AtomicU64,
}

impl DiskSegment {
    /// Open and validate a `.tseg` segment with default settings (128 MiB RAM budget, SHA-256 verified).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_config(path, DiskSegmentOpenConfig::default())
    }

    /// Open and validate a `.tseg` segment with explicit RAM budget and checksum settings.
    pub fn open_with_config(path: impl AsRef<Path>, config: DiskSegmentOpenConfig) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = open_readonly_nofollow(&path)?;
        let disk_bytes = file.metadata()?.len();

        let min_len = (TSEG_HEADER_SIZE + TSEG_FOOTER_SIZE) as u64;
        if disk_bytes < min_len {
            return Err(anyhow!(
                "segment {} truncated: {} bytes < minimum {}",
                path.display(),
                disk_bytes,
                min_len
            ));
        }

        let mut header_buf = [0u8; TSEG_HEADER_SIZE];
        file.read_exact(&mut header_buf)?;
        let header = DiskSegmentHeader::from_bytes(&header_buf, disk_bytes)?;

        if config.verify_checksum {
            let actual = sha256_prefix(&mut file, header.footer_offset)?;
            file.seek(SeekFrom::Start(header.footer_offset))?;
            let mut expected = [0u8; TSEG_FOOTER_SIZE];
            file.read_exact(&mut expected)?;
            if !ct_eq_32(&actual, &expected) {
                return Err(anyhow!(
                    "SHA-256 footer checksum mismatch in segment {}",
                    path.display()
                ));
            }
        }

        let k = header.num_partitions as usize;
        let dim = header.dim as usize;
        let degree = usize::from(header.graph_degree);

        let centroids_len = k
            .checked_mul(dim)
            .ok_or_else(|| anyhow!("centroids length overflow"))?;
        let graph_len = k
            .checked_mul(degree)
            .ok_or_else(|| anyhow!("graph length overflow"))?;
        let part_dir_len = if k == 0 { 0 } else { k + 1 };

        let resident_ram_bytes = centroids_len
            .saturating_mul(4)
            .saturating_add(graph_len.saturating_mul(4))
            .saturating_add(part_dir_len.saturating_mul(8))
            .saturating_add(std::mem::size_of::<Self>());
        if resident_ram_bytes > config.max_ram_bytes {
            return Err(anyhow!(
                "segment {} resident routing metadata ({} bytes) exceeds max_ram_bytes ({} bytes)",
                path.display(),
                resident_ram_bytes,
                config.max_ram_bytes
            ));
        }

        let mut centroids = vec![0.0_f32; centroids_len];
        if centroids_len > 0 {
            let mut raw = vec![0u8; centroids_len * 4];
            file.seek(SeekFrom::Start(header.centroids_offset))?;
            file.read_exact(&mut raw)?;
            let (chunks, _) = raw.as_chunks::<4>();
            for (dst, b) in centroids.iter_mut().zip(chunks.iter()) {
                let x = f32::from_le_bytes(*b);
                if !x.is_finite() {
                    return Err(anyhow!("non-finite centroid value in {}", path.display()));
                }
                *dst = x;
            }
        }

        let mut graph = vec![EMPTY_NEIGHBOR; graph_len];
        if graph_len > 0 {
            let mut raw = vec![0u8; graph_len * 4];
            file.seek(SeekFrom::Start(header.graph_offset))?;
            file.read_exact(&mut raw)?;
            let (chunks, _) = raw.as_chunks::<4>();
            for (dst, b) in graph.iter_mut().zip(chunks.iter()) {
                let nbr = u32::from_le_bytes(*b);
                if nbr != EMPTY_NEIGHBOR && nbr >= header.num_partitions {
                    return Err(anyhow!(
                        "graph neighbor {nbr} out of bounds for {} partitions",
                        header.num_partitions
                    ));
                }
                *dst = nbr;
            }
        }

        let mut partition_offsets = vec![0u64; part_dir_len];
        if part_dir_len > 0 {
            let mut raw = vec![0u8; part_dir_len * 8];
            file.seek(SeekFrom::Start(header.partitions_offset))?;
            file.read_exact(&mut raw)?;
            let (chunks, _) = raw.as_chunks::<8>();
            for (dst, b) in partition_offsets.iter_mut().zip(chunks.iter()) {
                *dst = u64::from_le_bytes(*b);
            }
            if partition_offsets[0] != 0 || partition_offsets[k] != header.count {
                return Err(anyhow!(
                    "corrupt partition directory endpoints in {}",
                    path.display()
                ));
            }
            for w in partition_offsets.windows(2) {
                if w[0] > w[1] {
                    return Err(anyhow!(
                        "non-monotonic partition directory in {}",
                        path.display()
                    ));
                }
            }
        }

        let cache_budget = config.max_ram_bytes.saturating_sub(resident_ram_bytes);
        Ok(Self {
            path,
            header,
            disk_bytes,
            file: PositionalFile::new(file),
            centroids,
            graph,
            partition_offsets,
            resident_ram_bytes,
            cache: Mutex::new(PartitionLruCache::new(cache_budget)),
            total_exact_reads: AtomicU64::new(0),
        })
    }

    /// Segment header metadata.
    pub fn header(&self) -> &DiskSegmentHeader {
        &self.header
    }

    /// On-disk path of this `.tseg` segment.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total on-disk file size in bytes.
    pub fn disk_bytes(&self) -> u64 {
        self.disk_bytes
    }

    /// Fixed resident metadata bytes (excluding the dynamic LRU partition cache).
    pub fn resident_ram_bytes(&self) -> usize {
        self.resident_ram_bytes
    }

    /// Current estimated RAM footprint (resident routing metadata + cached partition blocks).
    pub fn estimated_ram_bytes(&self) -> usize {
        let cache_used = self.cache.lock().map(|c| c.used_bytes()).unwrap_or(0);
        self.resident_ram_bytes.saturating_add(cache_used)
    }

    /// Cumulative number of on-disk exact `f32` vector reads executed by this segment.
    pub fn total_exact_reads(&self) -> u64 {
        self.total_exact_reads.load(Ordering::Relaxed)
    }

    /// Dynamically adjust the LRU partition block cache budget in bytes.
    pub fn set_cache_budget(&self, cache_bytes: usize) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.set_budget(cache_bytes);
        }
    }

    /// Search for the top `top_k` nearest vectors using adaptive default parameters.
    pub fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<DiskSearchHit>> {
        let (hits, _) = self.search_with_params(query, top_k, DiskSearchParams::default())?;
        Ok(hits)
    }

    /// Search with explicit parameters, returning both top-K hits and detailed stage statistics.
    pub fn search_with_params(
        &self,
        query: &[f32],
        top_k: usize,
        params: DiskSearchParams,
    ) -> Result<(Vec<DiskSearchHit>, DiskSearchStats)> {
        let started = Instant::now();
        let dim = self.header.dim as usize;
        if query.len() != dim {
            return Err(anyhow!(
                "query dimension mismatch: got {}, expected {dim}",
                query.len()
            ));
        }
        if top_k == 0 || self.header.count == 0 {
            return Ok((Vec::new(), DiskSearchStats::default()));
        }
        let top_k = top_k.min(MAX_SEARCH_TOP_K);

        let mut query_norm = vec![0.0_f32; dim];
        normalize_l2_into(query, &mut query_norm)?;

        let k = self.header.num_partitions as usize;
        let degree = usize::from(self.header.graph_degree);
        let default_nprobe = (((k as f64).sqrt() * 1.4) as usize).max(32).min(k);
        let nprobe = if params.nprobe > 0 {
            params.nprobe.min(k)
        } else {
            default_nprobe
        };
        let beam_width = if params.beam_width > 0 {
            params.beam_width.max(nprobe).min(k)
        } else {
            (nprobe.saturating_mul(3)).max(96).min(k)
        };
        let max_count = usize::try_from(self.header.count).unwrap_or(usize::MAX);
        let rescore_k = if params.rescore_k > 0 {
            params.rescore_k.clamp(top_k, MAX_SEARCH_RESCORE_K)
        } else {
            top_k.saturating_mul(16).clamp(160, MAX_SEARCH_RESCORE_K)
        }
        .min(max_count);

        // Stage 0: Vamana routing over coarse centroids.
        let routing = RoutingGraph {
            centroids: &self.centroids,
            graph: &self.graph,
            k,
            dim,
            degree,
            entry_point: self.header.entry_point,
        };
        let probed = vamana_beam_search_f32(&routing, &query_norm, nprobe, beam_width);

        // Prepare query scorer for Stage 1.
        let asym4_q = match self.header.quant_mode {
            QuantMode::BinaryAsym4 => Some(Asym4Query::new(&query_norm)),
            QuantMode::BinarySymI8 => None,
        };
        let sym_i8_q = match self.header.quant_mode {
            QuantMode::BinarySymI8 => Some(SymI8Query::new(&query_norm)),
            QuantMode::BinaryAsym4 => None,
        };

        let quant_stride = self.header.quant_stride();
        let mut top_candidates: BinaryHeap<MinScoredSlot> =
            BinaryHeap::with_capacity(rescore_k + 1);
        let mut stats = DiskSearchStats {
            partitions_probed: probed.len(),
            ..DiskSearchStats::default()
        };

        // Stage 1: Score quantized codes in probed partitions (with bounded LRU block cache).
        for &(pid, _centroid_sim) in &probed {
            let p_idx = pid as usize;
            let start_slot = self.partition_offsets[p_idx];
            let end_slot = self.partition_offsets[p_idx + 1];
            let p_len = (end_slot - start_slot) as usize;
            if p_len == 0 {
                continue;
            }

            let (block, hit) = self.load_partition_block(pid, start_slot, p_len, quant_stride)?;
            if hit {
                stats.cache_hits += 1;
            } else {
                stats.cache_misses += 1;
            }

            // For very large skewed partitions (> 4096 vecs), prefilter via binary POPCNT
            // before quantized scoring to keep tail latency bounded.
            if p_len > 4_096 {
                let shortlist = self.binary_prefilter_partition(
                    &query_norm,
                    start_slot,
                    p_len,
                    rescore_k.saturating_mul(4).max(1_024).min(p_len),
                )?;
                stats.candidates_quant_scored += shortlist.len();
                for local_idx in shortlist {
                    let rec = &block.quant_bytes
                        [local_idx * quant_stride..(local_idx + 1) * quant_stride];
                    let score = match self.header.quant_mode {
                        QuantMode::BinaryAsym4 => asym4_q.as_ref().expect("asym4").score(rec),
                        QuantMode::BinarySymI8 => sym_i8_q.as_ref().expect("sym_i8").score(rec),
                    };
                    push_top_candidate(
                        &mut top_candidates,
                        rescore_k,
                        MinScoredSlot {
                            score,
                            slot: start_slot + local_idx as u64,
                            record_id: block.record_ids[local_idx],
                        },
                    );
                }
            } else {
                stats.candidates_quant_scored += p_len;
                for local_idx in 0..p_len {
                    let rec = &block.quant_bytes
                        [local_idx * quant_stride..(local_idx + 1) * quant_stride];
                    let score = match self.header.quant_mode {
                        QuantMode::BinaryAsym4 => asym4_q.as_ref().expect("asym4").score(rec),
                        QuantMode::BinarySymI8 => sym_i8_q.as_ref().expect("sym_i8").score(rec),
                    };
                    push_top_candidate(
                        &mut top_candidates,
                        rescore_k,
                        MinScoredSlot {
                            score,
                            slot: start_slot + local_idx as u64,
                            record_id: block.record_ids[local_idx],
                        },
                    );
                }
            }
        }

        // Stage 2: Exact on-disk f32 cosine rescoring (sorted by slot for monotonic seeks).
        let mut to_rescore: Vec<MinScoredSlot> = top_candidates.into_vec();
        to_rescore.sort_unstable_by_key(|c| c.slot);

        let exact_stride = (dim * 4) as u64;
        let mut exact_buf = vec![0u8; dim * 4];
        let mut exact_hits: Vec<DiskSearchHit> = Vec::with_capacity(to_rescore.len());
        for cand in to_rescore {
            let offset = self.header.exact_offset + cand.slot * exact_stride;
            self.file.read_exact_at(&mut exact_buf, offset)?;
            let exact_score = dot_f32_le_bytes(&query_norm, &exact_buf);
            exact_hits.push(DiskSearchHit {
                record_id: cand.record_id,
                score: exact_score,
            });
        }
        stats.disk_reads_exact = exact_hits.len();
        self.total_exact_reads
            .fetch_add(exact_hits.len() as u64, Ordering::Relaxed);

        exact_hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.record_id.cmp(&b.record_id))
        });
        exact_hits.truncate(top_k);
        stats.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok((exact_hits, stats))
    }

    fn load_partition_block(
        &self,
        pid: u32,
        start_slot: u64,
        p_len: usize,
        quant_stride: usize,
    ) -> Result<(Arc<PartitionBlock>, bool)> {
        if let Ok(mut cache) = self.cache.lock()
            && let Some(hit) = cache.get(pid)
        {
            return Ok((hit, true));
        }

        let mut ids_raw = vec![0u8; p_len * 8];
        self.file
            .read_exact_at(&mut ids_raw, self.header.ids_offset + start_slot * 8)?;
        let mut record_ids = Vec::with_capacity(p_len);
        let (id_chunks, _) = ids_raw.as_chunks::<8>();
        for chunk in id_chunks {
            record_ids.push(i64::from_le_bytes(*chunk));
        }

        let mut quant_bytes = vec![0u8; p_len * quant_stride];
        self.file.read_exact_at(
            &mut quant_bytes,
            self.header.quant_offset + start_slot * quant_stride as u64,
        )?;

        let block = Arc::new(PartitionBlock::new(record_ids, quant_bytes));
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(pid, Arc::clone(&block));
        }
        Ok((block, false))
    }

    fn binary_prefilter_partition(
        &self,
        query_norm: &[f32],
        start_slot: u64,
        p_len: usize,
        keep: usize,
    ) -> Result<Vec<usize>> {
        let words = self.header.words_per_vec();
        let stride = words * 8;
        let mut q_words = vec![0u64; words];
        quantize_binary_into(query_norm, &mut q_words);

        let mut raw = vec![0u8; p_len * stride];
        self.file.read_exact_at(
            &mut raw,
            self.header.binary_offset + start_slot * stride as u64,
        )?;

        let mut vec_words = vec![0u64; words];
        let mut heap: BinaryHeap<(u32, usize)> = BinaryHeap::with_capacity(keep + 1);
        for local_idx in 0..p_len {
            let slice = &raw[local_idx * stride..(local_idx + 1) * stride];
            let (chunks, _) = slice.as_chunks::<8>();
            for (dst, c) in vec_words.iter_mut().zip(chunks.iter()) {
                *dst = u64::from_le_bytes(*c);
            }
            let dist = hamming_distance(&q_words, &vec_words);
            if heap.len() < keep {
                heap.push((dist, local_idx));
            } else if let Some(&(worst_dist, _)) = heap.peek()
                && dist < worst_dist
            {
                heap.pop();
                heap.push((dist, local_idx));
            }
        }
        let mut out: Vec<usize> = heap.into_iter().map(|(_, idx)| idx).collect();
        out.sort_unstable();
        Ok(out)
    }
}

#[inline]
fn push_top_candidate(heap: &mut BinaryHeap<MinScoredSlot>, cap: usize, cand: MinScoredSlot) {
    if heap.len() < cap {
        heap.push(cand);
    } else if let Some(worst) = heap.peek()
        && cand.score > worst.score
    {
        heap.pop();
        heap.push(cand);
    }
}

// ---------------------------------------------------------------------------
// Multi-Segment Reader + In-Memory Delta Overlay (DiskSegmentStore)
// ---------------------------------------------------------------------------

struct DeltaOverlay {
    index: AnnIndex,
    record_type: u8,
    exact_vecs: HashMap<i64, Vec<f32>>,
    tombstones: HashSet<i64>,
}

impl DeltaOverlay {
    fn estimated_ram_bytes(&self) -> usize {
        let dim = self.index.dim();
        let n = self.index.len();
        let words = dim.div_ceil(64);
        let ann_bytes = n.saturating_mul(words * 8 + dim + 4 + 48);
        let exact_bytes = self
            .exact_vecs
            .len()
            .saturating_mul(dim.saturating_mul(4).saturating_add(48));
        let tomb_bytes = self.tombstones.len().saturating_mul(16);
        ann_bytes
            .saturating_add(exact_bytes)
            .saturating_add(tomb_bytes)
    }
}

/// Multi-segment `.tseg` store with shared `max_ram_bytes` enforcement,
/// optional in-memory [`AnnIndex`] delta overlay, and query telemetry.
pub struct DiskSegmentStore {
    max_ram_bytes: usize,
    dim: Option<u32>,
    model: Option<String>,
    segments: Vec<DiskSegment>,
    delta: RwLock<Option<DeltaOverlay>>,
    last_search_ns: AtomicU64,
    disk_reads_exact: AtomicU64,
    total_searches: AtomicU64,
}

impl DiskSegmentStore {
    /// Create an empty multi-segment store bounded by `max_ram_bytes`.
    pub fn new(max_ram_bytes: usize) -> Self {
        Self {
            max_ram_bytes,
            dim: None,
            model: None,
            segments: Vec::new(),
            delta: RwLock::new(None),
            last_search_ns: AtomicU64::new(0),
            disk_reads_exact: AtomicU64::new(0),
            total_searches: AtomicU64::new(0),
        }
    }

    /// Bind this disk store to a specific embedding model. Rejects changing to a
    /// different model once bound so segments and delta overlays never mix spaces.
    pub fn set_model(&mut self, model: impl Into<String>) -> Result<()> {
        let m = model.into();
        let trimmed = m.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("disk store model must not be empty"));
        }
        if let Some(existing) = self.model.as_deref()
            && existing != trimmed
        {
            return Err(anyhow!(
                "disk store model mismatch: bound to '{existing}', cannot rebind to '{trimmed}'"
            ));
        }
        self.model = Some(trimmed.to_string());
        Ok(())
    }

    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    /// Model-checked delta upsert: guarantees delta vectors belong to the same
    /// embedding model space as the disk segments.
    pub fn upsert_delta_for_model(
        &mut self,
        model: &str,
        record_id: i64,
        vec: &[f32],
        record_type: u8,
    ) -> Result<()> {
        let trimmed = model.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("delta vector model must not be empty"));
        }
        if let Some(existing) = self.model.as_deref() {
            if existing != trimmed {
                return Err(anyhow!(
                    "delta vector model '{trimmed}' does not match store model '{existing}'"
                ));
            }
        } else {
            self.model = Some(trimmed.to_string());
        }
        self.upsert_delta(record_id, vec, record_type)
    }

    /// Model-checked search across all loaded `.tseg` segments and delta overlay.
    pub fn search_with_params_for_model(
        &self,
        model: &str,
        query: &[f32],
        top_k: usize,
        params: DiskSearchParams,
    ) -> Result<Vec<DiskSearchHit>> {
        let trimmed = model.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("query model must not be empty for disk ANN search"));
        }
        let Some(bound) = self.model.as_deref() else {
            return Err(anyhow!(
                "disk store has no bound model; refusing unverified search for '{trimmed}'"
            ));
        };
        if bound != trimmed {
            return Err(anyhow!(
                "disk ANN model mismatch: store='{bound}', query='{trimmed}'"
            ));
        }
        self.search_with_params(query, top_k, params)
    }

    /// Open all `*.tseg` segments in `dir` (sorted by filename), enforcing total `max_ram_bytes`.
    pub fn open_dir(dir: impl AsRef<Path>, max_ram_bytes: usize) -> Result<Self> {
        let dir = dir.as_ref();
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir)
            .with_context(|| format!("failed to read segment directory {}", dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("tseg") {
                paths.push(path);
            }
        }
        paths.sort();

        let mut store = Self::new(max_ram_bytes);
        for path in paths {
            let seg = match DiskSegment::open_with_config(
                &path,
                DiskSegmentOpenConfig {
                    max_ram_bytes,
                    verify_checksum: true,
                },
            ) {
                Ok(seg) => seg,
                Err(err) => {
                    crate::log::warn(
                        "ann_disk",
                        format_args!("skipping unreadable or corrupt segment {}: {err}", path.display()),
                    );
                    continue;
                }
            };
            store.add_segment(seg)?;
        }
        Ok(store)
    }

    /// Add an opened [`DiskSegment`] to the store and rebalance cache budgets under `max_ram_bytes`.
    pub fn add_segment(&mut self, segment: DiskSegment) -> Result<()> {
        if let Some(existing_dim) = self.dim {
            if segment.header().dim != existing_dim {
                return Err(anyhow!(
                    "segment {} dim {} does not match store dim {existing_dim}",
                    segment.path().display(),
                    segment.header().dim
                ));
            }
        } else {
            self.dim = Some(segment.header().dim);
        }

        let current_resident: usize = self
            .segments
            .iter()
            .map(DiskSegment::resident_ram_bytes)
            .sum();
        let delta_ram = self.delta_ram_bytes();
        let next_resident = current_resident
            .saturating_add(segment.resident_ram_bytes())
            .saturating_add(delta_ram);
        if next_resident > self.max_ram_bytes {
            return Err(anyhow!(
                "adding segment {} requires {} resident bytes, exceeding store max_ram_bytes ({})",
                segment.path().display(),
                next_resident,
                self.max_ram_bytes
            ));
        }

        self.segments.push(segment);
        self.rebalance_cache_budgets();
        Ok(())
    }

    /// Attach an existing in-memory [`AnnIndex`] as a live delta overlay.
    ///
    /// Delta entries override any matching `record_id` stored in older `.tseg` segments.
    pub fn set_delta_index(&mut self, delta: AnnIndex, record_type: u8) -> Result<()> {
        if delta.dim() == 0 {
            return Err(anyhow!("delta AnnIndex must have non-zero dim"));
        }
        let d_u32 = delta.dim() as u32;
        if let Some(existing_dim) = self.dim {
            if existing_dim != d_u32 {
                return Err(anyhow!(
                    "delta AnnIndex dim {d_u32} does not match store dim {existing_dim}"
                ));
            }
        } else {
            self.dim = Some(d_u32);
        }
        let overlay = DeltaOverlay {
            index: delta,
            record_type,
            exact_vecs: HashMap::new(),
            tombstones: HashSet::new(),
        };
        let fixed_ram: usize = self
            .segments
            .iter()
            .map(DiskSegment::resident_ram_bytes)
            .sum::<usize>()
            .saturating_add(overlay.estimated_ram_bytes());
        if fixed_ram > self.max_ram_bytes {
            return Err(anyhow!(
                "delta overlay + segment resident metadata ({fixed_ram} bytes) exceeds max_ram_bytes ({})",
                self.max_ram_bytes
            ));
        }
        if let Ok(mut guard) = self.delta.write() {
            *guard = Some(overlay);
        }
        self.rebalance_cache_budgets();
        Ok(())
    }

    /// Insert or update a fresh vector in the in-memory delta [`AnnIndex`] overlay.
    pub fn upsert_delta(&mut self, record_id: i64, vec: &[f32], record_type: u8) -> Result<()> {
        let dim = vec.len();
        if dim == 0 || dim > MAX_SEGMENT_DIM as usize {
            return Err(anyhow!("invalid delta vector dim {dim}"));
        }
        let mut norm = vec![0.0_f32; dim];
        normalize_l2_into(vec, &mut norm)?;
        let d_u32 = dim as u32;
        if let Some(existing_dim) = self.dim {
            if existing_dim != d_u32 {
                return Err(anyhow!(
                    "delta vector dim {d_u32} does not match store dim {existing_dim}"
                ));
            }
        } else {
            self.dim = Some(d_u32);
        }
        let seg_resident: usize = self
            .segments
            .iter()
            .map(DiskSegment::resident_ram_bytes)
            .sum();
        {
            let mut guard = self
                .delta
                .write()
                .map_err(|_| anyhow!("delta lock poisoned"))?;
            let overlay_model = self.model.clone().unwrap_or_else(|| "delta".to_string());
            let overlay = guard.get_or_insert_with(|| DeltaOverlay {
                index: AnnIndex::new(dim, overlay_model),
                record_type,
                exact_vecs: HashMap::new(),
                tombstones: HashSet::new(),
            });
            let words = dim.div_ceil(64);
            let per_entry_est = words * 8 + dim + 4 + 48 + dim * 4 + 48;
            let already_present = overlay.exact_vecs.contains_key(&record_id);
            let projected_ram = seg_resident
                .saturating_add(overlay.estimated_ram_bytes())
                .saturating_add(if already_present { 0 } else { per_entry_est });
            if projected_ram > self.max_ram_bytes {
                return Err(anyhow!(
                    "delta upsert would exceed store max_ram_bytes ({} > {})",
                    projected_ram,
                    self.max_ram_bytes
                ));
            }
            overlay.tombstones.remove(&record_id);
            overlay
                .index
                .upsert((overlay.record_type, record_id), &norm);
            overlay.exact_vecs.insert(record_id, norm);
        }
        self.rebalance_cache_budgets();
        Ok(())
    }

    /// Tombstone `record_id` so it is suppressed across all loaded segments and delta overlay.
    pub fn tombstone(&mut self, record_id: i64) -> Result<()> {
        let dim = self.dim.unwrap_or(1) as usize;
        let seg_resident: usize = self
            .segments
            .iter()
            .map(DiskSegment::resident_ram_bytes)
            .sum();
        {
            let mut guard = self
                .delta
                .write()
                .map_err(|_| anyhow!("delta lock poisoned"))?;
            let overlay = guard.get_or_insert_with(|| DeltaOverlay {
                index: AnnIndex::new(dim, "delta".to_string()),
                record_type: crate::ann::RECORD_TYPE_FACT,
                exact_vecs: HashMap::new(),
                tombstones: HashSet::new(),
            });
            let already_tombstoned = overlay.tombstones.contains(&record_id);
            let in_delta = overlay.exact_vecs.contains_key(&record_id);
            if !already_tombstoned && !in_delta {
                let projected_ram = seg_resident
                    .saturating_add(overlay.estimated_ram_bytes())
                    .saturating_add(16);
                if projected_ram > self.max_ram_bytes {
                    return Err(anyhow!(
                        "tombstone would exceed store max_ram_bytes ({} > {})",
                        projected_ram,
                        self.max_ram_bytes
                    ));
                }
            }
            overlay.index.remove((overlay.record_type, record_id));
            overlay.exact_vecs.remove(&record_id);
            overlay.tombstones.insert(record_id);
        }
        self.rebalance_cache_budgets();
        Ok(())
    }

    /// Search across all loaded `.tseg` segments and optional delta overlay.
    pub fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<DiskSearchHit>> {
        self.search_with_params(query, top_k, DiskSearchParams::default())
    }

    /// Search across all segments + delta overlay with explicit tuning parameters.
    pub fn search_with_params(
        &self,
        query: &[f32],
        top_k: usize,
        params: DiskSearchParams,
    ) -> Result<Vec<DiskSearchHit>> {
        let started = Instant::now();
        if top_k == 0 {
            return Ok(Vec::new());
        }
        let top_k = top_k.min(MAX_SEARCH_TOP_K);
        let mut params = params;
        if params.rescore_k > MAX_SEARCH_RESCORE_K {
            params.rescore_k = MAX_SEARCH_RESCORE_K;
        }
        let Some(dim) = self.dim else {
            return Ok(Vec::new());
        };
        if query.len() != dim as usize {
            return Err(anyhow!(
                "query dimension mismatch: got {}, expected {dim}",
                query.len()
            ));
        }
        let mut query_norm = vec![0.0_f32; dim as usize];
        normalize_l2_into(query, &mut query_norm)?;

        // Snapshot delta hits under read lock, then merge with segment hits.
        let mut merged: HashMap<i64, f32> = HashMap::new();
        let mut delta_hits: Vec<DiskSearchHit> = Vec::new();
        let delta_guard = self
            .delta
            .read()
            .map_err(|_| anyhow!("delta lock poisoned"))?;
        let extra_oversample = if let Some(overlay) = delta_guard.as_ref() {
            let raw_delta = overlay.index.search_candidates(
                &query_norm,
                top_k,
                top_k.saturating_mul(4).clamp(32, MAX_SEARCH_RESCORE_K),
            );
            for (key, approx_score) in raw_delta {
                let (_rec_type, rec_id): AnnKey = key;
                if overlay.tombstones.contains(&rec_id) {
                    continue;
                }
                let exact = overlay
                    .exact_vecs
                    .get(&rec_id)
                    .map(|v| dot_f32(&query_norm, v))
                    .unwrap_or(approx_score);
                delta_hits.push(DiskSearchHit {
                    record_id: rec_id,
                    score: exact,
                });
            }
            overlay
                .tombstones
                .len()
                .saturating_add(overlay.index.len())
                .min(64)
        } else {
            0
        };

        // Oversample slightly from segments when delta overrides or tombstones exist.
        let per_seg_k = top_k
            .saturating_add(extra_oversample)
            .min(MAX_SEARCH_TOP_K);
        let mut exact_reads = 0u64;
        for seg in &self.segments {
            let (hits, stats) = seg.search_with_params(&query_norm, per_seg_k, params)?;
            exact_reads += stats.disk_reads_exact as u64;
            for hit in hits {
                if let Some(overlay) = delta_guard.as_ref()
                    && (overlay.tombstones.contains(&hit.record_id)
                        || overlay.index.contains((overlay.record_type, hit.record_id)))
                {
                    continue;
                }
                // Later segments override earlier segments for the same record_id.
                merged.insert(hit.record_id, hit.score);
            }
        }
        drop(delta_guard);

        for hit in delta_hits {
            merged.insert(hit.record_id, hit.score);
        }

        let mut results: Vec<DiskSearchHit> = merged
            .into_iter()
            .map(|(record_id, score)| DiskSearchHit { record_id, score })
            .collect();
        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.record_id.cmp(&b.record_id))
        });
        results.truncate(top_k);

        let elapsed_ns = started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        self.last_search_ns.store(elapsed_ns, Ordering::Relaxed);
        self.disk_reads_exact
            .fetch_add(exact_reads, Ordering::Relaxed);
        self.total_searches.fetch_add(1, Ordering::Relaxed);

        Ok(results)
    }

    /// Return current store telemetry including RAM footprint, disk bytes, and exact disk reads.
    pub fn telemetry(&self) -> DiskStoreTelemetry {
        let total_vectors = self.segments.iter().map(|s| s.header().count).sum();
        let disk_bytes = self.segments.iter().map(DiskSegment::disk_bytes).sum();
        let seg_ram: usize = self
            .segments
            .iter()
            .map(DiskSegment::estimated_ram_bytes)
            .sum();
        let (delta_vectors, delta_ram) = self
            .delta
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|o| (o.index.len(), o.estimated_ram_bytes())))
            .unwrap_or((0, 0));
        DiskStoreTelemetry {
            segment_count: self.segments.len(),
            total_vectors,
            delta_vectors,
            estimated_ram_bytes: seg_ram.saturating_add(delta_ram),
            disk_bytes,
            last_search_ms: (self.last_search_ns.load(Ordering::Relaxed) as f64) / 1_000_000.0,
            disk_reads_exact: self.disk_reads_exact.load(Ordering::Relaxed),
            total_searches: self.total_searches.load(Ordering::Relaxed),
        }
    }

    fn delta_ram_bytes(&self) -> usize {
        self.delta
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(DeltaOverlay::estimated_ram_bytes))
            .unwrap_or(0)
    }

    fn rebalance_cache_budgets(&self) {
        if self.segments.is_empty() {
            return;
        }
        let fixed_ram: usize = self
            .segments
            .iter()
            .map(DiskSegment::resident_ram_bytes)
            .sum::<usize>()
            .saturating_add(self.delta_ram_bytes());
        let remaining = self.max_ram_bytes.saturating_sub(fixed_ram);
        let per_segment = remaining / self.segments.len();
        for seg in &self.segments {
            seg.set_cache_budget(per_segment);
        }
    }
}
