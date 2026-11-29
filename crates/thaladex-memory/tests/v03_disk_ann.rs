#![forbid(unsafe_code)]

use std::{
    cmp::Ordering as CmpOrdering,
    collections::{BinaryHeap, HashSet},
    fs::{self, OpenOptions},
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use tempfile::TempDir;
use serde_json::{Value, json};
use std::{
    io::Read,
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering as AtomicOrdering},
    },
    thread,
    time::Duration,
};
use thaladex_memory::{
    ann::{AnnIndex, RECORD_TYPE_FACT},
    ann_disk::{
        DEFAULT_MAX_RAM_BYTES, DiskSearchParams, DiskSegment, DiskSegmentBuildConfig,
        DiskSegmentBuilder, DiskSegmentHeader, DiskSegmentOpenConfig, DiskSegmentStore,
        MAX_PARTITIONS, MAX_SEARCH_RESCORE_K, MAX_SEARCH_TOP_K, QuantMode, TSEG_FOOTER_SIZE,
        TSEG_HEADER_SIZE, TSEG_MAGIC, TSEG_VERSION,
    },
    config::Config,
    http, index,
    memory::{MemoryStore, NewEpisode, NewFact},
};

/// Deterministic SplitMix64 PRNG for reproducible synthetic embedding workloads.
struct TestRng {
    state: u64,
}

impl TestRng {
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
    fn next_f32_unit(&mut self) -> f32 {
        // Uniform in (-1.0, 1.0)
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    /// Fast approximate standard normal via sum of 3 uniform variates (mean 0, std ~1).
    #[inline]
    fn next_approx_normal(&mut self) -> f32 {
        self.next_f32_unit() + self.next_f32_unit() + self.next_f32_unit()
    }
}

fn normalize_vec(v: &mut [f32]) {
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Generate `num_clusters` unit-normalized cluster centers of dimension `dim`.
fn make_cluster_centers(num_clusters: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = TestRng::new(seed);
    let mut centers = Vec::with_capacity(num_clusters);
    for _ in 0..num_clusters {
        let mut c = vec![0.0_f32; dim];
        for slot in &mut c {
            *slot = rng.next_approx_normal();
        }
        normalize_vec(&mut c);
        centers.push(c);
    }
    centers
}

/// Generate a single normalized vector around `center` with per-coordinate noise `sigma`.
fn sample_clustered_into(center: &[f32], sigma: f32, rng: &mut TestRng, out: &mut [f32]) {
    for (dst, &c) in out.iter_mut().zip(center.iter()) {
        *dst = c + sigma * rng.next_approx_normal();
    }
    normalize_vec(out);
}

fn exact_top_k(dataset: &[(i64, Vec<f32>)], query: &[f32], k: usize) -> Vec<(i64, f32)> {
    let mut scored: Vec<(i64, f32)> = dataset
        .iter()
        .map(|(id, v)| (*id, dot_f32(query, v)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);
    scored
}

fn recall_at_k(exact: &[(i64, f32)], approx: &[i64], k: usize) -> f64 {
    let truth: HashSet<i64> = exact.iter().take(k).map(|(id, _)| *id).collect();
    let hits = approx
        .iter()
        .take(k)
        .filter(|id| truth.contains(id))
        .count();
    hits as f64 / (k.min(truth.len()).max(1) as f64)
}

#[derive(Debug, Clone, Copy)]
struct MinHit {
    score: f32,
    id: i64,
}

impl PartialEq for MinHit {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for MinHit {}

impl PartialOrd for MinHit {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinHit {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

fn read_vm_hwm_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let num = rest.split_whitespace().next()?;
            return num.parse::<u64>().ok();
        }
    }
    None
}

fn read_vm_rss_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let num = rest.split_whitespace().next()?;
            return num.parse::<u64>().ok();
        }
    }
    None
}

struct DirCleanupGuard(PathBuf);
impl Drop for DirCleanupGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_recall_roundtrip(n: usize, num_clusters: usize, quant_mode: QuantMode) {
    let dim = 384usize;
    let tmp = TempDir::new().expect("tempdir");
    let seg_path = tmp.path().join("clustered.tseg");

    let centers = make_cluster_centers(num_clusters, dim, 0x1111_2222_3333_4444);
    let mut rng = TestRng::new(0x5555_6666_7777_8888);
    let mut dataset = Vec::with_capacity(n);

    let mut cfg = DiskSegmentBuildConfig::new(dim);
    cfg.quant_mode = quant_mode;
    cfg.temp_dir = Some(tmp.path().to_path_buf());
    let mut builder = DiskSegmentBuilder::new(cfg).expect("builder");

    for i in 0..n {
        let c = &centers[i % num_clusters];
        let mut v = vec![0.0_f32; dim];
        sample_clustered_into(c, 0.04, &mut rng, &mut v);
        let rec_id = 10_000 + i as i64;
        builder.push(rec_id, &v).expect("push");
        dataset.push((rec_id, v));
    }

    let report = builder.finish(&seg_path).expect("finish");
    assert_eq!(report.count, n as u64);
    assert_eq!(report.dim, dim as u32);
    assert_eq!(report.quant_mode, quant_mode);
    assert!(report.disk_bytes > (n * dim * 4) as u64);

    let seg = DiskSegment::open(&seg_path).expect("open segment");
    assert_eq!(seg.header().count, n as u64);
    assert_eq!(seg.header().quant_mode, quant_mode);

    let num_queries = 25usize;
    let mut total_recall = 0.0_f64;
    for q_idx in 0..num_queries {
        let c = &centers[(q_idx * 7) % num_clusters];
        let mut q = vec![0.0_f32; dim];
        sample_clustered_into(c, 0.04, &mut rng, &mut q);

        let exact = exact_top_k(&dataset, &q, 10);
        let (hits, stats) = seg
            .search_with_params(&q, 10, DiskSearchParams::default())
            .expect("search");
        assert_eq!(hits.len(), 10);
        assert!(stats.disk_reads_exact >= 10 && stats.disk_reads_exact <= 256);

        // Verify returned scores match exact cosine similarity.
        for hit in &hits {
            let idx = (hit.record_id - 10_000) as usize;
            let expected_cos = dot_f32(&q, &dataset[idx].1);
            assert!(
                (hit.score - expected_cos).abs() < 1e-5,
                "exact rescore mismatch: got {}, expected {}",
                hit.score,
                expected_cos
            );
        }

        let hit_ids: Vec<i64> = hits.iter().map(|h| h.record_id).collect();
        total_recall += recall_at_k(&exact, &hit_ids, 10);
    }

    let avg_recall = total_recall / num_queries as f64;
    assert!(
        avg_recall >= 0.99,
        "Recall@10 {avg_recall:.4} < 0.99 for n={n}, mode={quant_mode:?}"
    );
}

#[test]
fn roundtrip_2k_clustered_asym4_and_symi8_recall_ge_99() {
    run_recall_roundtrip(2_000, 32, QuantMode::BinaryAsym4);
    run_recall_roundtrip(2_000, 32, QuantMode::BinarySymI8);
}

#[test]
fn roundtrip_10k_clustered_384d_recall_ge_99_and_exact_on_disk() {
    run_recall_roundtrip(10_000, 64, QuantMode::BinaryAsym4);
}

#[test]
fn strict_max_ram_bytes_enforced_with_lru_eviction() {
    let dim = 384usize;
    let n = 4_000usize;
    let num_clusters = 48usize;
    let tmp = TempDir::new().expect("tempdir");
    let seg_path = tmp.path().join("bounded.tseg");

    let centers = make_cluster_centers(num_clusters, dim, 0xCAFE_BABE_0001);
    let mut rng = TestRng::new(0xCAFE_BABE_0002);
    let mut cfg = DiskSegmentBuildConfig::new(dim);
    cfg.num_partitions = Some(64);
    cfg.temp_dir = Some(tmp.path().to_path_buf());
    let mut builder = DiskSegmentBuilder::new(cfg).expect("builder");
    for i in 0..n {
        let mut v = vec![0.0_f32; dim];
        sample_clustered_into(&centers[i % num_clusters], 0.04, &mut rng, &mut v);
        builder.push(i as i64, &v).expect("push");
    }
    builder.finish(&seg_path).expect("finish");

    // 1. Impossibly small RAM budget must be rejected cleanly on open.
    let tiny_err = DiskSegment::open_with_config(
        &seg_path,
        DiskSegmentOpenConfig {
            max_ram_bytes: 16 * 1024,
            verify_checksum: true,
        },
    );
    assert!(
        tiny_err.is_err(),
        "opening segment with max_ram_bytes below resident routing size must fail"
    );

    // 2. Tight RAM budget (resident + 32 KiB cache) forces continuous LRU eviction.
    let probe = DiskSegment::open(&seg_path).expect("probe open");
    let tight_budget = probe.resident_ram_bytes() + 32 * 1024;
    drop(probe);

    let seg = DiskSegment::open_with_config(
        &seg_path,
        DiskSegmentOpenConfig {
            max_ram_bytes: tight_budget,
            verify_checksum: true,
        },
    )
    .expect("tight open");
    assert!(seg.estimated_ram_bytes() <= tight_budget);

    let mut total_misses = 0usize;
    for q_idx in 0..30 {
        let mut q = vec![0.0_f32; dim];
        sample_clustered_into(&centers[q_idx % num_clusters], 0.04, &mut rng, &mut q);
        let (hits, stats) = seg
            .search_with_params(&q, 10, DiskSearchParams::default())
            .expect("search under tight budget");
        assert_eq!(hits.len(), 10);
        total_misses += stats.cache_misses;
        assert!(
            seg.estimated_ram_bytes() <= tight_budget,
            "RAM budget violated: {} > {}",
            seg.estimated_ram_bytes(),
            tight_budget
        );
    }
    assert!(
        total_misses > 64,
        "expected LRU evictions and reloads under tight cache budget, got {total_misses} misses"
    );
}

#[test]
fn sha256_corruption_detected_in_header_payload_and_footer() {
    let dim = 64usize;
    let tmp = TempDir::new().expect("tempdir");
    let valid_path = tmp.path().join("valid.tseg");

    let mut cfg = DiskSegmentBuildConfig::new(dim);
    cfg.temp_dir = Some(tmp.path().to_path_buf());
    let mut builder = DiskSegmentBuilder::new(cfg).expect("builder");
    let mut rng = TestRng::new(0xDEAD_BEEF);
    for i in 0..300 {
        let mut v = vec![0.0_f32; dim];
        for slot in &mut v {
            *slot = rng.next_approx_normal();
        }
        builder.push(i, &v).expect("push");
    }
    builder.finish(&valid_path).expect("finish");
    let seg = DiskSegment::open(&valid_path).expect("valid open");
    let file_len = seg.disk_bytes();
    let exact_off = seg.header().exact_offset;
    let footer_off = seg.header().footer_offset;
    drop(seg);

    let flip_and_expect_reject = |name: &str, byte_offset: u64| {
        let corrupted = tmp.path().join(name);
        fs::copy(&valid_path, &corrupted).expect("copy");
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&corrupted)
            .expect("open rw");
        let mut byte = [0u8; 1];
        f.seek(SeekFrom::Start(byte_offset)).expect("seek");
        std::io::Read::read_exact(&mut f, &mut byte).expect("read");
        byte[0] ^= 0x01;
        f.seek(SeekFrom::Start(byte_offset)).expect("seek back");
        f.write_all(&byte).expect("write");
        f.sync_all().expect("sync");
        drop(f);

        let res = DiskSegment::open(&corrupted);
        assert!(
            res.is_err(),
            "corrupted segment {name} (flipped byte at {byte_offset}) should be rejected"
        );
    };

    // Flip 1 bit in header (`entry_point` byte).
    flip_and_expect_reject("corrupt_header.tseg", 28);
    // Flip 1 bit in exact f32 payload.
    flip_and_expect_reject("corrupt_payload.tseg", exact_off + 17);
    // Flip 1 bit in trailing 32-byte SHA-256 footer.
    flip_and_expect_reject("corrupt_footer.tseg", footer_off + 15);
    // Sanity check original file length.
    assert_eq!(file_len, footer_off + TSEG_FOOTER_SIZE as u64);
}

#[test]
fn malformed_truncated_headers_and_symlinks_rejected() {
    let tmp = TempDir::new().expect("tempdir");

    let write_case = |name: &str, bytes: &[u8]| -> PathBuf {
        let p = tmp.path().join(name);
        fs::write(&p, bytes).expect("write fuzz case");
        p
    };

    // 1. Empty and truncated files.
    assert!(DiskSegment::open(write_case("empty.tseg", &[])).is_err());
    assert!(DiskSegment::open(write_case("short_64.tseg", &[0u8; 64])).is_err());
    assert!(DiskSegment::open(write_case("no_footer.tseg", &[0u8; TSEG_HEADER_SIZE])).is_err());

    // Helper to build a structurally signed header with arbitrary mutated fields.
    let write_mutated_header = |name: &str, mutate: fn(&mut [u8; TSEG_HEADER_SIZE])| -> PathBuf {
        let mut hdr = [0u8; TSEG_HEADER_SIZE];
        hdr[0..8].copy_from_slice(b"TDXSEG01");
        hdr[8..12].copy_from_slice(&1u32.to_le_bytes()); // version
        hdr[12..16].copy_from_slice(&64u32.to_le_bytes()); // dim
        hdr[16..24].copy_from_slice(&0u64.to_le_bytes()); // count
        hdr[24..26].copy_from_slice(&16u16.to_le_bytes()); // graph_degree
        hdr[26] = 1; // quant_mode
        hdr[27] = 0; // flags
        // offsets for empty segment = 128
        for idx in 0..8 {
            let off = 36 + idx * 8;
            hdr[off..off + 8].copy_from_slice(&(TSEG_HEADER_SIZE as u64).to_le_bytes());
        }
        mutate(&mut hdr);
        let mut full = Vec::with_capacity(TSEG_HEADER_SIZE + TSEG_FOOTER_SIZE);
        full.extend_from_slice(&hdr);
        full.extend_from_slice(&[0u8; TSEG_FOOTER_SIZE]);
        write_case(name, &full)
    };

    // Bad magic.
    assert!(
        DiskSegment::open(write_mutated_header("bad_magic.tseg", |h| {
            h[0..8].copy_from_slice(b"NOPE0001");
        }))
        .is_err()
    );

    // Unsupported version.
    assert!(
        DiskSegment::open(write_mutated_header("bad_ver.tseg", |h| {
            h[8..12].copy_from_slice(&99u32.to_le_bytes());
        }))
        .is_err()
    );

    // dim == 0 and dim > 16384.
    assert!(
        DiskSegment::open(write_mutated_header("dim_zero.tseg", |h| {
            h[12..16].copy_from_slice(&0u32.to_le_bytes());
        }))
        .is_err()
    );
    assert!(
        DiskSegment::open(write_mutated_header("dim_huge.tseg", |h| {
            h[12..16].copy_from_slice(&16_385u32.to_le_bytes());
        }))
        .is_err()
    );

    // Unknown quant_mode and non-zero flags / reserved bytes.
    assert!(
        DiskSegment::open(write_mutated_header("bad_quant.tseg", |h| {
            h[26] = 7;
        }))
        .is_err()
    );
    assert!(
        DiskSegment::open(write_mutated_header("bad_flags.tseg", |h| {
            h[27] = 1;
        }))
        .is_err()
    );
    assert!(
        DiskSegment::open(write_mutated_header("bad_resv.tseg", |h| {
            h[120] = 0xFF;
        }))
        .is_err()
    );

    // Integer overflow attempt (`count = u64::MAX`, `dim = 16384`).
    assert!(
        DiskSegment::open(write_mutated_header("overflow.tseg", |h| {
            h[12..16].copy_from_slice(&16_384u32.to_le_bytes());
            h[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
            h[32..36].copy_from_slice(&1u32.to_le_bytes());
        }))
        .is_err()
    );

    // Truncated valid segment.
    let valid_path = tmp.path().join("ok.tseg");
    let mut cfg = DiskSegmentBuildConfig::new(32);
    cfg.temp_dir = Some(tmp.path().to_path_buf());
    let mut builder = DiskSegmentBuilder::new(cfg).expect("builder");
    builder.push(1, &[1.0_f32; 32]).expect("push");
    builder.finish(&valid_path).expect("finish");

    let mut raw = fs::read(&valid_path).expect("read");
    raw.truncate(raw.len() - 10);
    assert!(DiskSegment::open(write_case("trunc_valid.tseg", &raw)).is_err());

    // Symlink refusal on Unix.
    #[cfg(unix)]
    {
        let link_path = tmp.path().join("link.tseg");
        std::os::unix::fs::symlink(&valid_path, &link_path).expect("symlink");
        assert!(
            DiskSegment::open(&link_path).is_err(),
            "DiskSegment::open must refuse symlinks via O_NOFOLLOW"
        );
    }
}

#[test]
fn multi_segment_delta_merge_tombstone_and_telemetry() {
    let dim = 128usize;
    let tmp = TempDir::new().expect("tempdir");
    let seg_dir = tmp.path().join("segments");
    fs::create_dir_all(&seg_dir).expect("mkdir");

    let centers = make_cluster_centers(16, dim, 0x7777_8888);
    let mut rng = TestRng::new(0x9999_AAAA);
    let mut all_vecs: Vec<(i64, Vec<f32>)> = Vec::new();

    // Segment 1: IDs 1..=500
    let mut cfg1 = DiskSegmentBuildConfig::new(dim);
    cfg1.temp_dir = Some(tmp.path().to_path_buf());
    let mut b1 = DiskSegmentBuilder::new(cfg1).expect("b1");
    for i in 1..=500i64 {
        let mut v = vec![0.0_f32; dim];
        sample_clustered_into(&centers[(i as usize) % 16], 0.05, &mut rng, &mut v);
        b1.push(i, &v).expect("push");
        all_vecs.push((i, v));
    }
    b1.finish(seg_dir.join("seg_0001.tseg")).expect("finish 1");

    // Segment 2: IDs 501..=1000
    let mut cfg2 = DiskSegmentBuildConfig::new(dim);
    cfg2.quant_mode = QuantMode::BinarySymI8;
    cfg2.temp_dir = Some(tmp.path().to_path_buf());
    let mut b2 = DiskSegmentBuilder::new(cfg2).expect("b2");
    for i in 501..=1000i64 {
        let mut v = vec![0.0_f32; dim];
        sample_clustered_into(&centers[(i as usize) % 16], 0.05, &mut rng, &mut v);
        b2.push(i, &v).expect("push");
        all_vecs.push((i, v));
    }
    b2.finish(seg_dir.join("seg_0002.tseg")).expect("finish 2");

    let budget = 8 * 1024 * 1024;
    let mut store = DiskSegmentStore::open_dir(&seg_dir, budget).expect("open_dir");
    let t0 = store.telemetry();
    assert_eq!(t0.segment_count, 2);
    assert_eq!(t0.total_vectors, 1000);
    assert!(t0.disk_bytes > 0);
    assert!(t0.estimated_ram_bytes <= budget);

    // Query near vector #42 and verify it is top-1.
    let target_query = all_vecs[41].1.clone();
    let hits = store.search(&target_query, 10).expect("search");
    assert_eq!(hits[0].record_id, 42);
    assert!((hits[0].score - 1.0).abs() < 1e-5);

    // Insert a brand-new exact match into the delta overlay (`id = 999_001`).
    store
        .upsert_delta(999_001, &target_query, RECORD_TYPE_FACT)
        .expect("upsert_delta");
    // Tombstone #42 so it must no longer appear.
    store.tombstone(42).expect("tombstone");

    let hits_after = store.search(&target_query, 10).expect("search after delta");
    assert_eq!(hits_after[0].record_id, 999_001);
    assert!(
        !hits_after.iter().any(|h| h.record_id == 42),
        "tombstoned record_id 42 must be suppressed"
    );

    // Test attaching an external `AnnIndex` directly via `set_delta_index`.
    let mut ext_delta = AnnIndex::new(dim, "test-model".to_string());
    // Override vector #43 (which lives in segment 1) with an orthogonal vector,
    // and add vector #999_002 identical to `target_query`.
    let mut anti = target_query.clone();
    for x in &mut anti {
        *x = -*x;
    }
    ext_delta.upsert((RECORD_TYPE_FACT, 42), &anti);
    ext_delta.upsert((RECORD_TYPE_FACT, 999_002), &target_query);
    store
        .set_delta_index(ext_delta, RECORD_TYPE_FACT)
        .expect("set_delta_index");

    let hits_ext = store.search(&target_query, 10).expect("search ext delta");
    assert_eq!(hits_ext[0].record_id, 999_002);
    assert!(
        !hits_ext.iter().any(|h| h.record_id == 42),
        "delta-overridden record_id 42 (now opposite direction) must not appear in top-10"
    );

    let t1 = store.telemetry();
    assert_eq!(t1.delta_vectors, 2);
    assert_eq!(t1.total_searches, 3);
    assert!(t1.disk_reads_exact > 0);
    assert!(t1.estimated_ram_bytes <= budget);
}

#[test]
fn atomic_publication_determinism_and_empty_segment() {
    let dim = 64usize;
    let tmp = TempDir::new().expect("tempdir");

    // 1. Empty segment builds, passes SHA-256, and searches cleanly.
    let empty_path = tmp.path().join("empty.tseg");
    let mut cfg = DiskSegmentBuildConfig::new(dim);
    cfg.temp_dir = Some(tmp.path().to_path_buf());
    let b_empty = DiskSegmentBuilder::new(cfg).expect("empty builder");
    let rep_empty = b_empty.finish(&empty_path).expect("finish empty");
    assert_eq!(rep_empty.count, 0);
    assert_eq!(
        rep_empty.disk_bytes,
        (TSEG_HEADER_SIZE + TSEG_FOOTER_SIZE) as u64
    );
    let seg_empty = DiskSegment::open(&empty_path).expect("open empty");
    let hits = seg_empty.search(&[1.0_f32; 64], 10).expect("search empty");
    assert!(hits.is_empty());

    // 2. Reject invalid vectors during push.
    let mut cfg_v = DiskSegmentBuildConfig::new(dim);
    cfg_v.temp_dir = Some(tmp.path().to_path_buf());
    let mut b_val = DiskSegmentBuilder::new(cfg_v).expect("val builder");
    assert!(b_val.push(1, &[0.0_f32; 64]).is_err());
    assert!(b_val.push(2, &[f32::NAN; 64]).is_err());
    assert!(b_val.push(3, &[1.0_f32; 63]).is_err());

    // 3. Deterministic bit-for-bit identical build + atomic overwrite with zero stray files.
    let out_dir = tmp.path().join("pub");
    fs::create_dir_all(&out_dir).expect("mkdir pub");
    let target = out_dir.join("seg.tseg");

    let build_once = |path: &Path| {
        let mut cfg = DiskSegmentBuildConfig::new(dim);
        cfg.temp_dir = Some(tmp.path().to_path_buf());
        let mut b = DiskSegmentBuilder::new(cfg).expect("builder");
        let mut rng = TestRng::new(0x1234_5678);
        for i in 0..256i64 {
            let mut v = vec![0.0_f32; dim];
            for s in &mut v {
                *s = rng.next_approx_normal();
            }
            b.push(i, &v).expect("push");
        }
        b.finish(path).expect("finish")
    };

    let rep1 = build_once(&target);
    let rep2 = build_once(&target); // atomic overwrite
    assert_eq!(rep1.sha256_hex, rep2.sha256_hex);
    assert_eq!(rep1.disk_bytes, rep2.disk_bytes);

    let entries: Vec<_> = fs::read_dir(&out_dir)
        .expect("read_dir")
        .map(|e| e.expect("entry").file_name())
        .collect();
    assert_eq!(
        entries.len(),
        1,
        "no temporary files may remain after atomic persist"
    );
}

fn run_scale_benchmark(
    label: &str,
    n: usize,
    dim: usize,
    num_clusters: usize,
    quant_mode: QuantMode,
    max_ram_bytes: usize,
) {
    let bench_root = PathBuf::from(format!(
        "/var/tmp/thaladex-disk-ann-bench-{}-{}",
        label,
        std::process::id()
    ));
    let _cleanup = DirCleanupGuard(bench_root.clone());
    fs::create_dir_all(&bench_root).expect("create bench dir on NVMe");
    let seg_path = bench_root.join(format!("{label}.tseg"));

    let centers = make_cluster_centers(num_clusters, dim, 0xBADC_0FFE_E001);
    let mut q_rng = TestRng::new(0xBADC_0FFE_E002);
    let num_queries = 30usize;
    let mut queries = Vec::with_capacity(num_queries);
    for q_idx in 0..num_queries {
        let mut q = vec![0.0_f32; dim];
        sample_clustered_into(
            &centers[(q_idx * 13) % num_clusters],
            0.04,
            &mut q_rng,
            &mut q,
        );
        queries.push(q);
    }

    // Track exact brute-force top-10 inline while streaming so benchmark harness uses < 1 MiB RAM.
    let mut exact_heaps: Vec<BinaryHeap<MinHit>> = (0..num_queries)
        .map(|_| BinaryHeap::with_capacity(11))
        .collect();

    let mut cfg = DiskSegmentBuildConfig::new(dim);
    cfg.quant_mode = quant_mode;
    cfg.temp_dir = Some(bench_root.clone());
    let mut builder = DiskSegmentBuilder::new(cfg).expect("builder");

    let mut data_rng = TestRng::new(0xBADC_0FFE_E003);
    let mut vec_buf = vec![0.0_f32; dim];

    let total_start = Instant::now();
    let mut push_time = std::time::Duration::ZERO;
    for i in 0..n {
        let c = &centers[i % num_clusters];
        sample_clustered_into(c, 0.04, &mut data_rng, &mut vec_buf);
        let rec_id = i as i64;

        let t_push = Instant::now();
        builder.push(rec_id, &vec_buf).expect("push");
        push_time += t_push.elapsed();

        for (q_idx, q) in queries.iter().enumerate() {
            let s = dot_f32(q, &vec_buf);
            let heap = &mut exact_heaps[q_idx];
            if heap.len() < 10 {
                heap.push(MinHit {
                    score: s,
                    id: rec_id,
                });
            } else if let Some(worst) = heap.peek()
                && s > worst.score
            {
                heap.pop();
                heap.push(MinHit {
                    score: s,
                    id: rec_id,
                });
            }
        }
    }

    let finish_start = Instant::now();
    let report = builder.finish(&seg_path).expect("finish");
    let finish_secs = finish_start.elapsed().as_secs_f64();
    let pure_build_secs = push_time.as_secs_f64() + finish_secs;
    let total_stream_and_build_secs = total_start.elapsed().as_secs_f64();
    let hwm_after_build_mib = read_vm_hwm_kib().unwrap_or(0) as f64 / 1024.0;

    let open_start = Instant::now();
    let seg = DiskSegment::open_with_config(
        &seg_path,
        DiskSegmentOpenConfig {
            max_ram_bytes,
            verify_checksum: true,
        },
    )
    .expect("open segment");
    let open_secs = open_start.elapsed().as_secs_f64();

    // Pass 1: Cold-cache query latencies + exact Recall@10.
    let mut cold_latencies_ms = Vec::with_capacity(num_queries);
    let mut recall_sum = 0.0_f64;
    let mut exact_reads_sum = 0usize;
    for (q_idx, q) in queries.iter().enumerate() {
        let (hits, stats) = seg
            .search_with_params(q, 10, DiskSearchParams::default())
            .expect("cold search");
        cold_latencies_ms.push(stats.elapsed_ms);
        exact_reads_sum += stats.disk_reads_exact;

        let mut truth: Vec<(i64, f32)> =
            exact_heaps[q_idx].iter().map(|h| (h.id, h.score)).collect();
        truth.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let approx_ids: Vec<i64> = hits.iter().map(|h| h.record_id).collect();
        recall_sum += recall_at_k(&truth, &approx_ids, 10);
    }

    // Pass 2: Warm-cache query latencies.
    let mut warm_latencies_ms = Vec::with_capacity(num_queries);
    for q in &queries {
        let (_hits, stats) = seg
            .search_with_params(q, 10, DiskSearchParams::default())
            .expect("warm search");
        warm_latencies_ms.push(stats.elapsed_ms);
    }

    cold_latencies_ms.sort_by(f64::total_cmp);
    warm_latencies_ms.sort_by(f64::total_cmp);
    let pct = |xs: &[f64], p: f64| -> f64 {
        let idx = ((xs.len() as f64 - 1.0) * p).round() as usize;
        xs[idx.min(xs.len() - 1)]
    };

    let avg_recall = recall_sum / num_queries as f64;
    let disk_mib = report.disk_bytes as f64 / (1024.0 * 1024.0);
    let est_ram_mib = seg.estimated_ram_bytes() as f64 / (1024.0 * 1024.0);
    let rss_mib = read_vm_rss_kib().unwrap_or(0) as f64 / 1024.0;
    let hwm_final_mib = read_vm_hwm_kib().unwrap_or(0) as f64 / 1024.0;

    println!(
        "[DISK-ANN BENCH {label}] N={n} dim={dim} mode={quant_mode:?} partitions={} \
         build_pure={pure_build_secs:.2}s (push={:.2}s finish={finish_secs:.2}s total_w_gen={total_stream_and_build_secs:.2}s) \
         open_verify={open_secs:.2}s disk={disk_mib:.2} MiB est_ram={est_ram_mib:.2} MiB \
         VmRSS={rss_mib:.2} MiB VmHWM_build={hwm_after_build_mib:.2} MiB VmHWM_final={hwm_final_mib:.2} MiB \
         cold_p50={:.2}ms cold_p95={:.2}ms warm_p50={:.2}ms warm_p95={:.2}ms \
         avg_exact_reads={:.1} Recall@10={avg_recall:.4}",
        report.num_partitions,
        push_time.as_secs_f64(),
        pct(&cold_latencies_ms, 0.50),
        pct(&cold_latencies_ms, 0.95),
        pct(&warm_latencies_ms, 0.50),
        pct(&warm_latencies_ms, 0.95),
        exact_reads_sum as f64 / num_queries as f64,
    );

    assert!(
        seg.estimated_ram_bytes() <= max_ram_bytes,
        "estimated RAM exceeded max_ram_bytes"
    );
    assert!(
        avg_recall >= 0.99,
        "scale benchmark Recall@10 {avg_recall:.4} < 0.99"
    );
}

#[test]
#[ignore = "heavy 250K + 1M x 384d release stress benchmark on NVMe"]
fn bench_disk_ann_1m_scale() {
    run_scale_benchmark(
        "250k_384d_asym4",
        250_000,
        384,
        256,
        QuantMode::BinaryAsym4,
        DEFAULT_MAX_RAM_BYTES,
    );
    run_scale_benchmark(
        "1m_384d_asym4",
        1_000_000,
        384,
        512,
        QuantMode::BinaryAsym4,
        DEFAULT_MAX_RAM_BYTES,
    );
}

struct DiskAnnMockEmbedder {
    endpoint: String,
    stop: Arc<AtomicBool>,
}

impl DiskAnnMockEmbedder {
    fn start(dim: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock embedder");
        let addr = listener.local_addr().expect("mock embedder addr");
        listener.set_nonblocking(true).expect("set nonblocking");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        thread::spawn(move || {
            while !stop_flag.load(AtomicOrdering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = Vec::new();
                        let mut tmp = [0u8; 4096];
                        let mut content_len = 0usize;
                        let mut header_end = None;
                        while let Ok(n) = stream.read(&mut tmp) {
                            if n == 0 {
                                break;
                            }
                            buf.extend_from_slice(&tmp[..n]);
                            if header_end.is_none()
                                && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                            {
                                header_end = Some(pos + 4);
                                let headers = String::from_utf8_lossy(&buf[..pos]);
                                for line in headers.lines() {
                                    if let Some(rest) = line
                                        .strip_prefix("Content-Length:")
                                        .or_else(|| line.strip_prefix("content-length:"))
                                    {
                                        content_len = rest.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                            if let Some(h) = header_end
                                && buf.len() >= h + content_len
                            {
                                break;
                            }
                        }
                        let body_slice = header_end
                            .map(|h| &buf[h..buf.len().min(h + content_len)])
                            .unwrap_or(&[]);
                        let req_json: Value =
                            serde_json::from_slice(body_slice).unwrap_or_else(|_| json!({}));
                        let input = req_json["input"]
                            .as_str()
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let model = req_json["model"]
                            .as_str()
                            .unwrap_or("test-disk-ann-embed");
                        let mut vec = vec![0.0_f32; dim];
                        if input.contains("xyzzynonlexicalcombined") {
                            vec[0] = std::f32::consts::FRAC_1_SQRT_2;
                            vec[3] = std::f32::consts::FRAC_1_SQRT_2;
                        } else if input.contains("xyzzynonlexicaldeleted") {
                            vec[1] = 1.0;
                        } else if input.contains("xyzzynonlexicalsuperseded") {
                            vec[2] = 1.0;
                        } else {
                            vec[4] = 1.0;
                        }
                        let payload = json!({
                            "model": model,
                            "data": [{"embedding": vec}]
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            payload.len(),
                            payload
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            endpoint: format!("http://{addr}/v1/embeddings"),
            stop,
        }
    }
}

impl Drop for DiskAnnMockEmbedder {
    fn drop(&mut self) {
        self.stop.store(true, AtomicOrdering::Relaxed);
    }
}

fn basis_vec(dim: usize, axis: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    v[axis] = 1.0;
    v
}

fn background_vec(dim: usize, rng: &mut TestRng) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    for val in v.iter_mut().skip(4) {
        *val = rng.next_approx_normal();
    }
    normalize_vec(&mut v);
    v
}

#[test]
fn live_memory_store_disk_ann_compact_delta_tombstone_and_http_search() {
    let dim = 32usize;
    let model = "test-disk-ann-embed";
    let embed_mock = DiskAnnMockEmbedder::start(dim);

    let tmp = TempDir::new().expect("tempdir");
    let vault = tmp.path().join("vault");
    let state = tmp.path().join("state");
    fs::create_dir_all(&vault).expect("mkdir vault");
    fs::create_dir_all(&state).expect("mkdir state");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind port");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);

    let cfg = Config {
        vault_root: vault,
        state_root: state.clone(),
        endpoints: vec![embed_mock.endpoint.clone()],
        model: model.to_string(),
        bind: addr,
        ..Config::default()
    };
    index::build(&cfg).expect("build vault index");

    let mut rng = TestRng::new(0xA11D_15C0_2026);
    let (ep_id, compacted_target_id, deleted_victim_id, superseded_victim_id) = {
        let store = MemoryStore::open(&state).expect("open MemoryStore");
        let ep = store
            .add_episode(&NewEpisode {
                layer: "semantic".into(),
                corpus: "disk_ann_e2e".into(),
                title: "Compaction batch".into(),
                content: "Batch of embedded facts for disk ANN integration.".into(),
                source: "test".into(),
            })
            .expect("add episode");

        let mut target_id = 0i64;
        let mut del_id = 0i64;
        let mut sup_id = 0i64;

        for i in 0..150usize {
            let (stmt, vec) = match i {
                7 => (
                    "Obsidian legacy valve retired entry.".to_string(),
                    basis_vec(dim, 1),
                ),
                19 => (
                    "Quartz router port is 8080.".to_string(),
                    basis_vec(dim, 2),
                ),
                42 => (
                    "Cobalt turbine telemetry calibration baseline alpha.".to_string(),
                    basis_vec(dim, 0),
                ),
                _ => (
                    format!("Background telemetry reading number {i} nominal."),
                    background_vec(dim, &mut rng),
                ),
            };
            let f = store
                .add_fact(&NewFact {
                    episode_id: ep.id,
                    statement: stmt,
                    valid_from: Some("2026-01-01T00:00:00Z".into()),
                    ..Default::default()
                })
                .expect("add compacted fact");
            store
                .set_vector("fact", f.id, model, &vec)
                .expect("set fact vector");
            if i == 7 {
                del_id = f.id;
            } else if i == 19 {
                sup_id = f.id;
            } else if i == 42 {
                target_id = f.id;
            }
        }
        (ep.id, target_id, del_id, sup_id)
    };

    thread::spawn(move || {
        let _ = http::serve(cfg);
    });
    let base = format!("http://{addr}");
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .expect("http client");
    for _ in 0..60 {
        if client.get(format!("{base}/health")).send().is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }

    // (a) Compact via HTTP POST /v1/memory/ann/compact -> builds .tseg and records folio_audit.
    let compact_resp: Value = client
        .post(format!("{base}/v1/memory/ann/compact"))
        .json(&json!({"model": model}))
        .send()
        .expect("POST /v1/memory/ann/compact")
        .json()
        .expect("compact json");
    assert_eq!(compact_resp["model"], model);
    assert_eq!(compact_resp["dim"], dim as u64);
    assert!(
        compact_resp["vectors_compacted"].as_u64().unwrap_or(0) >= 150,
        "expected >= 150 vectors compacted, got {compact_resp}"
    );
    assert!(compact_resp["segment_bytes"].as_u64().unwrap_or(0) > 0);
    assert!(compact_resp["vec_gen"].as_i64().unwrap_or(0) > 0);

    let seg_dir = state.join("ann_segments");
    let tseg_files: Vec<PathBuf> = fs::read_dir(&seg_dir)
        .expect("read ann_segments")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("tseg"))
        .collect();
    assert_eq!(tseg_files.len(), 1, "expected 1 compiled .tseg file on disk");

    {
        let store = MemoryStore::open(&state).expect("reopen MemoryStore");
        let audits = store.folio_entries(50).expect("folio_entries");
        assert!(
            audits.iter().any(|a| a.action == "ann_compact"),
            "expected ann_compact entry in folio_audit"
        );
    }

    let layers_before: Value = client
        .get(format!("{base}/v1/memory/layers"))
        .send()
        .expect("GET /v1/memory/layers")
        .json()
        .expect("layers json");
    assert_eq!(layers_before["disk_ann"]["segment_count"], 1);
    assert!(
        layers_before["disk_ann"]["vectors_on_disk"]
            .as_u64()
            .unwrap_or(0)
            >= 150
    );
    assert!(
        layers_before["disk_ann"]["disk_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );

    // (b) Write 10 MORE facts after compaction (delta overlay) and delete + supersede compacted facts.
    let (delta_target_id, superseding_delta_id) = {
        let store = MemoryStore::open(&state).expect("reopen MemoryStore for delta");
        let mut d_target = 0i64;
        let mut s_delta = 0i64;
        for j in 0..10usize {
            let (stmt, vec, sup) = match j {
                0 => (
                    "Crimson delta beacon post compaction vector.".to_string(),
                    basis_vec(dim, 3),
                    None,
                ),
                1 => (
                    "Quartz router port is 9090.".to_string(),
                    basis_vec(dim, 2),
                    Some(superseded_victim_id),
                ),
                _ => (
                    format!("Post-compaction delta observation {j} steady."),
                    background_vec(dim, &mut rng),
                    None,
                ),
            };
            let f = store
                .add_fact(&NewFact {
                    episode_id: ep_id,
                    statement: stmt,
                    valid_from: Some("2026-06-01T00:00:00Z".into()),
                    supersedes_fact_id: sup,
                    ..Default::default()
                })
                .expect("add delta fact");
            store
                .set_vector("fact", f.id, model, &vec)
                .expect("set delta vector");
            if j == 0 {
                d_target = f.id;
            } else if j == 1 {
                s_delta = f.id;
            }
        }
        assert!(
            store
                .delete_fact(deleted_victim_id)
                .expect("delete compacted victim")
        );
        (d_target, s_delta)
    };

    // (c.1) Live HTTP POST /v1/search retrieves BOTH compacted .tseg fact AND post-compaction delta fact.
    let combined_resp: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "xyzzynonlexicalcombined",
            "layer": "semantic",
            "corpus": "disk_ann_e2e",
            "limit": 10
        }))
        .send()
        .expect("POST /v1/search combined")
        .json()
        .expect("combined json");
    let combined_ids: Vec<i64> = combined_resp["memory_records"]
        .as_array()
        .expect("memory_records array")
        .iter()
        .filter(|r| r["record_type"] == "fact")
        .filter_map(|r| r["id"].as_i64())
        .collect();
    assert!(
        combined_ids.contains(&compacted_target_id),
        "expected compacted .tseg fact {compacted_target_id} in hits: {combined_ids:?}"
    );
    assert!(
        combined_ids.contains(&delta_target_id),
        "expected post-compaction delta fact {delta_target_id} in hits: {combined_ids:?}"
    );
    assert_eq!(
        combined_resp["memory_records"][0]["retrieval_mode"],
        "hybrid"
    );

    // (c.2) Live HTTP POST /v1/search excludes the deleted/tombstoned compacted fact.
    let deleted_resp: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "xyzzynonlexicaldeleted",
            "layer": "semantic",
            "corpus": "disk_ann_e2e",
            "limit": 10
        }))
        .send()
        .expect("POST /v1/search deleted")
        .json()
        .expect("deleted json");
    let deleted_ids: Vec<i64> = deleted_resp["memory_records"]
        .as_array()
        .expect("memory_records array")
        .iter()
        .filter(|r| r["record_type"] == "fact")
        .filter_map(|r| r["id"].as_i64())
        .collect();
    assert!(
        !deleted_ids.contains(&deleted_victim_id),
        "tombstoned/deleted compacted fact {deleted_victim_id} must be excluded: {deleted_ids:?}"
    );

    // (c.3) Live HTTP POST /v1/search with as_of excludes superseded compacted fact and returns superseding delta fact.
    let sup_resp: Value = client
        .post(format!("{base}/v1/search"))
        .json(&json!({
            "query": "xyzzynonlexicalsuperseded",
            "layer": "semantic",
            "corpus": "disk_ann_e2e",
            "as_of": "2026-07-01T00:00:00Z",
            "limit": 10
        }))
        .send()
        .expect("POST /v1/search superseded")
        .json()
        .expect("superseded json");
    let sup_ids: Vec<i64> = sup_resp["memory_records"]
        .as_array()
        .expect("memory_records array")
        .iter()
        .filter(|r| r["record_type"] == "fact")
        .filter_map(|r| r["id"].as_i64())
        .collect();
    assert!(
        sup_ids.contains(&superseding_delta_id),
        "expected superseding delta fact {superseding_delta_id} in hits: {sup_ids:?}"
    );
    assert!(
        !sup_ids.contains(&superseded_victim_id),
        "superseded compacted fact {superseded_victim_id} must be excluded: {sup_ids:?}"
    );

    // Verify GET /v1/memory/layers reports active cached RAM footprint > 0 after live search.
    let layers_after: Value = client
        .get(format!("{base}/v1/memory/layers"))
        .send()
        .expect("GET /v1/memory/layers after search")
        .json()
        .expect("layers after json");
    assert!(
        layers_after["disk_ann"]["estimated_ram_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected cached DiskSegmentStore RAM telemetry > 0: {layers_after}"
    );

    // Verify optional sleep compaction replaces old .tseg cleanly.
    let sleep_resp: Value = client
        .post(format!("{base}/v1/memory/sleep"))
        .json(&json!({
            "layer": "semantic",
            "corpus": "disk_ann_e2e",
            "apply": true,
            "compact_disk_ann": true
        }))
        .send()
        .expect("POST /v1/memory/sleep")
        .json()
        .expect("sleep json");
    assert!(
        sleep_resp["disk_ann_compacted"]["vectors_compacted"]
            .as_u64()
            .unwrap_or(0)
            >= 159,
        "expected recompacted count >= 159: {sleep_resp}"
    );
    let tseg_files_after: Vec<PathBuf> = fs::read_dir(&seg_dir)
        .expect("read ann_segments after sleep")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("tseg"))
        .collect();
    assert_eq!(
        tseg_files_after.len(),
        1,
        "superseded old .tseg files must be removed after recompaction"
    );
}

#[test]
fn hardening_clamp_top_k_rescore_k_max_partitions_and_tombstone_budget() {
    let tmp = TempDir::new().expect("tempdir");
    let dim = 32usize;
    let n = 64usize;
    let mut rng = TestRng::new(0xAD15_0002);
    let centers = make_cluster_centers(4, dim, 0xAD15_0003);

    let mut cfg = DiskSegmentBuildConfig::new(dim);
    cfg.num_partitions = Some(4);
    cfg.graph_degree = 4;
    let mut builder = DiskSegmentBuilder::new(cfg).expect("builder");
    let mut v = vec![0.0_f32; dim];
    for i in 0..n {
        sample_clustered_into(&centers[i % centers.len()], 0.1, &mut rng, &mut v);
        builder.push((i + 1) as i64, &v).expect("push");
    }
    let seg_path = tmp.path().join("clamp.tseg");
    builder.finish(&seg_path).expect("finish");

    let seg = DiskSegment::open(&seg_path).expect("open");
    let query = centers[0].clone();

    // ADISK-02: Extreme caller top_k / rescore_k clamped cleanly to <= 4096 without OOM.
    let extreme_params = DiskSearchParams {
        nprobe: usize::MAX,
        beam_width: usize::MAX,
        rescore_k: usize::MAX / 2,
    };
    let (hits, stats) = seg
        .search_with_params(&query, usize::MAX / 2, extreme_params)
        .expect("segment search with extreme params");
    assert!(hits.len() <= MAX_SEARCH_TOP_K);
    assert_eq!(hits.len(), n);
    assert!(stats.disk_reads_exact <= MAX_SEARCH_RESCORE_K);

    let mut store = DiskSegmentStore::new(DEFAULT_MAX_RAM_BYTES);
    store.add_segment(seg).expect("add_segment");
    let store_hits = store
        .search_with_params(&query, usize::MAX / 2, extreme_params)
        .expect("store search with extreme params");
    assert!(store_hits.len() <= MAX_SEARCH_TOP_K);
    assert_eq!(store_hits.len(), n);

    // ADISK-06: Header with num_partitions > MAX_PARTITIONS (2048) rejected on decode.
    let mut bad_hdr = [0u8; TSEG_HEADER_SIZE];
    bad_hdr[0..8].copy_from_slice(TSEG_MAGIC);
    bad_hdr[8..12].copy_from_slice(&TSEG_VERSION.to_le_bytes());
    bad_hdr[12..16].copy_from_slice(&(dim as u32).to_le_bytes());
    bad_hdr[16..24].copy_from_slice(&((MAX_PARTITIONS as u64) + 10).to_le_bytes());
    bad_hdr[24..26].copy_from_slice(&4u16.to_le_bytes());
    bad_hdr[26] = QuantMode::BinaryAsym4 as u8;
    bad_hdr[27] = 0;
    bad_hdr[28..32].copy_from_slice(&0u32.to_le_bytes());
    bad_hdr[32..36].copy_from_slice(&((MAX_PARTITIONS as u32) + 1).to_le_bytes());
    let hdr_err = DiskSegmentHeader::from_bytes(&bad_hdr, 1024 * 1024)
        .expect_err("num_partitions > MAX_PARTITIONS must fail");
    assert!(
        hdr_err.to_string().contains("MAX_PARTITIONS"),
        "unexpected error: {hdr_err}"
    );

    // ADISK-07: Tombstone growth bounded against max_ram_bytes.
    let mut tiny_store = DiskSegmentStore::new(64);
    let mut rejected = false;
    for id in 1..=20i64 {
        if let Err(err) = tiny_store.tombstone(id) {
            assert!(
                err.to_string().contains("max_ram_bytes"),
                "unexpected tombstone error: {err}"
            );
            rejected = true;
            break;
        }
    }
    assert!(rejected, "expected tombstone growth to hit max_ram_bytes");
}

#[cfg(unix)]
#[test]
fn hardening_nonblock_fifo_rejected_without_blocking() {
    use std::process::Command;

    let tmp = TempDir::new().expect("tempdir");
    let seg_dir = tmp.path().join("segs");
    fs::create_dir_all(&seg_dir).expect("mkdir segs");

    // Create a valid segment alongside a rogue FIFO named *.tseg.
    let dim = 16usize;
    let mut cfg = DiskSegmentBuildConfig::new(dim);
    cfg.num_partitions = Some(2);
    cfg.graph_degree = 2;
    let mut builder = DiskSegmentBuilder::new(cfg).expect("builder");
    for i in 1..=8i64 {
        let mut v = vec![0.0_f32; dim];
        v[(i as usize) % dim] = 1.0;
        builder.push(i, &v).expect("push");
    }
    builder
        .finish(seg_dir.join("0002_valid.tseg"))
        .expect("finish valid segment");

    let fifo_path = seg_dir.join("0001_rogue_fifo.tseg");
    let status = Command::new("mkfifo")
        .arg(&fifo_path)
        .status()
        .expect("invoke mkfifo");
    assert!(status.success(), "mkfifo failed");

    // Opening the FIFO directly must fail immediately without blocking.
    let t0 = Instant::now();
    let err = DiskSegment::open(&fifo_path).err().expect("FIFO must be rejected");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "FIFO open blocked unexpectedly: {:?}",
        t0.elapsed()
    );
    assert!(
        err.to_string().contains("not a regular file"),
        "unexpected FIFO error: {err}"
    );

    // open_dir must skip the rogue FIFO cleanly (without blocking) and load the valid segment.
    let t1 = Instant::now();
    let store = DiskSegmentStore::open_dir(&seg_dir, DEFAULT_MAX_RAM_BYTES)
        .expect("open_dir should skip rogue FIFO and load valid segment");
    assert!(
        t1.elapsed() < Duration::from_secs(2),
        "open_dir blocked on FIFO: {:?}",
        t1.elapsed()
    );
    assert_eq!(store.telemetry().segment_count, 1);
    let mut q = vec![0.0_f32; dim];
    q[1] = 1.0;
    let hits = store.search(&q, 3).expect("search after skipping FIFO");
    assert!(!hits.is_empty());
    assert_eq!(hits[0].record_id, 1);
}
