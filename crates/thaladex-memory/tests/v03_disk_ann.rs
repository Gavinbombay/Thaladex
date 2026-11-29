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
use thaladex_memory::{
    ann::{AnnIndex, RECORD_TYPE_FACT},
    ann_disk::{
        DEFAULT_MAX_RAM_BYTES, DiskSearchParams, DiskSegment, DiskSegmentBuildConfig,
        DiskSegmentBuilder, DiskSegmentOpenConfig, DiskSegmentStore, QuantMode, TSEG_FOOTER_SIZE,
        TSEG_HEADER_SIZE,
    },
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
