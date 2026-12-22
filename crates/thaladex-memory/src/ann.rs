//! Pure-Rust, zero-unsafe two-stage quantized ANN vector index.
//!
//! Designed for 384d to 1536d embeddings at 10K to 1M+ records with O(1)
//! incremental inserts/updates/deletes and deterministic metadata filtering:
//!
//! - Stage A: Contiguous 64-bit sign-bit binary quantization scanned with
//!   hardware POPCNT (`u64::count_ones`) and a running-threshold top-M filter.
//! - Stage B: Contiguous symmetric per-vector `i8` quantization rescored with
//!   unrolled integer `i32` dot products and precomputed inverse norms.
//! - Stage C (caller): Exact `f32` cosine rescoring over the returned top
//!   candidates from SQLite.

use anyhow::{Result, anyhow};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    path::{Path, PathBuf},
    sync::{
        Arc, OnceLock, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

/// Composite vector key: `(record_type, record_id)`, e.g. `0 = episode`, `1 = fact`.
pub type AnnKey = (u8, i64);

/// Record type tag for episodes in [`AnnKey`].
pub const RECORD_TYPE_EPISODE: u8 = 0;

/// Record type tag for facts in [`AnnKey`].
pub const RECORD_TYPE_FACT: u8 = 1;

/// Maximum number of database indexes kept warm simultaneously in [`AnnRegistry`].
pub const MAX_CACHED_DBS: usize = 16;
pub const MAX_ANN_VECTORS: usize = 1_000_000;

/// Max dimension where `dim * 127 * 127` is guaranteed to fit in `i32` without overflow.
const I32_SAFE_MAX_DIM: usize = 65_536;

/// Pack sign bits (`x >= 0.0`) of an `f32` slice into `ceil(len / 64)` `u64` words.
///
/// Unused trailing bits in the final word are always zero so XOR + POPCNT
/// computes exact Hamming distance over `0..vec.len()`.
pub fn quantize_binary(vec: &[f32]) -> Vec<u64> {
    let words = vec.len().div_ceil(64);
    let mut out = vec![0u64; words];
    quantize_binary_into(vec, &mut out);
    out
}

#[inline]
pub(crate) fn quantize_binary_into(vec: &[f32], out: &mut [u64]) {
    for (word_idx, chunk) in vec.chunks(64).enumerate() {
        let mut word = 0u64;
        for (bit_idx, &x) in chunk.iter().enumerate() {
            if x >= 0.0 {
                word |= 1u64 << bit_idx;
            }
        }
        out[word_idx] = word;
    }
}

/// Binary-quantize a little-endian `f32` BLOB directly without an intermediate
/// `Vec<f32>` allocation.
///
/// Returns `None` if `dim == 0`, `blob.len() != dim * 4`, or any value is non-finite.
pub fn quantize_binary_le_bytes(blob: &[u8], dim: usize) -> Option<Vec<u64>> {
    if dim == 0 || blob.len() != dim.saturating_mul(4) {
        return None;
    }
    let words = dim.div_ceil(64);
    let mut out = vec![0u64; words];
    let (chunks, remainder) = blob.as_chunks::<4>();
    if !remainder.is_empty() {
        return None;
    }
    for (word_idx, group) in chunks.chunks(64).enumerate() {
        let mut word = 0u64;
        for (bit_idx, bytes) in group.iter().enumerate() {
            let x = f32::from_le_bytes(*bytes);
            if !x.is_finite() {
                return None;
            }
            if x >= 0.0 {
                word |= 1u64 << bit_idx;
            }
        }
        out[word_idx] = word;
    }
    Some(out)
}

/// Compute Hamming distance between two packed binary vectors via `u64::count_ones`.
#[inline]
pub fn hamming_distance(a: &[u64], b: &[u64]) -> u32 {
    let mut dist = 0u32;
    for (&wa, &wb) in a.iter().zip(b.iter()) {
        dist += (wa ^ wb).count_ones();
    }
    dist
}

/// Symmetric per-vector `i8` quantization using `scale = max_abs / 127.0`.
///
/// Returns `(quantized, scale)` where `vec[i] ~= quantized[i] as f32 * scale`.
/// Non-finite or all-zero inputs return zeros with `scale == 0.0`.
pub fn quantize_int8(vec: &[f32]) -> (Vec<i8>, f32) {
    if vec.is_empty() {
        return (Vec::new(), 0.0);
    }
    let mut max_abs = 0.0_f32;
    for &x in vec {
        if !x.is_finite() {
            return (vec![0i8; vec.len()], 0.0);
        }
        let ax = x.abs();
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return (vec![0i8; vec.len()], 0.0);
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    let mut out = vec![0i8; vec.len()];
    for (dst, &x) in out.iter_mut().zip(vec.iter()) {
        *dst = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
    }
    (out, scale)
}

/// Symmetric per-vector `i8` quantization straight from little-endian `f32` bytes.
///
/// Returns `None` if `dim == 0`, `blob.len() != dim * 4`, or any value is non-finite.
pub fn quantize_int8_le_bytes(blob: &[u8], dim: usize) -> Option<(Vec<i8>, f32)> {
    if dim == 0 || blob.len() != dim.saturating_mul(4) {
        return None;
    }
    let (chunks, remainder) = blob.as_chunks::<4>();
    if !remainder.is_empty() {
        return None;
    }
    let mut max_abs = 0.0_f32;
    for bytes in chunks {
        let x = f32::from_le_bytes(*bytes);
        if !x.is_finite() {
            return None;
        }
        let ax = x.abs();
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return Some((vec![0i8; dim], 0.0));
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    let mut out = vec![0i8; dim];
    for (dst, bytes) in out.iter_mut().zip(chunks.iter()) {
        let x = f32::from_le_bytes(*bytes);
        *dst = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
    }
    Some((out, scale))
}

/// Compute the L2 norm of an `i8`-quantized vector for use with [`cosine_int8_query`].
#[inline]
pub fn int8_l2_norm(v: &[i8]) -> f32 {
    if v.len() <= I32_SAFE_MAX_DIM {
        let mut sq = 0i32;
        for &x in v {
            let xi = i32::from(x);
            sq += xi * xi;
        }
        (sq as f32).sqrt()
    } else {
        let mut sq = 0i64;
        for &x in v {
            let xi = i64::from(x);
            sq += xi * xi;
        }
        (sq as f64).sqrt() as f32
    }
}

/// Approximate cosine similarity between a quantized query (`q_i8`, `q_norm = int8_l2_norm(q_i8)`)
/// and a quantized candidate vector `v_i8` using integer dot products.
#[inline]
pub fn cosine_int8_query(q_i8: &[i8], q_norm: f32, v_i8: &[i8]) -> f32 {
    if q_i8.is_empty() || q_i8.len() != v_i8.len() || q_norm <= 0.0 || !q_norm.is_finite() {
        return 0.0;
    }
    if q_i8.len() <= I32_SAFE_MAX_DIM {
        let mut dot0 = 0i32;
        let mut dot1 = 0i32;
        let mut dot2 = 0i32;
        let mut dot3 = 0i32;
        let mut vsq0 = 0i32;
        let mut vsq1 = 0i32;
        let mut vsq2 = 0i32;
        let mut vsq3 = 0i32;

        let (q_chunks, q_rem) = q_i8.as_chunks::<4>();
        let (v_chunks, v_rem) = v_i8.as_chunks::<4>();
        for (qc, vc) in q_chunks.iter().zip(v_chunks.iter()) {
            let v0 = i32::from(vc[0]);
            let v1 = i32::from(vc[1]);
            let v2 = i32::from(vc[2]);
            let v3 = i32::from(vc[3]);
            dot0 += i32::from(qc[0]) * v0;
            dot1 += i32::from(qc[1]) * v1;
            dot2 += i32::from(qc[2]) * v2;
            dot3 += i32::from(qc[3]) * v3;
            vsq0 += v0 * v0;
            vsq1 += v1 * v1;
            vsq2 += v2 * v2;
            vsq3 += v3 * v3;
        }
        let mut dot = dot0 + dot1 + dot2 + dot3;
        let mut vsq = vsq0 + vsq1 + vsq2 + vsq3;
        for (&q, &v) in q_rem.iter().zip(v_rem.iter()) {
            let vi = i32::from(v);
            dot += i32::from(q) * vi;
            vsq += vi * vi;
        }
        if vsq <= 0 {
            return 0.0;
        }
        ((dot as f32) / (q_norm * (vsq as f32).sqrt())).clamp(-1.0, 1.0)
    } else {
        let mut dot = 0i64;
        let mut vsq = 0i64;
        for (&q, &v) in q_i8.iter().zip(v_i8.iter()) {
            let vi = i64::from(v);
            dot += i64::from(q) * vi;
            vsq += vi * vi;
        }
        if vsq <= 0 {
            return 0.0;
        }
        ((dot as f64) / (f64::from(q_norm) * (vsq as f64).sqrt())).clamp(-1.0, 1.0) as f32
    }
}

/// Fast 8-way unrolled integer dot product for Stage B rescoring where
/// candidate norms are already precomputed in `AnnIndex`.
/// Encode a vector into a packed `[inv_norm: f32_le, i8_codes...]` record in-place.
/// Shared by disk-backed `BinarySymI8` segments so symmetric `i8` quantization logic
/// lives in one place.
pub(crate) fn quantize_sym_i8_packed_into(vec: &[f32], out: &mut [u8]) {
    debug_assert_eq!(out.len(), 4 + vec.len());
    let mut max_abs = 0.0_f32;
    for &x in vec {
        let ax = x.abs();
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        out.fill(0);
        return;
    }
    let inv_scale = 127.0 / max_abs;
    let mut sq_sum = 0i64;
    let dst = &mut out[4..];
    for (slot, &x) in dst.iter_mut().zip(vec.iter()) {
        let q = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
        *slot = q as u8;
        let qi = i64::from(q);
        sq_sum += qi * qi;
    }
    let inv_norm = if sq_sum > 0 {
        1.0 / (sq_sum as f64).sqrt() as f32
    } else {
        0.0
    };
    out[0..4].copy_from_slice(&inv_norm.to_le_bytes());
}

/// 8-way unrolled integer dot product for `i8` slices with `len <= I32_SAFE_MAX_DIM`.
#[inline]
pub(crate) fn dot_i8_i32(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    let mut s4 = 0i32;
    let mut s5 = 0i32;
    let mut s6 = 0i32;
    let mut s7 = 0i32;

    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        s0 += i32::from(x[0]) * i32::from(y[0]);
        s1 += i32::from(x[1]) * i32::from(y[1]);
        s2 += i32::from(x[2]) * i32::from(y[2]);
        s3 += i32::from(x[3]) * i32::from(y[3]);
        s4 += i32::from(x[4]) * i32::from(y[4]);
        s5 += i32::from(x[5]) * i32::from(y[5]);
        s6 += i32::from(x[6]) * i32::from(y[6]);
        s7 += i32::from(x[7]) * i32::from(y[7]);
    }
    let mut total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&x, &y) in ar.iter().zip(br.iter()) {
        total += i32::from(x) * i32::from(y);
    }
    total
}

#[inline]
fn dot_i8_fast(a: &[i8], b: &[i8]) -> f32 {
    if a.len() <= I32_SAFE_MAX_DIM {
        dot_i8_i32(a, b) as f32
    } else {
        let mut total = 0i64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            total += i64::from(x) * i64::from(y);
        }
        total as f32
    }
}

/// Flat-packed two-stage quantized ANN index (Binary POPCNT -> Int8 Cosine).
#[derive(Debug, Clone)]
pub struct AnnIndex {
    dim: usize,
    words_per_vec: usize,
    model: String,
    generation: u64,
    keys: Vec<AnnKey>,
    key_to_slot: HashMap<AnnKey, usize>,
    binary_words: Vec<u64>,
    int8_vecs: Vec<i8>,
    int8_inv_norms: Vec<f32>,
}

impl AnnIndex {
    /// Create a new empty index for vectors of dimension `dim` and embedding `model`.
    pub fn new(dim: usize, model: String) -> Self {
        Self {
            dim,
            words_per_vec: dim.div_ceil(64),
            model,
            generation: 0,
            keys: Vec::new(),
            key_to_slot: HashMap::new(),
            binary_words: Vec::new(),
            int8_vecs: Vec::new(),
            int8_inv_norms: Vec::new(),
        }
    }

    /// Embedding vector dimension for this index.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Embedding model identifier for this index.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Monotonic mutation generation counter.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Number of indexed vectors.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns `true` if no vectors are stored.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Returns `true` if `key` is present in the index.
    pub fn contains(&self, key: AnnKey) -> bool {
        self.key_to_slot.contains_key(&key)
    }

    /// Pre-allocate contiguous storage for `additional` vectors.
    pub fn reserve(&mut self, additional: usize) {
        self.keys.reserve(additional);
        self.key_to_slot.reserve(additional);
        self.binary_words
            .reserve(additional.saturating_mul(self.words_per_vec));
        self.int8_vecs.reserve(additional.saturating_mul(self.dim));
        self.int8_inv_norms.reserve(additional);
    }

    /// Insert or update a vector in O(1) time without duplicating keys.
    ///
    /// Ignores vectors whose length does not match `self.dim`, contain non-finite
    /// values (`NaN`/`Inf`), or have zero norm.
    pub fn upsert(&mut self, key: AnnKey, vec: &[f32]) {
        if self.dim == 0 || vec.len() != self.dim {
            return;
        }
        let mut max_abs = 0.0_f32;
        for &x in vec {
            if !x.is_finite() {
                return;
            }
            let ax = x.abs();
            if ax > max_abs {
                max_abs = ax;
            }
        }
        if max_abs == 0.0 {
            return;
        }

        let inv_scale = 127.0 / max_abs;
        let Some(slot) = self.prepare_slot(key) else { return; };
        let bin_start = slot * self.words_per_vec;
        let bin_dst = &mut self.binary_words[bin_start..bin_start + self.words_per_vec];
        quantize_binary_into(vec, bin_dst);

        let i8_start = slot * self.dim;
        let i8_dst = &mut self.int8_vecs[i8_start..i8_start + self.dim];
        let mut sq_sum = 0i64;
        for (dst, &x) in i8_dst.iter_mut().zip(vec.iter()) {
            let q = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
            *dst = q;
            let qi = i64::from(q);
            sq_sum += qi * qi;
        }
        self.int8_inv_norms[slot] = if sq_sum > 0 {
            1.0 / (sq_sum as f64).sqrt() as f32
        } else {
            0.0
        };
        self.generation = self.generation.wrapping_add(1);
    }

    /// Insert or update a vector straight from SQLite little-endian `f32` bytes.
    ///
    /// Returns `true` if inserted/updated, or `false` on dimension mismatch,
    /// non-finite values, or zero-norm vectors.
    pub fn upsert_le_bytes(&mut self, key: AnnKey, blob: &[u8]) -> bool {
        if self.dim == 0 || blob.len() != self.dim.saturating_mul(4) {
            return false;
        }
        let (chunks, remainder) = blob.as_chunks::<4>();
        if !remainder.is_empty() {
            return false;
        }
        let mut max_abs = 0.0_f32;
        for bytes in chunks {
            let x = f32::from_le_bytes(*bytes);
            if !x.is_finite() {
                return false;
            }
            let ax = x.abs();
            if ax > max_abs {
                max_abs = ax;
            }
        }
        if max_abs == 0.0 {
            return false;
        }

        let inv_scale = 127.0 / max_abs;
        let Some(slot) = self.prepare_slot(key) else { return false; };
        let bin_start = slot * self.words_per_vec;
        let bin_dst = &mut self.binary_words[bin_start..bin_start + self.words_per_vec];
        let i8_start = slot * self.dim;
        let i8_dst = &mut self.int8_vecs[i8_start..i8_start + self.dim];

        let mut sq_sum = 0i64;
        for (word_idx, group) in chunks.chunks(64).enumerate() {
            let mut word = 0u64;
            let base = word_idx * 64;
            for (bit_idx, bytes) in group.iter().enumerate() {
                let x = f32::from_le_bytes(*bytes);
                if x >= 0.0 {
                    word |= 1u64 << bit_idx;
                }
                let q = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
                i8_dst[base + bit_idx] = q;
                let qi = i64::from(q);
                sq_sum += qi * qi;
            }
            bin_dst[word_idx] = word;
        }
        self.int8_inv_norms[slot] = if sq_sum > 0 {
            1.0 / (sq_sum as f64).sqrt() as f32
        } else {
            0.0
        };
        self.generation = self.generation.wrapping_add(1);
        true
    }

    /// Remove `key` in O(1) time via swap-remove while keeping packed arrays contiguous.
    pub fn remove(&mut self, key: AnnKey) {
        let Some(slot) = self.key_to_slot.remove(&key) else {
            return;
        };
        let last = self.keys.len() - 1;
        if slot != last {
            let moved_key = self.keys[last];
            self.keys[slot] = moved_key;
            self.key_to_slot.insert(moved_key, slot);
            self.int8_inv_norms[slot] = self.int8_inv_norms[last];

            let w = self.words_per_vec;
            let src_bin = last * w;
            let dst_bin = slot * w;
            self.binary_words.copy_within(src_bin..src_bin + w, dst_bin);

            let d = self.dim;
            let src_i8 = last * d;
            let dst_i8 = slot * d;
            self.int8_vecs.copy_within(src_i8..src_i8 + d, dst_i8);
        }
        self.keys.pop();
        self.int8_inv_norms.pop();
        self.binary_words.truncate(last * self.words_per_vec);
        self.int8_vecs.truncate(last * self.dim);
        self.generation = self.generation.wrapping_add(1);
    }

    /// Returns `true` iff this index stores vectors from the exact `(model, dim)` space.
    pub fn is_compatible_space(&self, model: &str, dim: usize) -> bool {
        let m = model.trim();
        !m.is_empty() && self.dim == dim && self.model == m
    }

    /// Model-checked two-stage ANN search. Rejects cross-model or mismatched-dimension queries.
    pub fn search_candidates_for_space(
        &self,
        model: &str,
        query: &[f32],
        top_k: usize,
        oversample: usize,
    ) -> anyhow::Result<Vec<(AnnKey, f32)>> {
        anyhow::ensure!(
            self.is_compatible_space(model, query.len()),
            "RAM ANN vector space mismatch: index=({}, {}), query=({}, {})",
            self.model,
            self.dim,
            model.trim(),
            query.len()
        );
        Ok(self.search_candidates(query, top_k, oversample))
    }

    /// Two-stage ANN search returning up to `max(top_k, oversample)` `(AnnKey, approx_cosine)`
    /// candidates sorted descending by Stage B Int8 cosine similarity.
    pub fn search_candidates(
        &self,
        query: &[f32],
        top_k: usize,
        oversample: usize,
    ) -> Vec<(AnnKey, f32)> {
        self.search_candidates_filtered(query, top_k, oversample, |_| true)
    }

    /// Filtered two-stage ANN search. Only keys where `filter(key)` returns `true`
    /// are admitted to Stage A and Stage B, preventing empty results under selective
    /// metadata filters (`layer`, `corpus`, `as_of`, record type).
    pub fn search_candidates_filtered<F>(
        &self,
        query: &[f32],
        top_k: usize,
        oversample: usize,
        filter: F,
    ) -> Vec<(AnnKey, f32)>
    where
        F: Fn(AnnKey) -> bool,
    {
        let return_k = top_k.max(oversample).min(self.keys.len());
        if return_k == 0 || self.dim == 0 || query.len() != self.dim {
            return Vec::new();
        }
        if !query.iter().all(|x| x.is_finite()) {
            return Vec::new();
        }

        let (q_i8, scale) = quantize_int8(query);
        if scale == 0.0 {
            return Vec::new();
        }
        let q_norm = int8_l2_norm(&q_i8);
        if q_norm <= 0.0 || !q_norm.is_finite() {
            return Vec::new();
        }
        let q_inv_norm = 1.0 / q_norm;

        // Stage A coarse pool size: at least 24x return_k (clamped 1536..=4096) and >= 2x return_k.
        let coarse_k = return_k
            .saturating_mul(24)
            .clamp(1536, 4096)
            .max(return_k.saturating_mul(2))
            .min(self.keys.len());

        // For small indexes, skip binary filtering and score all passing vectors with Int8 directly.
        if self.keys.len() <= coarse_k {
            let mut scored = Vec::with_capacity(self.keys.len().min(return_k * 2 + 16));
            let d = self.dim;
            for (slot, &key) in self.keys.iter().enumerate() {
                if !filter(key) {
                    continue;
                }
                let inv_norm = self.int8_inv_norms[slot];
                if inv_norm == 0.0 {
                    continue;
                }
                let vec_slice = &self.int8_vecs[slot * d..(slot + 1) * d];
                let score =
                    (dot_i8_fast(&q_i8, vec_slice) * q_inv_norm * inv_norm).clamp(-1.0, 1.0);
                scored.push((key, score));
            }
            return select_top_scored(scored, return_k);
        }

        // Stage A: Flat-packed Asymmetric Query-Weighted Binary POPCNT scan.
        let q_asym = AsymmetricBinaryQuery::from_slice(query);
        let coarse_slots = self.stage_a_asymmetric_hamming(&q_asym, coarse_k, filter);

        // Stage B: Contiguous Int8 dot-product rescore of Stage A candidates.
        let d = self.dim;
        let mut scored = Vec::with_capacity(coarse_slots.len());
        for slot in coarse_slots {
            let inv_norm = self.int8_inv_norms[slot];
            if inv_norm == 0.0 {
                continue;
            }
            let vec_slice = &self.int8_vecs[slot * d..(slot + 1) * d];
            let score = (dot_i8_fast(&q_i8, vec_slice) * q_inv_norm * inv_norm).clamp(-1.0, 1.0);
            scored.push((self.keys[slot], score));
        }

        select_top_scored(scored, return_k)
    }

    /// Estimate total in-memory footprint in bytes owned by this index.
    pub fn memory_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>();
        let model_bytes = self.model.capacity();
        let keys_bytes = self.keys.capacity() * std::mem::size_of::<AnnKey>();
        let bin_bytes = self.binary_words.capacity() * std::mem::size_of::<u64>();
        let i8_bytes = self.int8_vecs.capacity() * std::mem::size_of::<i8>();
        let norm_bytes = self.int8_inv_norms.capacity() * std::mem::size_of::<f32>();
        let map_entry_est = std::mem::size_of::<AnnKey>() + std::mem::size_of::<usize>() + 1;
        let map_bytes = self.key_to_slot.capacity() * map_entry_est;
        base + model_bytes + keys_bytes + bin_bytes + i8_bytes + norm_bytes + map_bytes
    }

    #[inline]
    fn prepare_slot(&mut self, key: AnnKey) -> Option<usize> {
        if let Some(&slot) = self.key_to_slot.get(&key) {
            return Some(slot);
        }
        if self.keys.len() >= MAX_ANN_VECTORS {
            return None;
        }
        let slot = self.keys.len();
        self.keys.push(key);
        self.key_to_slot.insert(key, slot);
        self.binary_words
            .resize(self.binary_words.len() + self.words_per_vec, 0);
        self.int8_vecs.resize(self.int8_vecs.len() + self.dim, 0);
        self.int8_inv_norms.push(0.0);
        Some(slot)
    }

    fn stage_a_asymmetric_hamming<F>(
        &self,
        q: &AsymmetricBinaryQuery,
        coarse_k: usize,
        filter: F,
    ) -> Vec<usize>
    where
        F: Fn(AnnKey) -> bool,
    {
        let mut heap: BinaryHeap<(u32, usize)> = BinaryHeap::with_capacity(coarse_k + 1);
        let mut threshold = u32::MAX;
        let w = self.words_per_vec;

        // Specialized unrolled loops for common embedding dimensions (384d, 768d, 1024d, 1536d).
        match w {
            6 => {
                let qs = [
                    q.sign[0], q.sign[1], q.sign[2], q.sign[3], q.sign[4], q.sign[5],
                ];
                let b0 = [q.b0[0], q.b0[1], q.b0[2], q.b0[3], q.b0[4], q.b0[5]];
                let b1 = [q.b1[0], q.b1[1], q.b1[2], q.b1[3], q.b1[4], q.b1[5]];
                let (chunks, _) = self.binary_words.as_chunks::<6>();
                for (slot, (chunk, &key)) in chunks.iter().zip(self.keys.iter()).enumerate() {
                    if !filter(key) {
                        continue;
                    }
                    let dist = csa_weighted_dist_6(chunk, &qs, &b0, &b1);
                    if dist < threshold {
                        push_coarse(&mut heap, &mut threshold, coarse_k, dist, slot);
                    }
                }
            }
            12 => {
                let (chunks, _) = self.binary_words.as_chunks::<12>();
                for (slot, (chunk, &key)) in chunks.iter().zip(self.keys.iter()).enumerate() {
                    if !filter(key) {
                        continue;
                    }
                    let mut s0 = 0u32;
                    let mut s1 = 0u32;
                    for (i, &cw) in chunk.iter().enumerate() {
                        let d = q.sign[i] ^ cw;
                        s0 += (d & q.b0[i]).count_ones();
                        s1 += (d & q.b1[i]).count_ones();
                    }
                    let dist = s0 + (s1 << 1);
                    if dist < threshold {
                        push_coarse(&mut heap, &mut threshold, coarse_k, dist, slot);
                    }
                }
            }
            16 => {
                let (chunks, _) = self.binary_words.as_chunks::<16>();
                for (slot, (chunk, &key)) in chunks.iter().zip(self.keys.iter()).enumerate() {
                    if !filter(key) {
                        continue;
                    }
                    let mut s0 = 0u32;
                    let mut s1 = 0u32;
                    for (i, &cw) in chunk.iter().enumerate() {
                        let d = q.sign[i] ^ cw;
                        s0 += (d & q.b0[i]).count_ones();
                        s1 += (d & q.b1[i]).count_ones();
                    }
                    let dist = s0 + (s1 << 1);
                    if dist < threshold {
                        push_coarse(&mut heap, &mut threshold, coarse_k, dist, slot);
                    }
                }
            }
            24 => {
                let (chunks, _) = self.binary_words.as_chunks::<24>();
                for (slot, (chunk, &key)) in chunks.iter().zip(self.keys.iter()).enumerate() {
                    if !filter(key) {
                        continue;
                    }
                    let mut s0 = 0u32;
                    let mut s1 = 0u32;
                    for (i, &cw) in chunk.iter().enumerate() {
                        let d = q.sign[i] ^ cw;
                        s0 += (d & q.b0[i]).count_ones();
                        s1 += (d & q.b1[i]).count_ones();
                    }
                    let dist = s0 + (s1 << 1);
                    if dist < threshold {
                        push_coarse(&mut heap, &mut threshold, coarse_k, dist, slot);
                    }
                }
            }
            _ => {
                for (slot, (chunk, &key)) in self
                    .binary_words
                    .chunks_exact(w)
                    .zip(self.keys.iter())
                    .enumerate()
                {
                    if !filter(key) {
                        continue;
                    }
                    let mut s0 = 0u32;
                    let mut s1 = 0u32;
                    for (i, &cw) in chunk.iter().enumerate() {
                        let d = q.sign[i] ^ cw;
                        s0 += (d & q.b0[i]).count_ones();
                        s1 += (d & q.b1[i]).count_ones();
                    }
                    let dist = s0 + (s1 << 1);
                    if dist < threshold {
                        push_coarse(&mut heap, &mut threshold, coarse_k, dist, slot);
                    }
                }
            }
        }

        heap.into_iter().map(|(_dist, slot)| slot).collect()
    }
}

/// Carry-Save Adder (full adder) over 64-bit bit-parallel lanes:
/// `popcnt(a) + popcnt(b) + popcnt(c) == popcnt(ones) + 2 * popcnt(twos)`.
#[inline(always)]
fn csa(a: u64, b: u64, c: u64) -> (u64, u64) {
    let u = a ^ b;
    let ones = u ^ c;
    let twos = (a & b) | (u & c);
    (ones, twos)
}

/// Exact 2-bit asymmetric weighted Hamming distance over 6 `u64` words (384d)
/// reduced via Carry-Save Adders from 12 popcounts down to 6.
#[inline(always)]
fn csa_weighted_dist_6(chunk: &[u64; 6], qs: &[u64; 6], b0: &[u64; 6], b1: &[u64; 6]) -> u32 {
    let d0 = qs[0] ^ chunk[0];
    let d1 = qs[1] ^ chunk[1];
    let d2 = qs[2] ^ chunk[2];
    let d3 = qs[3] ^ chunk[3];
    let d4 = qs[4] ^ chunk[4];
    let d5 = qs[5] ^ chunk[5];

    let x0 = d0 & b0[0];
    let x1 = d1 & b0[1];
    let x2 = d2 & b0[2];
    let x3 = d3 & b0[3];
    let x4 = d4 & b0[4];
    let x5 = d5 & b0[5];

    let y0 = d0 & b1[0];
    let y1 = d1 & b1[1];
    let y2 = d2 & b1[2];
    let y3 = d3 & b1[3];
    let y4 = d4 & b1[4];
    let y5 = d5 & b1[5];

    let (o1, t1) = csa(x0, x1, x2);
    let (o2, t2) = csa(x3, x4, x5);

    let (a1, f1) = csa(t1, t2, y0);
    let (a2, f2) = csa(y1, y2, y3);
    let (a3, f3) = csa(a1, a2, y4);
    let (q1, e1) = csa(f1, f2, f3);

    (o1.count_ones() + o2.count_ones())
        + ((a3.count_ones() + y5.count_ones()) << 1)
        + (q1.count_ones() << 2)
        + (e1.count_ones() << 3)
}

/// 2-bit magnitude-weighted asymmetric query bitplanes for Stage A POPCNT.
///
/// Approximates `sum(|q_i| * [sign(q_i) != sign(v_i)])` with 4 magnitude levels
/// (`0..=3`) using zero extra storage in `AnnIndex`, raising Stage A binary
/// signal-to-noise ratio by ~2.3x over unweighted Hamming distance.
struct AsymmetricBinaryQuery {
    sign: Vec<u64>,
    b0: Vec<u64>,
    b1: Vec<u64>,
}

impl AsymmetricBinaryQuery {
    fn from_slice(query: &[f32]) -> Self {
        let words = query.len().div_ceil(64);
        let mut sign = vec![0u64; words];
        let mut b0 = vec![0u64; words];
        let mut b1 = vec![0u64; words];

        let mut sq_sum = 0.0_f64;
        let mut max_abs = 0.0_f32;
        for &x in query {
            sq_sum += f64::from(x) * f64::from(x);
            let ax = x.abs();
            if ax > max_abs {
                max_abs = ax;
            }
        }
        let rms = (sq_sum / query.len().max(1) as f64).sqrt() as f32;
        let clip = (2.3 * rms).min(max_abs).max(f32::MIN_POSITIVE);
        let inv_clip = 3.0 / clip;

        for (word_idx, chunk) in query.chunks(64).enumerate() {
            let mut ws = 0u64;
            let mut w0 = 0u64;
            let mut w1 = 0u64;
            for (bit_idx, &x) in chunk.iter().enumerate() {
                let mask = 1u64 << bit_idx;
                if x >= 0.0 {
                    ws |= mask;
                }
                let q = (x.abs() * inv_clip).round().clamp(0.0, 3.0) as u8;
                if (q & 1) != 0 {
                    w0 |= mask;
                }
                if (q & 2) != 0 {
                    w1 |= mask;
                }
            }
            sign[word_idx] = ws;
            b0[word_idx] = w0;
            b1[word_idx] = w1;
        }

        Self { sign, b0, b1 }
    }
}

#[cold]
#[inline(never)]
fn push_coarse(
    heap: &mut BinaryHeap<(u32, usize)>,
    threshold: &mut u32,
    coarse_k: usize,
    dist: u32,
    slot: usize,
) {
    if heap.len() < coarse_k {
        heap.push((dist, slot));
        if heap.len() == coarse_k
            && let Some(&(worst, _)) = heap.peek()
        {
            *threshold = worst;
        }
    } else if dist < *threshold {
        heap.pop();
        heap.push((dist, slot));
        if let Some(&(worst, _)) = heap.peek() {
            *threshold = worst;
        }
    }
}

fn select_top_scored(mut scored: Vec<(AnnKey, f32)>, return_k: usize) -> Vec<(AnnKey, f32)> {
    let cmp = |a: &(AnnKey, f32), b: &(AnnKey, f32)| {
        b.1.total_cmp(&a.1)
            .then_with(|| Reverse(b.0).cmp(&Reverse(a.0)))
    };
    if scored.len() > return_k {
        scored.select_nth_unstable_by(return_k, cmp);
        scored.truncate(return_k);
    }
    scored.sort_unstable_by(cmp);
    scored
}

struct RegistryEntry {
    dim: usize,
    model: String,
    fingerprint: (i64, i64, i64),
    last_access: AtomicU64,
    index: Arc<RwLock<AnnIndex>>,
}

struct RegistryState {
    clock: AtomicU64,
    entries: RwLock<HashMap<PathBuf, RegistryEntry>>,
}

impl RegistryState {
    fn new() -> Self {
        Self {
            clock: AtomicU64::new(1),
            entries: RwLock::new(HashMap::new()),
        }
    }

    #[inline]
    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }
}

static REGISTRY: OnceLock<RegistryState> = OnceLock::new();

fn registry_state() -> &'static RegistryState {
    REGISTRY.get_or_init(RegistryState::new)
}

fn normalize_db_key(db_path: &Path) -> PathBuf {
    std::fs::canonicalize(db_path).unwrap_or_else(|_| db_path.to_path_buf())
}

/// Process-wide bounded cache of per-database [`AnnIndex`] instances.
///
/// Keyed by canonical database path (bounded to [`MAX_CACHED_DBS`] with LRU
/// eviction). Entries track `(dim, model, fingerprint)` where `fingerprint` is
/// `(data_version, row_count, max_rowid)` so external writes automatically
/// invalidate and rebuild the warm index.
pub struct AnnRegistry;

impl AnnRegistry {
    /// Return the warm cached [`AnnIndex`] if `(dim, model, fingerprint)` match,
    /// otherwise invoke `loader` outside the registry lock to build and cache it.
    pub fn get_or_load<F>(
        db_path: &Path,
        dim: usize,
        model: &str,
        fingerprint: (i64, i64, i64),
        loader: F,
    ) -> Result<Arc<RwLock<AnnIndex>>>
    where
        F: FnOnce(&mut AnnIndex) -> Result<()>,
    {
        let state = registry_state();
        let key = normalize_db_key(db_path);

        // Fast path: read-locked lookup with atomic LRU touch.
        {
            let guard = state
                .entries
                .read()
                .map_err(|_| anyhow!("ann registry read lock poisoned"))?;
            if let Some(entry) = guard.get(&key)
                && entry.dim == dim
                && entry.model == model
                && entry.fingerprint == fingerprint
            {
                entry.last_access.store(state.tick(), Ordering::Relaxed);
                return Ok(Arc::clone(&entry.index));
            }
        }

        // Slow path: populate outside the global registry lock.
        let mut fresh = AnnIndex::new(dim, model.to_string());
        loader(&mut fresh)?;
        let arc = Arc::new(RwLock::new(fresh));

        let mut guard = state
            .entries
            .write()
            .map_err(|_| anyhow!("ann registry write lock poisoned"))?;

        // Re-check in case another thread raced and loaded the exact same snapshot.
        if let Some(entry) = guard.get(&key)
            && entry.dim == dim
            && entry.model == model
            && entry.fingerprint == fingerprint
        {
            entry.last_access.store(state.tick(), Ordering::Relaxed);
            return Ok(Arc::clone(&entry.index));
        }

        if !guard.contains_key(&key) && guard.len() >= MAX_CACHED_DBS {
            let lru_key = guard
                .iter()
                .min_by_key(|(_, entry)| entry.last_access.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone());
            if let Some(evict) = lru_key {
                guard.remove(&evict);
            }
        }

        guard.insert(
            key,
            RegistryEntry {
                dim,
                model: model.to_string(),
                fingerprint,
                last_access: AtomicU64::new(state.tick()),
                index: Arc::clone(&arc),
            },
        );
        Ok(arc)
    }

    /// Incrementally upsert a vector into an already-loaded cached index when
    /// `db_path`, `dim`, and `model` match.
    pub fn upsert_if_loaded(
        db_path: &Path,
        dim: usize,
        model: &str,
        key: AnnKey,
        vec: &[f32],
    ) {
        let state = registry_state();
        let db_key = normalize_db_key(db_path);
        let index = {
            let Ok(guard) = state.entries.read() else {
                return;
            };
            let Some(entry) = guard.get(&db_key) else {
                return;
            };
            if entry.dim != dim || entry.model != model {
                return;
            }
            entry.last_access.store(state.tick(), Ordering::Relaxed);
            Arc::clone(&entry.index)
        };
        let exceeded = if let Ok(mut idx) = index.write() {
            if !idx.contains(key) && idx.len() >= MAX_ANN_VECTORS {
                true
            } else {
                idx.upsert(key, vec);
                false
            }
        } else {
            false
        };
        if exceeded {
            Self::invalidate(db_path);
        }
    }

    /// Incrementally remove a vector from an already-loaded cached index when
    /// `db_path`, `dim`, and `model` match.
    pub fn remove_if_loaded(db_path: &Path, dim: usize, model: &str, key: AnnKey) {
        let state = registry_state();
        let db_key = normalize_db_key(db_path);
        let index = {
            let Ok(guard) = state.entries.read() else {
                return;
            };
            let Some(entry) = guard.get(&db_key) else {
                return;
            };
            if entry.dim != dim || entry.model != model {
                return;
            }
            entry.last_access.store(state.tick(), Ordering::Relaxed);
            Arc::clone(&entry.index)
        };
        if let Ok(mut idx) = index.write() {
            idx.remove(key);
        }
    }

    /// Update the cached fingerprint for a loaded database after an in-process
    /// incremental mutation (`upsert_if_loaded` / `remove_if_loaded`) so subsequent
    /// reads stay warm without reloading from SQLite.
    pub fn update_fingerprint(
        db_path: &Path,
        dim: usize,
        model: &str,
        fingerprint: (i64, i64, i64),
    ) {
        let state = registry_state();
        let db_key = normalize_db_key(db_path);
        if let Ok(mut guard) = state.entries.write()
            && let Some(entry) = guard.get_mut(&db_key)
            && entry.dim == dim
            && entry.model == model
        {
            entry.fingerprint = fingerprint;
            entry.last_access.store(state.tick(), Ordering::Relaxed);
        }
    }

    /// Evict any cached index for `db_path`.
    pub fn invalidate(db_path: &Path) {
        let state = registry_state();
        let db_key = normalize_db_key(db_path);
        if let Ok(mut guard) = state.entries.write() {
            guard.remove(&db_key);
        }
    }

    /// Current number of cached database indexes (always `<= MAX_CACHED_DBS`).
    pub fn cached_count() -> usize {
        registry_state()
            .entries
            .read()
            .map(|g| g.len())
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::time::Instant;

    /// Simple deterministic SplitMix64 PRNG for reproducible tests.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Approximate standard normal via Box-Muller using two uniform draws.
        fn next_normal(&mut self) -> f32 {
            let u1 = ((self.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
            let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            (r * theta.cos()) as f32
        }

        fn unit_vec(&mut self, dim: usize) -> Vec<f32> {
            let mut v = Vec::with_capacity(dim);
            let mut sq = 0.0_f64;
            for _ in 0..dim {
                let x = self.next_normal();
                sq += f64::from(x) * f64::from(x);
                v.push(x);
            }
            let inv = 1.0 / sq.sqrt();
            for x in &mut v {
                *x = (f64::from(*x) * inv) as f32;
            }
            v
        }
    }

    fn normalize(mut v: Vec<f32>) -> Vec<f32> {
        let sq: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let inv = 1.0 / sq.sqrt();
        for x in &mut v {
            *x = (f64::from(*x) * inv) as f32;
        }
        v
    }

    fn exact_cosine(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        if na <= 0.0 || nb <= 0.0 {
            return 0.0;
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }

    fn encode_le(vec: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vec.len() * 4);
        for &x in vec {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    #[test]
    fn csa_weighted_dist_6_matches_naive_popcnt() {
        let mut rng = Rng::new(0xC5A_0606);
        for _ in 0..256 {
            let chunk = [
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
            ];
            let qs = [
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
            ];
            let b0 = [
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
            ];
            let b1 = [
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
            ];
            let fast = csa_weighted_dist_6(&chunk, &qs, &b0, &b1);
            let mut naive = 0u32;
            for i in 0..6 {
                let d = qs[i] ^ chunk[i];
                naive += (d & b0[i]).count_ones() + ((d & b1[i]).count_ones() << 1);
            }
            assert_eq!(fast, naive);
        }
    }

    #[test]
    fn binary_and_int8_quantization_roundtrip_and_le_bytes_match() {
        let mut rng = Rng::new(0xA11_5CA1E);
        let v = rng.unit_vec(384);
        let blob = encode_le(&v);

        let bin_slice = quantize_binary(&v);
        let bin_blob = quantize_binary_le_bytes(&blob, 384).expect("valid le bytes");
        assert_eq!(bin_slice.len(), 6);
        assert_eq!(bin_slice, bin_blob);
        assert_eq!(hamming_distance(&bin_slice, &bin_blob), 0);

        let neg: Vec<f32> = v.iter().map(|&x| -x).collect();
        let bin_neg = quantize_binary(&neg);
        assert_eq!(hamming_distance(&bin_slice, &bin_neg), 384);

        let (i8_slice, scale_slice) = quantize_int8(&v);
        let (i8_blob, scale_blob) = quantize_int8_le_bytes(&blob, 384).expect("valid i8 bytes");
        assert_eq!(i8_slice, i8_blob);
        assert!((scale_slice - scale_blob).abs() < 1e-9);

        let norm = int8_l2_norm(&i8_slice);
        let self_cos = cosine_int8_query(&i8_slice, norm, &i8_slice);
        assert!((self_cos - 1.0).abs() < 1e-4, "self_cos={self_cos}");

        let v2 = rng.unit_vec(384);
        let (i8_v2, _) = quantize_int8(&v2);
        let approx = cosine_int8_query(&i8_slice, norm, &i8_v2);
        let exact = exact_cosine(&v, &v2);
        assert!(
            (approx - exact).abs() < 0.02,
            "approx={approx}, exact={exact}"
        );

        // Non-finite and bad-length checks.
        let mut bad = v.clone();
        bad[10] = f32::NAN;
        assert!(quantize_binary_le_bytes(&encode_le(&bad), 384).is_none());
        assert!(quantize_int8_le_bytes(&encode_le(&bad), 384).is_none());
        assert!(quantize_binary_le_bytes(&blob[..100], 384).is_none());
        assert!(quantize_int8_le_bytes(&blob[..100], 384).is_none());
        assert!(quantize_binary_le_bytes(&[], 0).is_none());
        assert!(quantize_int8_le_bytes(&[], 0).is_none());
    }

    #[test]
    fn upsert_update_in_place_remove_swap_and_validation() {
        let mut idx = AnnIndex::new(8, "test-model".to_string());
        assert!(idx.is_empty());
        assert_eq!(idx.dim(), 8);
        assert_eq!(idx.model(), "test-model");

        let v1 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let v2 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let v3 = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        idx.upsert((RECORD_TYPE_EPISODE, 1), &v1);
        idx.upsert((RECORD_TYPE_FACT, 2), &v2);
        assert!(idx.upsert_le_bytes((RECORD_TYPE_FACT, 3), &encode_le(&v3)));
        assert_eq!(idx.len(), 3);
        let gen_after_insert = idx.generation();

        // Update existing key in place (no duplication).
        idx.upsert((RECORD_TYPE_EPISODE, 1), &v3);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.generation(), gen_after_insert + 1);

        // Reject dimension mismatch, NaN, Inf, and zero-norm vectors.
        idx.upsert((RECORD_TYPE_FACT, 99), &[1.0, 2.0]);
        idx.upsert(
            (RECORD_TYPE_FACT, 100),
            &[f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        idx.upsert(
            (RECORD_TYPE_FACT, 101),
            &[f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        idx.upsert((RECORD_TYPE_FACT, 102), &[0.0; 8]);
        assert!(!idx.upsert_le_bytes((RECORD_TYPE_FACT, 103), &[0u8; 4]));
        assert!(!idx.upsert_le_bytes(
            (RECORD_TYPE_FACT, 104),
            &encode_le(&[f32::NEG_INFINITY, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        ));
        assert_eq!(idx.len(), 3);

        // Swap-remove middle element and verify remaining keys and scores stay consistent.
        idx.remove((RECORD_TYPE_EPISODE, 1));
        assert_eq!(idx.len(), 2);
        assert!(!idx.contains((RECORD_TYPE_EPISODE, 1)));
        assert!(idx.contains((RECORD_TYPE_FACT, 2)));
        assert!(idx.contains((RECORD_TYPE_FACT, 3)));

        let res = idx.search_candidates(&v3, 2, 2);
        assert_eq!(res[0].0, (RECORD_TYPE_FACT, 3));
        assert!((res[0].1 - 1.0).abs() < 1e-3);

        // Filtered search returns only matching keys.
        let filtered =
            idx.search_candidates_filtered(&v3, 2, 2, |k| k == (RECORD_TYPE_FACT, 2));
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].0, (RECORD_TYPE_FACT, 2));

        // Memory accounting must cover packed arrays + keys.
        assert!(idx.memory_bytes() >= std::mem::size_of::<AnnIndex>() + 2 * (8 + 8 + 4 + 16));
    }

    #[test]
    fn recall_at_10_over_10k_clustered_and_random_384d_vectors() {
        const N: usize = 10_000;
        const DIM: usize = 384;
        const CLUSTERS: usize = 80;
        const QUERIES: usize = 50;

        let mut rng = Rng::new(0x5EED_2026_1128);
        let centroids: Vec<Vec<f32>> = (0..CLUSTERS).map(|_| rng.unit_vec(DIM)).collect();

        let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(N);
        let mut idx = AnnIndex::new(DIM, "bge-small-en-v1.5".to_string());
        idx.reserve(N);

        for i in 0..N {
            let v = if i % 4 == 0 {
                // 25% pure random isotropic unit vectors.
                rng.unit_vec(DIM)
            } else {
                // 75% clustered semantic-like unit vectors around centroids.
                let c = &centroids[i % CLUSTERS];
                let noise = rng.unit_vec(DIM);
                let combined: Vec<f32> = c
                    .iter()
                    .zip(noise.iter())
                    .map(|(&cx, &nx)| cx * 0.72 + nx * 0.69)
                    .collect();
                normalize(combined)
            };
            let key = ((i % 2) as u8, (i as i64) + 1);
            idx.upsert(key, &v);
            vectors.push(v);
        }

        assert_eq!(idx.len(), N);

        let mut hits = 0usize;
        let mut total = 0usize;
        let start = Instant::now();

        for q_idx in 0..QUERIES {
            let query = if q_idx % 5 == 0 {
                // Random isotropic query.
                rng.unit_vec(DIM)
            } else {
                // Query near a cluster centroid with realistic perturbation.
                let c = &centroids[q_idx % CLUSTERS];
                let noise = rng.unit_vec(DIM);
                let combined: Vec<f32> = c
                    .iter()
                    .zip(noise.iter())
                    .map(|(&cx, &nx)| cx * 0.75 + nx * 0.66)
                    .collect();
                normalize(combined)
            };

            // Ground-truth top-10 via exact f32 brute force.
            let mut exact_scores: Vec<(AnnKey, f32)> = vectors
                .iter()
                .enumerate()
                .map(|(i, v)| (((i % 2) as u8, (i as i64) + 1), exact_cosine(&query, v)))
                .collect();
            exact_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let truth_top10: HashSet<AnnKey> =
                exact_scores.iter().take(10).map(|(k, _)| *k).collect();

            // Stage A + B candidate retrieval, then Stage C exact rescore over the 128 candidates.
            let candidates = idx.search_candidates(&query, 10, 128);
            assert_eq!(candidates.len(), 128);
            let mut rescored: Vec<(AnnKey, f32)> = candidates
                .iter()
                .map(|&(key, _)| {
                    let slot = (key.1 - 1) as usize;
                    (key, exact_cosine(&query, &vectors[slot]))
                })
                .collect();
            rescored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

            for &(key, _) in rescored.iter().take(10) {
                if truth_top10.contains(&key) {
                    hits += 1;
                }
            }
            total += 10;
        }

        let elapsed = start.elapsed();
        let recall = hits as f64 / total as f64;
        let mem_mb = idx.memory_bytes() as f64 / (1024.0 * 1024.0);
        eprintln!(
            "10K x 384d: recall@10={recall:.4} ({hits}/{total}), mem={mem_mb:.2} MiB, elapsed={elapsed:?}"
        );
        assert!(
            recall >= 0.98,
            "Recall@10 {recall:.4} fell below 0.98 threshold ({hits}/{total}, elapsed={elapsed:?})"
        );
    }

    #[test]
    fn filtered_search_under_selective_predicate_never_returns_empty() {
        let mut rng = Rng::new(0xF117_E4ED);
        let dim = 384;
        let mut idx = AnnIndex::new(dim, "test-filter".to_string());
        idx.reserve(3000);

        for i in 0..3000i64 {
            let v = rng.unit_vec(dim);
            let rec_type = if i % 100 == 0 {
                RECORD_TYPE_FACT
            } else {
                RECORD_TYPE_EPISODE
            };
            idx.upsert((rec_type, i + 1), &v);
        }

        let query = rng.unit_vec(dim);
        // Only 30 out of 3000 (1%) match RECORD_TYPE_FACT.
        let results = idx.search_candidates_filtered(&query, 10, 20, |k| k.0 == RECORD_TYPE_FACT);
        assert_eq!(results.len(), 20);
        assert!(results.iter().all(|(k, _)| k.0 == RECORD_TYPE_FACT));
    }

    #[test]
    fn registry_caches_invalidates_updates_and_bounds_entries() {
        let base = PathBuf::from("/tmp/thaladex-ann-registry-test-a.sqlite");
        AnnRegistry::invalidate(&base);

        let mut load_calls = 0usize;
        let idx1 = AnnRegistry::get_or_load(&base, 4, "m1", (1, 2, 2), |idx| {
            load_calls += 1;
            idx.upsert((0, 1), &[1.0, 0.0, 0.0, 0.0]);
            idx.upsert((0, 2), &[0.0, 1.0, 0.0, 0.0]);
            Ok(())
        })
        .expect("initial load");
        assert_eq!(load_calls, 1);
        assert_eq!(idx1.read().unwrap().len(), 2);

        // Cache hit: loader must NOT run again.
        let idx2 = AnnRegistry::get_or_load(&base, 4, "m1", (1, 2, 2), |_| {
            load_calls += 1;
            Ok(())
        })
        .expect("cached load");
        assert_eq!(load_calls, 1);
        assert!(Arc::ptr_eq(&idx1, &idx2));

        // Incremental upsert updates cached index in place.
        AnnRegistry::upsert_if_loaded(&base, 4, "m1", (1, 3), &[0.0, 0.0, 1.0, 0.0]);
        assert_eq!(idx1.read().unwrap().len(), 3);

        // Update fingerprint so subsequent lookup stays warm.
        AnnRegistry::update_fingerprint(&base, 4, "m1", (1, 3, 3));
        let idx3 = AnnRegistry::get_or_load(&base, 4, "m1", (1, 3, 3), |_| {
            load_calls += 1;
            Ok(())
        })
        .expect("still warm after fingerprint update");
        assert_eq!(load_calls, 1);
        assert!(Arc::ptr_eq(&idx1, &idx3));

        // Fingerprint change triggers reload.
        let idx4 = AnnRegistry::get_or_load(&base, 4, "m1", (2, 4, 4), |idx| {
            load_calls += 1;
            idx.upsert((0, 1), &[1.0, 0.0, 0.0, 0.0]);
            Ok(())
        })
        .expect("reloaded on fingerprint change");
        assert_eq!(load_calls, 2);
        assert!(!Arc::ptr_eq(&idx1, &idx4));
        assert_eq!(idx4.read().unwrap().len(), 1);

        // Explicit invalidation evicts entry.
        AnnRegistry::invalidate(&base);
        let _idx5 = AnnRegistry::get_or_load(&base, 4, "m1", (2, 4, 4), |_| {
            load_calls += 1;
            Ok(())
        })
        .expect("reloaded after invalidate");
        assert_eq!(load_calls, 3);
        AnnRegistry::invalidate(&base);

        // Bounding check: inserting > MAX_CACHED_DBS never exceeds MAX_CACHED_DBS.
        let mut paths = Vec::new();
        for i in 0..(MAX_CACHED_DBS + 4) {
            let p = PathBuf::from(format!("/tmp/thaladex-ann-bound-test-{i}.sqlite"));
            let _ = AnnRegistry::get_or_load(&p, 4, "m1", (1, 0, 0), |_| Ok(()))
                .expect("bounded load");
            assert!(AnnRegistry::cached_count() <= MAX_CACHED_DBS);
            paths.push(p);
        }
        for p in paths {
            AnnRegistry::invalidate(&p);
        }
    }

    #[test]
    #[ignore = "250K scale latency and memory benchmark; run with --release -- --ignored --nocapture"]
    fn bench_250k_384d_latency_memory_and_recall() {
        const N: usize = 250_000;
        const DIM: usize = 384;
        const CLUSTERS: usize = 200;
        const QUERIES: usize = 50;

        let mut rng = Rng::new(0x250_000_384);
        let centroids: Vec<Vec<f32>> = (0..CLUSTERS).map(|_| rng.unit_vec(DIM)).collect();

        let build_start = Instant::now();
        let mut idx = AnnIndex::new(DIM, "bench-384".to_string());
        idx.reserve(N);

        let mut sample_vectors: Vec<Vec<f32>> = Vec::with_capacity(N);
        for i in 0..N {
            let v = if i % 4 == 0 {
                rng.unit_vec(DIM)
            } else {
                let c = &centroids[i % CLUSTERS];
                let noise = rng.unit_vec(DIM);
                let combined: Vec<f32> = c
                    .iter()
                    .zip(noise.iter())
                    .map(|(&cx, &nx)| cx * 0.72 + nx * 0.69)
                    .collect();
                normalize(combined)
            };
            idx.upsert(((i % 2) as u8, (i as i64) + 1), &v);
            sample_vectors.push(v);
        }
        let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;
        let mem_mb = idx.memory_bytes() as f64 / (1024.0 * 1024.0);

        let queries: Vec<Vec<f32>> = (0..QUERIES)
            .map(|q| {
                let c = &centroids[q % CLUSTERS];
                let noise = rng.unit_vec(DIM);
                let combined: Vec<f32> = c
                    .iter()
                    .zip(noise.iter())
                    .map(|(&cx, &nx)| cx * 0.75 + nx * 0.66)
                    .collect();
                normalize(combined)
            })
            .collect();

        let _ = idx.search_candidates(&queries[0], 10, 128);
        let search_start = Instant::now();
        let mut results = Vec::with_capacity(QUERIES);
        for q in &queries {
            results.push(idx.search_candidates(q, 10, 128));
        }
        let avg_search_ms = search_start.elapsed().as_secs_f64() * 1000.0 / QUERIES as f64;

        let mut hits = 0usize;
        let check_q = 10;
        for q_idx in 0..check_q {
            let q = &queries[q_idx];
            let mut exact: Vec<(AnnKey, f32)> = sample_vectors
                .iter()
                .enumerate()
                .map(|(i, v)| (((i % 2) as u8, (i as i64) + 1), exact_cosine(q, v)))
                .collect();
            exact.select_nth_unstable_by(10, |a, b| b.1.total_cmp(&a.1));
            let truth: HashSet<AnnKey> = exact.iter().take(10).map(|(k, _)| *k).collect();

            let mut rescored: Vec<(AnnKey, f32)> = results[q_idx]
                .iter()
                .map(|&(k, _)| (k, exact_cosine(q, &sample_vectors[(k.1 - 1) as usize])))
                .collect();
            rescored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for &(k, _) in rescored.iter().take(10) {
                if truth.contains(&k) {
                    hits += 1;
                }
            }
        }
        let recall = hits as f64 / (check_q * 10) as f64;
        eprintln!(
            "250K x 384d: build={build_ms:.1}ms, mem={mem_mb:.2} MiB, avg_search={avg_search_ms:.2}ms, recall@10={recall:.4}"
        );
        assert!(recall >= 0.98, "250K Recall@10 {recall:.4} < 0.98");
    }
}
