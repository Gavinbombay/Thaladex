//! Opt-in prefix and dynamic compile layout with HorizonKV-style cache fingerprints.

#![forbid(unsafe_code)]

use crate::{
    compiler::{
        PackFormat, ReaderProfile, SelectedItem, compile_selected_section, confirmed_date_labels_from_policy,
        line_prefixes_from_policy,
    },
    memory::MemoryStore,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

pub const PACK_FP_SCHEMA: &str = "thaladex-pack-fp/v1";

/// True when `prefix_cache_mode` is set on the request or `THALADEX_PREFIX_CACHE_MODE=1`.
pub fn effective_prefix_cache_mode(prefix_cache_mode: bool) -> bool {
    prefix_cache_mode
        || std::env::var("THALADEX_PREFIX_CACHE_MODE")
            .map(|v| v.trim() == "1")
            .unwrap_or(false)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContextPackFingerprint {
    pub schema: String,
    pub tokenizer_profile: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope_layer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope_corpus: Option<String>,
    pub store_gen: i64,
    pub tombstone_count: i64,
    pub prefix_sha256: String,
    pub dynamic_sha256: String,
    pub pack_sha256: String,
    pub stable_prefix_chars: usize,
    pub dynamic_chars: usize,
    pub prefix_ratio: f64,
}

impl ContextPackFingerprint {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        store: &MemoryStore,
        tokenizer_profile: &str,
        layer: Option<&str>,
        corpus: Option<&str>,
        prefix_bytes: &[u8],
        dynamic_bytes: &[u8],
        prefix_chars: usize,
        dynamic_chars: usize,
    ) -> Result<Self> {
        let store_gen = store.store_gen()?;
        let tombstone_count = scope_live_tombstone_count(store, layer, corpus)?;
        let prefix_sha256 = sha256_hex(prefix_bytes);
        let dynamic_sha256 = sha256_hex(dynamic_bytes);
        let pack_sha256 = pack_digest(
            PACK_FP_SCHEMA,
            tokenizer_profile,
            layer,
            corpus,
            store_gen,
            tombstone_count,
            &prefix_sha256,
            &dynamic_sha256,
        );
        let total = prefix_chars.saturating_add(dynamic_chars);
        let prefix_ratio = if total == 0 {
            0.0
        } else {
            prefix_chars as f64 / total as f64
        };
        Ok(Self {
            schema: PACK_FP_SCHEMA.to_string(),
            tokenizer_profile: tokenizer_profile.to_string(),
            scope_layer: layer.filter(|s| !s.is_empty()).map(str::to_string),
            scope_corpus: corpus.filter(|s| !s.is_empty()).map(str::to_string),
            store_gen,
            tombstone_count,
            prefix_sha256,
            dynamic_sha256,
            pack_sha256,
            stable_prefix_chars: prefix_chars,
            dynamic_chars,
            prefix_ratio,
        })
    }
}

pub struct FingerprintValidation {
    pub valid: bool,
    pub mismatch: Option<String>,
}

/// Compare two fingerprints field-wise; returns the first mismatch reason when invalid.
pub fn validate_fingerprint(expected: &ContextPackFingerprint, current: &ContextPackFingerprint) -> FingerprintValidation {
    let checks: [(&str, bool); 9] = [
        ("schema", expected.schema == current.schema),
        (
            "tokenizer_profile",
            expected.tokenizer_profile == current.tokenizer_profile,
        ),
        ("scope_layer", expected.scope_layer == current.scope_layer),
        ("scope_corpus", expected.scope_corpus == current.scope_corpus),
        ("store_gen", expected.store_gen == current.store_gen),
        ("tombstone_count", expected.tombstone_count == current.tombstone_count),
        ("prefix_sha256", expected.prefix_sha256 == current.prefix_sha256),
        ("dynamic_sha256", expected.dynamic_sha256 == current.dynamic_sha256),
        ("pack_sha256", expected.pack_sha256 == current.pack_sha256),
    ];
    for (field, ok) in checks {
        if !ok {
            return FingerprintValidation {
                valid: false,
                mismatch: Some(format!("fingerprint mismatch on {field}")),
            };
        }
    }
    FingerprintValidation {
        valid: true,
        mismatch: None,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn pack_digest(
    schema: &str,
    tokenizer_profile: &str,
    layer: Option<&str>,
    corpus: Option<&str>,
    store_gen: i64,
    tombstone_count: i64,
    prefix_sha256: &str,
    dynamic_sha256: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(schema.as_bytes());
    hasher.update(b"\n");
    hasher.update(tokenizer_profile.as_bytes());
    hasher.update(b"\n");
    hasher.update(layer.unwrap_or("").as_bytes());
    hasher.update(b"\n");
    hasher.update(corpus.unwrap_or("").as_bytes());
    hasher.update(b"\n");
    hasher.update(store_gen.to_string().as_bytes());
    hasher.update(b"\n");
    hasher.update(tombstone_count.to_string().as_bytes());
    hasher.update(b"\n");
    hasher.update(prefix_sha256.as_bytes());
    hasher.update(b"\n");
    hasher.update(dynamic_sha256.as_bytes());
    sha256_hex(&hasher.finalize())
}

fn stable_prefix_item(item: &SelectedItem) -> bool {
    item.kind == "core_block"
}

fn stable_row_tag(block_key: &str) -> &'static str {
    let key = block_key.to_ascii_lowercase();
    if key.contains("constraint") {
        "constraint"
    } else if key.contains("preference") {
        "preference"
    } else {
        "block"
    }
}

/// Canonical bytes for memory blocks and durable preference or constraint blocks in scope.
pub fn canonical_stable_prefix_bytes(store: &MemoryStore, corpus: Option<&str>) -> Result<Vec<u8>> {
    let blocks = store.list_memory_blocks(corpus, None)?;
    let mut lines: Vec<String> = blocks
        .iter()
        .map(|blk| {
            format!(
                "{}\t{}\t{}\t{}\t{}\n",
                stable_row_tag(&blk.block_key),
                blk.namespace,
                blk.block_key,
                blk.version,
                blk.content
            )
        })
        .collect();
    lines.sort();
    Ok(lines.concat().into_bytes())
}

/// Count withdrawn episodes, retracted facts, and source tombstones in `(layer, corpus)` scope.
pub fn scope_live_tombstone_count(
    store: &MemoryStore,
    layer: Option<&str>,
    corpus: Option<&str>,
) -> Result<i64> {
    store
        .connection()
        .query_row(
            "SELECT
              (SELECT COUNT(*) FROM episodes e
                WHERE (?1 IS NULL OR e.layer = ?1)
                  AND (?2 IS NULL OR e.corpus = ?2)
                  AND (
                    EXISTS (
                      SELECT 1 FROM v06_sources s
                       WHERE s.episode_id = e.id AND s.withdrawn = 1
                    )
                    OR (
                      e.producer_id IS NOT NULL AND e.event_id IS NOT NULL
                      AND EXISTS (
                        SELECT 1 FROM event_tombstones t
                         WHERE t.producer_id = e.producer_id AND t.event_id = e.event_id
                      )
                    )
                  ))
              + (SELECT COUNT(*) FROM facts f
                  INNER JOIN episodes e ON e.id = f.episode_id
                 WHERE (?1 IS NULL OR e.layer = ?1)
                   AND (?2 IS NULL OR e.corpus = ?2)
                   AND f.status = 'retracted')
              + (SELECT COUNT(*) FROM source_ref_tombstones st
                 WHERE (?1 IS NULL OR st.scope_layer = ?1 OR st.scope_layer = '')
                   AND (?2 IS NULL OR st.scope_corpus = ?2 OR st.scope_corpus = ''))",
            rusqlite::params![layer, corpus],
            |r| r.get(0),
        )
        .map_err(Into::into)
}

fn split_incomplete_suffix(compiled: &str) -> (String, Option<String>) {
    if let Some(pos) = compiled.rfind("\n[INCOMPLETE_MEMORY:") {
        let (base, tail) = compiled.split_at(pos);
        (base.to_string(), Some(tail.to_string()))
    } else {
        (compiled.to_string(), None)
    }
}

fn profile_label(profile: ReaderProfile) -> &'static str {
    match profile {
        ReaderProfile::Standard => "standard",
        ReaderProfile::Thinking => "thinking",
        ReaderProfile::Small => "small",
    }
}

/// Populate `prefix_text`, `dynamic_text`, and `fingerprint` on an already compiled response.
pub fn compile_with_prefix_layout(
    store: &MemoryStore,
    tokenizer_profile: ReaderProfile,
    layer: Option<&str>,
    corpus: Option<&str>,
    response: &mut crate::compiler::CompileResponse,
) -> Result<()> {
    let date_labels = confirmed_date_labels_from_policy(&response.resolved_policy);
    let line_prefixes = line_prefixes_from_policy(&response.resolved_policy);
    let (base_compiled, incomplete_tail) = split_incomplete_suffix(&response.compiled_text);

    let (prefix_items, dynamic_items): (Vec<_>, Vec<_>) = response
        .selected
        .iter()
        .cloned()
        .partition(stable_prefix_item);

    let prefix_tokens: usize = prefix_items.iter().map(|i| i.tokens).sum();
    let dynamic_tokens: usize = dynamic_items.iter().map(|i| i.tokens).sum();

    let prefix_text = compile_selected_section(
        "",
        response.pack_format,
        &prefix_items,
        1,
        prefix_tokens,
        response.token_budget,
        &date_labels,
        &line_prefixes,
    );
    let mut dynamic_text = compile_selected_section(
        &response.query,
        response.pack_format,
        &dynamic_items,
        prefix_items.len() + 1,
        dynamic_tokens,
        response.token_budget,
        &date_labels,
        &line_prefixes,
    );
    if let Some(tail) = incomplete_tail {
        dynamic_text.push_str(&tail);
    }

    if response.pack_format == PackFormat::Compact
        && !prefix_text.is_empty()
        && !dynamic_text.is_empty()
    {
        debug_assert_eq!(base_compiled, format!("{prefix_text}{dynamic_text}"));
    }

    let prefix_bytes = canonical_stable_prefix_bytes(store, corpus)?;
    let dynamic_bytes = dynamic_text.as_bytes().to_vec();
    let fp = ContextPackFingerprint::build(
        store,
        profile_label(tokenizer_profile),
        layer,
        corpus,
        &prefix_bytes,
        &dynamic_bytes,
        prefix_text.chars().count(),
        dynamic_text.chars().count(),
    )?;

    response.prefix_text = Some(prefix_text);
    response.dynamic_text = Some(dynamic_text);
    response.fingerprint = Some(fp);
    Ok(())
}

pub fn apply_request_prefix_cache_mode(req: &mut crate::compiler::CompileRequest) {
    if effective_prefix_cache_mode(req.prefix_cache_mode) {
        req.prefix_cache_mode = true;
    }
}