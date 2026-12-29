use crate::{
    cognitive,
    compiler,
    config::{Config, McpProfile},
    embedding::Embedder,
    index,
    memory::{
        self, BatchIngestRequest, MaintenancePassRequest, MemoryStore, NewEpisode, NewFact,
        UpsertMemoryBlock,
    },
    scenes::{self, NewForesightState, RecordTrajectoryRequest},
    search,
};
use anyhow::{Context, Result, bail, ensure};
use fs2::FileExt;
use serde_json::{Value, json};
use std::io::Write;

pub fn tools() -> Value {
    tool_catalog(crate::config::default_max_payload_bytes())
}

pub const MCP_STDIO_DEFAULT_LIMIT: usize = 1_048_576;

#[allow(dead_code)]
fn bytes_contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|window| window == needle)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TopLevelMethod {
    ToolsCall,
    Other,
    NotYet,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NameKeyValue {
    StorePayload,
    Other,
    NotYet,
}

fn skip_ascii_ws(buf: &[u8], mut idx: usize) -> usize {
    while idx < buf.len() && buf[idx].is_ascii_whitespace() {
        idx += 1;
    }
    idx
}

fn read_json_string_end(buf: &[u8], start_quote: usize) -> Option<usize> {
    let mut idx = start_quote + 1;
    let mut escape = false;
    while idx < buf.len() {
        let byte = buf[idx];
        if escape {
            escape = false;
        } else if byte == b'\\' {
            escape = true;
        } else if byte == b'"' {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

fn read_json_string_value(buf: &[u8], value_quote: usize) -> Option<&[u8]> {
    let end = read_json_string_end(buf, value_quote)?;
    Some(&buf[value_quote + 1..end])
}

fn literal_json_key(raw: &[u8], expected: &[u8]) -> bool {
  raw == expected && !raw.contains(&b'\\')
}

fn decode_json_string_value(raw: &[u8]) -> Option<Vec<u8>> {
    if !raw.contains(&b'\\') {
        return Some(raw.to_vec());
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut idx = 0usize;
    while idx < raw.len() {
        let byte = raw[idx];
        if byte != b'\\' {
            out.push(byte);
            idx += 1;
            continue;
        }
        idx += 1;
        if idx >= raw.len() {
            return None;
        }
        match raw[idx] {
            b'"' | b'\\' | b'/' => out.push(raw[idx]),
            b'b' => out.push(0x08),
            b'f' => out.push(0x0c),
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'u' => {
                if idx + 4 >= raw.len() {
                    return None;
                }
                let hex = std::str::from_utf8(&raw[idx + 1..idx + 5]).ok()?;
                let code = u16::from_str_radix(hex, 16).ok()?;
                let ch = char::from_u32(u32::from(code))?;
                let mut enc = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut enc).as_bytes());
                idx += 4;
            }
            _ => return None,
        }
        idx += 1;
    }
    Some(out)
}

#[allow(dead_code)]
fn tool_name_classification(raw_value: &[u8]) -> Option<NameKeyValue> {
    const STORE: &[u8] = b"memory_store_payload";
    let decoded = decode_json_string_value(raw_value)?;
    if decoded == STORE {
        Some(NameKeyValue::StorePayload)
    } else {
        Some(NameKeyValue::Other)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ObjKind {
    Root,
    Params,
    Nested,
}

#[derive(Clone, Copy)]
struct ObjectFrame {
    kind: ObjKind,
    expecting_key: bool,
}

fn scan_top_level_method(buf: &[u8]) -> TopLevelMethod {
    const KEY: &[u8] = b"method";
    let mut idx = 0usize;
    while idx < buf.len() {
        if buf[idx] != b'"' {
            idx += 1;
            continue;
        }
        let key_end = match read_json_string_end(buf, idx) {
            Some(end) => end,
            None => return TopLevelMethod::NotYet,
        };
        let key = &buf[idx + 1..key_end];
        let mut cursor = skip_ascii_ws(buf, key_end + 1);
        if cursor >= buf.len() || buf[cursor] != b':' {
            idx += 1;
            continue;
        }
        cursor = skip_ascii_ws(buf, cursor + 1);
        if cursor >= buf.len() || buf[cursor] != b'"' {
            idx += 1;
            continue;
        }
        let Some(value_bytes) = read_json_string_value(buf, cursor) else {
            return TopLevelMethod::NotYet;
        };
        if literal_json_key(key, KEY) {
            if value_bytes == b"tools/call" {
                return TopLevelMethod::ToolsCall;
            }
            return TopLevelMethod::Other;
        }
        idx = cursor + 1;
    }
    TopLevelMethod::NotYet
}

fn scan_name_key_values(buf: &[u8]) -> NameKeyValue {
    const NAME_KEY: &[u8] = b"name";
    const PARAMS_KEY: &[u8] = b"params";
    let mut idx = 0usize;
    let mut stack: Vec<ObjectFrame> = Vec::new();
    let mut pending_key: Option<Vec<u8>> = None;
    let mut pending_params_object = false;
    let mut last_params_name = NameKeyValue::NotYet;

    while idx < buf.len() {
        if buf[idx] == b'"' {
            let str_end = match read_json_string_end(buf, idx) {
                Some(end) => end,
                None => return last_params_name,
            };
            let raw = &buf[idx + 1..str_end];
            let cursor = skip_ascii_ws(buf, str_end + 1);
            let expecting_key = stack.last().is_some_and(|f| f.expecting_key);
            if expecting_key {
                if stack.last().is_some_and(|f| f.kind == ObjKind::Root)
                    && literal_json_key(raw, PARAMS_KEY)
                {
                    pending_params_object = true;
                }
                if stack.last().is_some_and(|f| f.kind == ObjKind::Params)
                    && literal_json_key(raw, NAME_KEY)
                {
                    pending_key = Some(raw.to_vec());
                }
                if let Some(frame) = stack.last_mut() {
                    frame.expecting_key = false;
                }
            } else if let Some(frame) = stack.last() {
                if frame.kind == ObjKind::Params && pending_key.is_some() {
                    if let Some(classified) = tool_name_classification(raw) {
                        last_params_name = classified;
                    }
                    pending_key = None;
                }
                stack.last_mut().expect("frame").expecting_key = true;
            }
            if cursor < buf.len() && buf[cursor] == b'"' {
                idx = cursor + 1;
                continue;
            }
            idx = cursor;
            continue;
        }

        let byte = buf[idx];
        if byte.is_ascii_whitespace() {
            idx += 1;
            continue;
        }

        match byte {
            b'{' => {
                let kind = if stack.is_empty() {
                    ObjKind::Root
                } else if pending_params_object {
                    pending_params_object = false;
                    ObjKind::Params
                } else {
                    ObjKind::Nested
                };
                stack.push(ObjectFrame {
                    kind,
                    expecting_key: true,
                });
                pending_key = None;
            }
            b'}' => {
                stack.pop();
                pending_key = None;
            }
            b',' => {
                if let Some(frame) = stack.last_mut() {
                    frame.expecting_key = true;
                }
                pending_key = None;
            }
            b':' => {
                if let Some(frame) = stack.last_mut() {
                    frame.expecting_key = false;
                }
            }
            _ => {}
        }
        idx += 1;
    }
    last_params_name
}

fn ends_inside_json_string(buf: &[u8]) -> bool {
    let mut in_string = false;
    let mut escape = false;
    for &byte in buf {
        if in_string {
            if escape {
                escape = false;
            } else if byte == b'\\' {
                escape = true;
            } else if byte == b'"' {
                in_string = false;
            }
        } else if byte == b'"' {
            in_string = true;
        }
    }
    in_string
}

#[allow(dead_code)]
fn incomplete_store_payload_name_suffix(buf: &[u8]) -> bool {
    const NEEDLE: &[u8] = b"\"name\":\"memory_store_payload";
    ends_inside_json_string(buf)
        && buf
            .windows(NEEDLE.len())
            .any(|window| window == NEEDLE)
}

#[allow(dead_code)]
fn stdio_line_deferred_store_payload_candidate(buf: &[u8]) -> bool {
    match serde_json::from_slice::<Value>(buf) {
        Ok(request) => oversized_stdio_line_permitted(&request),
        Err(_) => match scan_name_key_values(buf) {
            NameKeyValue::Other => false,
            NameKeyValue::StorePayload => true,
            NameKeyValue::NotYet => !incomplete_store_payload_name_suffix(buf),
        },
    }
}

/// True when an in-flight extended stdio read must abort before buffering further.
pub fn stdio_extended_read_must_abort(buf: &[u8]) -> bool {
    if matches!(scan_top_level_method(buf), TopLevelMethod::Other) {
        return true;
    }
    matches!(scan_name_key_values(buf), NameKeyValue::Other)
}

/// Chunked upload closed unframed stdio F1: stdio lines never extend past [`MCP_STDIO_DEFAULT_LIMIT`].
pub fn stdio_line_qualifies_for_payload_body(_buf: &[u8]) -> bool {
    false
}

/// Oversized single-line MCP tool calls are never permitted on stdio.
pub fn oversized_stdio_line_permitted(_request: &Value) -> bool {
    false
}

fn tool_catalog(max_payload_bytes: usize) -> Value {
    Value::Array(vec![
        json!({
            "name": "search",
            "description": "Hybrid Vault, code, and cognitive memory search with source citations, Stage-2 reranking, temporal query hinting, and explicit conflict markers",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "maxLength": search::MAX_QUERY_CHARS},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "kind": {"type": "string", "enum": ["all", "vault", "code"], "default": "all"},
                    "mode": {"type": "string", "enum": ["hybrid", "lexical"], "default": "hybrid"},
                    "layer": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "as_of": {"type": "string", "maxLength": 64},
                    "auto_temporal": {"type": "boolean", "default": false},
                    "rerank_mode": {"type": "string", "enum": ["off", "rust_heuristic", "external", "combined"]}
                },
                "required": ["query"],
                "additionalProperties": false
            }
        }),
        json!({"name":"read_page","description":"Read a Markdown page","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}),
        json!({"name":"backlinks","description":"Find pages linking to a page via wiki or Markdown links","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}),
        json!({"name":"recent_changes","description":"List pages by modification time","inputSchema":{"type":"object","properties":{"limit":{"type":"integer","minimum":1,"maximum":100}},"additionalProperties":false}}),
        json!({"name":"append_log","description":"Append timestamped text under Notes/History; never overwrite existing bytes","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"}},"required":["path","text"],"additionalProperties":false}}),
        json!({
            "name": "memory_recall_occurrences",
            "description": "Lists every matching active episode occurrence in chronological order without collapsing repeats that share the same title or text.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": search::MAX_QUERY_CHARS},
                    "layer": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "since": {"type": "string", "maxLength": memory::MAX_TIMESTAMP_CHARS},
                    "until": {"type": "string", "maxLength": memory::MAX_TIMESTAMP_CHARS},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 128, "default": 32}
                },
                "required": ["query"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_expand_span",
            "description": "Expands a source_ref chunk range or blob:sha256: cold blob (up to 32 chunks and 65536 chars, stops on withdrawal; verbatim chunks in structuredContent).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_ref": {"type": "string", "minLength": 1, "maxLength": memory::MAX_SOURCE_REF_CHARS},
                    "chunk_start": {"type": "integer", "minimum": 0, "maximum": i64::MAX, "default": 0},
                    "chunk_end": {"type": "integer", "minimum": 0, "maximum": i64::MAX, "description": "Inclusive, defaults to chunk_start + 31."},
                    "layer": {"type": "string", "minLength": 1, "maxLength": memory::MAX_LABEL_CHARS},
                    "corpus": {"type": "string", "minLength": 1, "maxLength": memory::MAX_LABEL_CHARS},
                    "verify_sha256": {"type": "boolean", "default": true, "description": "Check stored content hashes when available."}
                },
                "required": ["source_ref"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_add_episode",
            "description": "Record an episodic memory in a cognitive layer with pre-write secret redaction and optional LLM OpenIE fact extraction",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "layer": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS, "default": "agent_memory"},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS, "default": "default"},
                    "title": {"type": "string", "maxLength": 256},
                    "content": {"type": "string", "maxLength": memory::MAX_CONTENT_CHARS},
                    "source": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS, "default": "mcp"},
                    "producer_id":{"type":"string"}, "event_id":{"type":"string"},
                    "event_time":{"type":"string"}, "event_order":{"type":"integer"},
                    "revision":{"type":"integer","minimum":0}, "chunk_pos":{"type":"integer","minimum":0},
                    "source_ref":{"type":"string"}, "role":{"type":"string"}, "source_time_basis":{"type":"string"},
                    "extract": {"type": "boolean", "default": false}
                },
                "required": ["title", "content"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_store_payload",
            "description": format!("Store UTF-8 text up to {max_payload_bytes} bytes as a deduplicated blob with one searchable episode per scope. Secrets block the write. Use the returned canonical source_ref for reads and withdrawal."),
            "inputSchema": {
                "type":"object",
                "properties":{
                    "layer":{"type":"string","maxLength":memory::MAX_LABEL_CHARS,"default":"agent_memory"},
                    "corpus":{"type":"string","maxLength":memory::MAX_LABEL_CHARS,"default":"default"},
                    "title":{"type":"string","minLength":1,"maxLength":256},
                    "content":{"type":"string","minLength":1,"maxLength":max_payload_bytes},
                    "source_ref":{"type":"string","description":"Optional logical label for the pointer","maxLength":memory::MAX_LABEL_CHARS},
                    "content_type":{"type":"string","default":"text/plain","maxLength":memory::MAX_LABEL_CHARS},
                    "event_time":{"type":"string","format":"date-time","maxLength":memory::MAX_TIMESTAMP_CHARS},
                    "source_time_basis":{"type":"string","maxLength":memory::MAX_LABEL_CHARS},
                    "role":{"type":"string","maxLength":memory::MAX_LABEL_CHARS}
                },
                "required":["title","content"],
                "additionalProperties":false
            }
        }),
        json!({
            "name": "memory_upload_payload_chunk",
            "description": format!(
                "Chunked payload upload for MCP stdio (each append data <= {} bytes). Ops: begin, append, commit, abort. Full payload up to {} bytes stays in memory until commit runs secret redaction.",
                crate::payload_upload::MAX_CHUNK_DATA_BYTES,
                max_payload_bytes
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["begin", "append", "commit", "abort"]},
                    "layer": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS, "default": "agent_memory"},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS, "default": "default"},
                    "title": {"type": "string", "minLength": 1, "maxLength": 256},
                    "content_type": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS, "default": "text/plain"},
                    "source_ref": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "event_time": {"type": "string", "maxLength": memory::MAX_TIMESTAMP_CHARS},
                    "source_time_basis": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "role": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "expected_bytes": {"type": "integer", "minimum": 1, "maximum": max_payload_bytes},
                    "expected_sha256": {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"},
                    "upload_id": {"type": "string", "maxLength": 128},
                    "seq": {"type": "integer", "minimum": 0},
                    "data": {"type": "string", "minLength": 1, "maxLength": crate::payload_upload::MAX_CHUNK_DATA_BYTES}
                },
                "required": ["op"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_read_payload_span",
            "description": "Read a scoped payload by canonical source_ref or raw SHA-256. Zero-based inclusive chunk range, default one chunk. Returns up to 32 whole chunks and 65536 characters. Byte ends are exclusive and lines are one-based.",
            "inputSchema": {
                "type":"object",
                "properties":{
                    "layer":{"type":"string","maxLength":memory::MAX_LABEL_CHARS,"default":"agent_memory"},
                    "corpus":{"type":"string","maxLength":memory::MAX_LABEL_CHARS,"default":"default"},
                    "source_ref":{"type":"string","pattern":"^(blob:sha256:)?[0-9a-fA-F]{64}$"},
                    "chunk_start":{"type":"integer","minimum":0,"default":0},
                    "chunk_end":{"type":"integer","minimum":0},
                    "verify_sha256":{"type":"boolean","default":true,"description":"Verify the whole file. Returned chunks are always checked."}
                },
                "required":["source_ref"],
                "additionalProperties":false
            }
        }),
        json!({
            "name": "memory_add_fact",
            "description": "Record a bi-temporal atomic fact linked to an episode with entity extraction and optional auto-supersession",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "episode_id": {"type": "integer", "minimum": 1},
                    "statement": {"type": "string", "maxLength": 4096},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.9},
                    "status": {"type": "string", "enum": ["active", "superseded", "draft"], "default": "active"},
                    "valid_from": {"type": "string", "maxLength": 64},
                    "valid_until": {"type": "string", "maxLength": 64},
                    "supersedes_fact_id": {"type": "integer", "minimum": 1},
                    "subject": {"type": "string", "maxLength": 256},
                    "predicate": {"type": "string", "maxLength": 128},
                    "object": {"type": "string", "maxLength": 1024},
                    "aliases": {"type": "array", "items": {"type": "string", "maxLength": 256}, "maxItems": 32},
                    "auto_supersede": {"type": "boolean", "default": false}
                },
                "required": ["episode_id", "statement"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_consolidate",
            "description": "Detect and optionally supersede contradicting active facts sharing the same entity and predicate",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "layer": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "apply": {"type": "boolean", "default": false}
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_sleep",
            "description": "Run sleep-time consolidation: deterministic supersession, vector and entity synonymy backfill, near-duplicate cleanup, and opt-in LLM semantic reflection. Optional maintenance fields run a resumable zero-LLM pass instead.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "layer": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "apply": {"type": "boolean", "default": false},
                    "maintenance": {"type": "boolean", "default": false},
                    "cursor_fact_id": {"type": "integer", "minimum": 0, "default": 0},
                    "max_items": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 100},
                    "dry_run": {"type": "boolean", "default": false},
                    "run_wal_optimize": {"type": "boolean", "default": true}
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_block_get",
            "description": "Read pinned Core Memory Blocks by optional namespace and block_key",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "block_key": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS}
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_block_set",
            "description": "Upsert a pinned Core Memory Block with pre-write redaction, max_chars bounds, and optimistic concurrency",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS, "default": "default"},
                    "block_key": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "content": {"type": "string", "maxLength": memory::MAX_BLOCK_CHARS_CAP},
                    "max_chars": {"type": "integer", "minimum": 1, "maximum": memory::MAX_BLOCK_CHARS_CAP},
                    "expected_version": {"type": "integer", "minimum": 0}
                },
                "required": ["block_key", "content"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_ingest_batch",
            "description": "Transactionally ingest up to 500 episodes and facts with pre-write secret redaction on every item",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "episodes": {"type": "array", "maxItems": memory::MAX_BATCH_INGEST_ITEMS},
                    "facts": {"type": "array", "maxItems": memory::MAX_BATCH_INGEST_ITEMS}
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_layers",
            "description": "List cognitive memory layers with episode and fact counts",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_compile_context",
            "description": "Start here before answering: compiles a single token-budgeted context pack from Core Blocks, active Foresight reminders, Memory Scenes, Procedural Trajectories, hybrid Facts/Episodes, and Vault docs with citations and why_dropped diagnostics.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "maxLength": search::MAX_QUERY_CHARS},
                    "token_budget": {"type": "integer", "minimum": compiler::MIN_TOKEN_BUDGET, "maximum": compiler::MAX_TOKEN_BUDGET, "default": compiler::DEFAULT_TOKEN_BUDGET},
                    "diversity_lambda": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": compiler::DEFAULT_DIVERSITY_LAMBDA},
                    "as_of": {"type": "string", "maxLength": 64},
                    "layer": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "include_core_blocks": {"type": "boolean", "default": true},
                    "include_vault": {"type": "boolean", "default": true},
                    "include_foresight": {"type": "boolean", "default": true},
                    "include_scenes": {"type": "boolean", "default": true},
                    "include_trajectories": {"type": "boolean", "default": true},
                    "max_candidates": {"type": "integer", "minimum": 1, "maximum": compiler::MAX_CANDIDATES_CAP, "default": compiler::DEFAULT_MAX_CANDIDATES},
                    "expand_neighbors": {"type": "boolean", "default": true},
                    "reader_profile": {"type": "string", "enum": ["small", "standard", "thinking", "auto"], "default": compiler::DEFAULT_READER_PROFILE},
                    "reader_model": {"type": "string", "maxLength": compiler::MAX_READER_MODEL_CHARS},
                    "max_per_episode": {"type": "integer", "minimum": 0},
                    "episode_decay": {"type": "number", "minimum": 0.01, "maximum": 1.0, "default": compiler::DEFAULT_EPISODE_DECAY},
                    "min_score_ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": compiler::DEFAULT_MIN_SCORE_RATIO},
                    "min_items": {"type": "integer", "minimum": 0, "default": compiler::DEFAULT_MIN_ITEMS},
                    "pack_format": {"type": "string", "enum": ["compact", "json", "markdown", "xml"], "default": "compact"},
                    "rerank_mode": {"type": "string", "enum": ["off", "rust_heuristic", "external", "combined"]},
                    "length_penalty_mode": {"type": "string", "enum": ["current_v04", "legacy_v032", "intent_gated"], "default": "current_v04"},
                    "exclude_hashes": {"type": "array", "maxItems": compiler::MAX_EXCLUDE_ITEMS, "items": {"type": "string", "minLength": compiler::MIN_EXCLUDE_HASH_PREFIX_LEN, "maxLength": 64}},
                    "exclude_texts": {"type": "array", "maxItems": compiler::MAX_EXCLUDE_ITEMS, "items": {"type": "string", "maxLength": compiler::MAX_EXCLUDE_TEXT_CHARS}},
                    "max_core_block_tokens": {"type": "integer", "minimum": 0, "maximum": compiler::MAX_TOKEN_BUDGET},
                    "temporal_mode": {"type": "string", "enum": ["current", "strict_valid_time", "known_at", "mixed_legacy"]},
                    "reinforcement_policy": {"type": "string", "enum": ["emitted_once", "no_implicit", "legacy_on_retrieve"]},
                    "speculative": {"type": "boolean"},
                    "occurrence_predicate": {"type": "string", "maxLength": 256},
                    "delivery_envelope":{"type":"boolean","default":false},"max_reader_tokens":{"type":"integer","minimum":1},"reserved_output_tokens":{"type":"integer","minimum":0},"item_token_counts":{"type":"object","additionalProperties":{"type":"integer","minimum":0}},
                    "context_window_tokens":{"type":"integer","minimum":1},"ctx_size":{"type":"integer","minimum":1},"adaptive_budget":{"type":"boolean","default":false},
                    "used_prompt_tokens":{"type":"integer","minimum":0},"generation_reserve":{"type":"integer","minimum":0},"reasoning_reserve":{"type":"integer","minimum":0},
                    "shared_reasoning_allowance":{"type":"boolean"},"evidence_budget_ceiling":{"type":"integer","minimum":1},
                    "max_envelope_bytes":{"type":"integer","minimum":1},
                    "nth_occurrence": {"type": "integer", "minimum": 1, "maximum": 1000}
                },
                "required": ["query"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_scenes",
            "description": "List, match, or deterministically rebuild hierarchical thematic memory scenes",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "rebuild"], "default": "list"},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "query": {"type": "string", "maxLength": search::MAX_QUERY_CHARS},
                    "temporal_window_secs": {"type": "integer", "minimum": 60, "maximum": 31536000},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100}
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_verify_ledger",
            "description": "Verify the audit chain, optionally against an external checkpoint",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "expected_head_hash":{"type":"string","minLength":64,"maxLength":64},
                    "expected_min_count":{"type":"integer","minimum":0}
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_foresight",
            "description": "Manage proactive foresight states: add, list, resolve, or match upcoming and entity-triggered items",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["add", "list", "resolve", "match", "expire"]},
                    "id": {"type": "integer", "minimum": 1},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "title": {"type": "string", "maxLength": scenes::MAX_FORESIGHT_TITLE_CHARS},
                    "description": {"type": "string", "maxLength": scenes::MAX_FORESIGHT_DESC_CHARS},
                    "trigger_entities": {"type": "array", "items": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS}, "maxItems": scenes::MAX_TRIGGER_ENTITIES},
                    "due_at": {"type": "string", "maxLength": 64},
                    "priority": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
                    "source_episode_id": {"type": "integer", "minimum": 1},
                    "status": {"type": "string", "enum": ["open", "resolved", "expired"]},
                    "note": {"type": "string", "maxLength": scenes::MAX_FORESIGHT_DESC_CHARS},
                    "query": {"type": "string", "maxLength": search::MAX_QUERY_CHARS},
                    "as_of": {"type": "string", "maxLength": 64},
                    "horizon_secs": {"type": "integer", "minimum": 0, "maximum": 31536000},
                    "auto_expire": {"type": "boolean", "default": false},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100}
                },
                "required": ["action"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_trajectories",
            "description": "Record procedural agent trajectories with Bayesian confidence updates or match relevant past workflows",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["record", "match", "list"]},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "task_pattern": {"type": "string", "maxLength": scenes::MAX_TRAJECTORY_PATTERN_CHARS},
                    "trigger_entities": {"type": "array", "items": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS}, "maxItems": scenes::MAX_TRIGGER_ENTITIES},
                    "steps": {"type": "array", "items": {"type": "string", "maxLength": scenes::MAX_TRAJECTORY_STEP_CHARS}, "maxItems": scenes::MAX_TRAJECTORY_STEPS},
                    "outcome": {"type": "string", "enum": ["success", "failure", "partial"], "default": "success"},
                    "lesson": {"type": "string", "maxLength": scenes::MAX_TRAJECTORY_LESSON_CHARS},
                    "query": {"type": "string", "maxLength": search::MAX_QUERY_CHARS},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100}
                },
                "required": ["action"],
                "additionalProperties": false
            }
        }),
    ])
}

/// The 5 essential everyday tools advertised when `mcp_profile = "lean"`.
pub const LEAN_MCP_TOOLS: &[&str] = &[
    "memory_compile_context",
    "memory_add_episode",
    "memory_foresight",
    "memory_trajectories",
    "memory_sleep",
];

/// Return the MCP tool catalog filtered for the configured `mcp_profile`.
///
/// `McpProfile::Full` advertises all tools (backwards-compatible default).
/// `McpProfile::Lean` advertises only the 5 essential everyday tools to reduce
/// tool-schema token overhead for smaller local LLMs. Direct `tools/call`
/// requests continue to dispatch all valid tools cleanly for compatibility.
pub fn tools_for_config(config: &Config) -> Value {
    match config.mcp_profile {
        McpProfile::Full => tool_catalog(config.max_payload_bytes),
        McpProfile::Lean => {
            let all = tools();
            let Some(arr) = all.as_array() else {
                return Value::Array(Vec::new());
            };
            let mut filtered = Vec::with_capacity(LEAN_MCP_TOOLS.len());
            for wanted in LEAN_MCP_TOOLS {
                if let Some(tool) = arr
                    .iter()
                    .find(|t| t.get("name").and_then(Value::as_str) == Some(*wanted))
                {
                    filtered.push(tool.clone());
                }
            }
            Value::Array(filtered)
        }
    }
}


/// Parse a JSON integer field tolerating exact integer-valued floats (e.g. `1000.0` -> `1000`),
/// while rejecting fractional floats (`10.5`), non-finite values, or negative numbers.
pub fn parse_json_u64_tolerant(val: &Value) -> Option<u64> {
    if let Some(u) = val.as_u64() {
        return Some(u);
    }
    let f = val.as_f64()?;
    if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= (u64::MAX as f64) {
        Some(f as u64)
    } else {
        None
    }
}

/// Parse a signed JSON integer field tolerating exact integer-valued floats (e.g. `3600.0` -> `3600`).
pub fn parse_json_i64_tolerant(val: &Value) -> Option<i64> {
    if let Some(i) = val.as_i64() {
        return Some(i);
    }
    let f = val.as_f64()?;
    if f.is_finite() && f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
        Some(f as i64)
    } else {
        None
    }
}

fn string<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("missing string {key}"))
}

// Metadata must be validated and committed with the row. Reuse the batch
// transaction and its identity checks, preserving the legacy single-row shape.
pub(crate) fn write_episode(config: &Config, mut raw: Value, extract: bool, mcp: bool) -> Result<Value> {
    if mcp && raw.get("source").is_none() { raw["source"] = json!("mcp"); }
    if ["event_time","event_order","event_id","producer_id","revision","chunk_pos",
        "role","source_ref","source_time_basis","facts"].iter().any(|k| raw.get(*k).is_some()) {
        ensure!(!extract && raw.get("facts").is_none(), "use batch for nested facts");
        let episode = serde_json::from_value(raw).context("invalid episode")?;
        let store = MemoryStore::open(&config.state_root)?;
        let emb = Embedder::new(config)?;
        let mut result = store.ingest_batch(&BatchIngestRequest{
            episodes:vec![episode], facts:vec![]
        },Some(&emb),&config.model)?;
        return Ok(result["episodes"][0].take());
    }
    add_episode_with_optional_extract(config, &serde_json::from_value(raw)?, extract)
}

pub(crate) fn add_episode_with_optional_extract(
    config: &Config,
    req: &NewEpisode,
    extract: bool,
) -> Result<Value> {
    let store = MemoryStore::open(&config.state_root)?;
    let embedder = Embedder::new(config).ok();
    let ep = store.add_episode_with_embedder(req, embedder.as_ref(), &config.model)?;
    let mut out = serde_json::to_value(&ep)?;
    if extract {
        let mut extracted_facts = Vec::new();
        if let Some(candidates) = cognitive::extract_facts_from_episode(config, &ep.title, &ep.content)
        {
            for cand in candidates {
                let fact_req = NewFact {
                    episode_id: ep.id,
                    statement: cand.statement,
                    confidence: cand.confidence,
                    subject: cand.subject,
                    predicate: cand.predicate,
                    object: cand.object,
                    aliases: cand.aliases,
                    ..Default::default()
                };
                if let Ok(created) =
                    store.add_fact_with_embedder(&fact_req, embedder.as_ref(), &config.model)
                {
                    extracted_facts.push(serde_json::to_value(created)?);
                }
            }
        }
        if let Some(obj) = out.as_object_mut() {
            obj.insert("extracted_facts".to_string(), Value::Array(extracted_facts));
        }
    }
    Ok(out)
}

fn attach_memory_search(
    config: &Config,
    embedder: &Embedder,
    query: &str,
    args: &Value,
    limit: usize,
    resp: &mut Value,
) -> Result<()> {
    let layer = args
        .get("layer")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let corpus = args
        .get("corpus")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let explicit_as_of = args
        .get("as_of")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let auto_temporal = args
        .get("auto_temporal")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let expand_neighbors = args
        .get("expand_neighbors")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Some(l) = layer {
        memory::validate_label(l, "layer")?;
    }
    if let Some(c) = corpus {
        memory::validate_label(c, "corpus")?;
    }
    let temporal_hint = cognitive::parse_temporal_hint(query);
    let as_of_canon = if let Some(ts) = explicit_as_of {
        Some(memory::validate_timestamp(ts, "as_of")?)
    } else if auto_temporal {
        temporal_hint.as_ref().map(|h| h.as_of.clone())
    } else {
        None
    };
    let as_of = as_of_canon.as_deref();
    let store = MemoryStore::open(&config.state_root)?;
    let query_vector = if args.get("mode").and_then(Value::as_str) != Some("lexical") && store.has_vectors()? {
        if let Some(cached) = embedder.cached_query_vector(query) {
            Some(cached)
        } else if embedder.has_endpoints() {
            embedder.embed_query(query, None).ok().flatten()
        } else {
            None
        }
    } else {
        None
    };

    let rerank_mode_override: Option<crate::config::RerankMode> = args
        .get("rerank_mode")
        .map(|v| {
            serde_json::from_value::<crate::config::RerankMode>(v.clone())
                .map_err(|_| anyhow::anyhow!("invalid rerank_mode"))
        })
        .transpose()?;
    let rerank_enabled = config.effective_rerank_mode(rerank_mode_override)
        != crate::config::RerankMode::Off
        && config.rerank_blend_weight() > 0.0;
    let fetch_limit = if rerank_enabled {
        let target = config
            .rerank_candidates
            .unwrap_or(crate::rerank::DEFAULT_SEARCH_RERANK_CANDIDATES)
            .clamp(1, crate::rerank::MAX_RERANK_CANDIDATES);
        target.max(limit).min(crate::rerank::MAX_RERANK_CANDIDATES)
    } else {
        limit
    };

    let query_model = query_vector.as_ref().map(|_| embedder.model());
    let memory_out = store.search_records_hybrid_detailed(
        query,
        query_vector.as_deref(),
        query_model,
        layer,
        corpus,
        as_of,
        fetch_limit,
    )?;
    let stage1_truncated = memory_out.truncated_by_limit_count;
    let mem_fallback = memory_out.fallback_reason.is_some();
    // A generated query vector is not vector retrieval. LexicalFallback means
    // memory found no compatible vector space and stayed on FTS.
    let memory_used_vectors = matches!(
        memory_out.vector_status,
        memory::VectorSearchStatus::DiskAnn
            | memory::VectorSearchStatus::RamAnn
            | memory::VectorSearchStatus::ExactScan
    );
    let mut mem_hits = memory_out.hits;

    crate::rerank::prune_episode_stubs_with_facts(&mut mem_hits, as_of);
    let (mut mem_hits, memory_reranked) = crate::rerank::rerank_and_blend_memory_hits_with_mode(
        config,
        query,
        mem_hits,
        rerank_mode_override,
    );
    let post_rerank_truncated = mem_hits.len().saturating_sub(limit);
    mem_hits.truncate(limit);

    if expand_neighbors {
        for hit in &mut mem_hits {
            if hit.get("record_type").and_then(Value::as_str) == Some("fact")
                && let Some(fid) = hit.get("id").and_then(Value::as_i64)
                && let Some(ep_id) = hit.get("episode_id").and_then(Value::as_i64)
                && let Ok((prev, next)) =
                    store.episode_neighbor_facts(ep_id, fid, layer, corpus, as_of)
                && let Some(obj) = hit.as_object_mut()
            {
                if let Some(p) = prev {
                    obj.insert("context_before".into(), json!(p.statement));
                }
                if let Some(n) = next {
                    obj.insert("context_after".into(), json!(n.statement));
                }
            }
        }
    }

    let audit_query = if crate::redaction::check_secrets(query).is_err() {
        "[REDACTED QUERY]"
    } else {
        query
    };
    let _ = store.record_audit(
        "search",
        layer.unwrap_or("all"),
        corpus.unwrap_or("all"),
        "query",
        &format!("Search '{}' ({} memory records)", audit_query, mem_hits.len()),
    );
    if let Some(obj) = resp.as_object_mut() {
        if !mem_hits.is_empty() {
            obj.insert("why_empty".to_string(), Value::Null);
            let mut chips = obj
                .get("cite_chips")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for h in &mem_hits {
                if let Some(cit) = h.get("citation").and_then(Value::as_str) {
                    chips.push(json!({
                        "citation": cit,
                        "layer": h.get("layer").and_then(Value::as_str).unwrap_or("agent_memory"),
                        "corpus": h.get("corpus").and_then(Value::as_str).unwrap_or("default"),
                        "kind": h.get("record_type").and_then(Value::as_str).unwrap_or("episode")
                    }));
                }
            }
            obj.insert("cite_chips".to_string(), Value::Array(chips));
        }
        let vault_has_results = obj
            .get("results")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        let has_any_hits = vault_has_results || !mem_hits.is_empty();

        let mut completeness: crate::completeness::CompletenessReport = obj
            .get("completeness")
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        if has_any_hits {
            // Clear vault-only scope exclusions when in-scope memory hits succeeded.
            completeness
                .exclusion_reasons
                .retain(|r| r != "scope_filter");
            if completeness.exclusion_reasons.is_empty() {
                completeness.excluded_count = 0;
            }
        }
        completeness.degraded |= mem_fallback;
        completeness.budget_displaced_count = completeness
            .budget_displaced_count
            .saturating_add(stage1_truncated.max(post_rerank_truncated));

        if let Ok((scope_excl, temporal_excl, withdrawn_excl, superseded_store)) =
            store.diagnose_query_exclusions(query, layer, corpus, as_of, false, !has_any_hits)
        {
            completeness.add_exclusion("withdrawn", withdrawn_excl);
            completeness.add_exclusion("temporal_filter", temporal_excl);
            if !has_any_hits {
                completeness.add_exclusion("scope_filter", scope_excl);
            }
            completeness.add_contradiction("superseded_in_store", superseded_store);

            if !has_any_hits {
                if withdrawn_excl > 0 {
                    obj.insert("why_empty".to_string(), json!("excluded_withdrawn"));
                } else if temporal_excl > 0 {
                    obj.insert("why_empty".to_string(), json!("excluded_as_of"));
                } else if scope_excl > 0 {
                    obj.insert("why_empty".to_string(), json!("excluded_by_scope"));
                } else if superseded_store > 0 {
                    obj.insert("why_empty".to_string(), json!("all_superseded"));
                }
            }
        }

        let mut cand_fids: Vec<i64> = Vec::new();
        let mut covered_by_ep: std::collections::BTreeMap<i64, std::collections::BTreeSet<i64>> =
            std::collections::BTreeMap::new();
        let mut whole_eps: std::collections::HashSet<i64> = std::collections::HashSet::new();
        let mut sup_hits = 0usize;
        type InMemCompletenessItem = (
            String,
            String,
            String,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
        );
        let mut in_mem_items: Vec<InMemCompletenessItem> = Vec::new();

        for h in &mem_hits {
            let rtype = h
                .get("record_type")
                .and_then(Value::as_str)
                .unwrap_or("fact");
            let rec_id = h.get("id").and_then(Value::as_i64).unwrap_or(0);
            let cit = h
                .get("citation")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let exc = h
                .get("excerpt")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if h.get("status").and_then(Value::as_str) == Some("superseded") {
                sup_hits += 1;
            }
            let hit_layer = h
                .get("layer")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let hit_corpus = h
                .get("corpus")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if rtype == "episode" && rec_id > 0 {
                whole_eps.insert(rec_id);
                in_mem_items.push((
                    format!("episode:{rec_id}"),
                    "episode".to_string(),
                    cit,
                    exc,
                    Some(format!("episode:{rec_id}")),
                    hit_corpus,
                    hit_layer,
                ));
            } else if rtype == "fact" && rec_id > 0 {
                cand_fids.push(rec_id);
                let ep_opt = h.get("episode_id").and_then(Value::as_i64);
                if let Some(eid) = ep_opt {
                    covered_by_ep.entry(eid).or_default().insert(rec_id);
                }
                in_mem_items.push((
                    format!("fact:{rec_id}"),
                    "fact".to_string(),
                    cit,
                    exc,
                    ep_opt.map(|eid| format!("episode:{eid}")),
                    hit_corpus,
                    hit_layer,
                ));
            }
        }
        completeness.add_contradiction("superseded_candidates", sup_hits);
        if let Ok(tc) = store.count_conflicting_candidate_triples(&cand_fids) {
            completeness.add_contradiction("conflicting_active_triples", tc);
        }
        if as_of.is_none() {
            let resolved = store
                .list_resolved_supersessions_for_pack(&cand_fids)
                .unwrap_or_default();
            completeness.apply_resolved_supersessions(resolved, has_any_hits);
        }

        let empty_joined = std::collections::BTreeMap::new();
        completeness.partial_containers.extend(
            crate::completeness::detect_in_memory_partial_spans(
                in_mem_items.iter().map(|(id, kind, cit, txt, ep, corp, lay)| {
                    (
                        id.as_str(),
                        kind.as_str(),
                        cit.as_str(),
                        txt.as_str(),
                        ep.as_deref(),
                        corp.as_deref(),
                        lay.as_deref(),
                    )
                }),
                &empty_joined,
            ),
        );
        let db_partials = store.diagnose_partial_containers(
            &covered_by_ep,
            &whole_eps,
            layer,
            corpus,
            as_of,
            false,
        ).unwrap_or_default();
        completeness.partial_containers.extend(db_partials.spans);
        if layer.is_some() || corpus.is_some() {
            let selected_texts: Vec<&str> =
                in_mem_items.iter().map(|(_, _, _, txt, _, _, _)| txt.as_str()).collect();
            let probe_cross = crate::completeness::should_run_cross_scope_probe(
                layer,
                corpus,
                query,
                selected_texts.iter().copied(),
                !has_any_hits,
            );
            if probe_cross
                && let Ok((scopes, total_other)) = store.diagnose_other_matching_scopes(
                    crate::memory::CrossScopeProbeInput {
                        query,
                        layer,
                        corpus,
                        as_of,
                        strict_valid_time: false,
                        selected_texts: &selected_texts,
                        selected_empty: !has_any_hits,
                    },
                )
            {
                crate::completeness::apply_cross_scope_exclusion(
                    &mut completeness,
                    scopes,
                    total_other,
                );
            }
        }
        completeness.finalize(has_any_hits);
        let search_faux_budget = limit.saturating_mul(96).max(256);
        crate::completeness::apply_scoped_recovery_hints(
            &mut completeness,
            search_faux_budget,
            0,
            &db_partials.source_calls,
        );

        if (memory_used_vectors && obj.get("mode").and_then(Value::as_str) == Some("keyword-only"))
            || (!mem_hits.is_empty() && obj.get("mode").and_then(Value::as_str) == Some("vector-only"))
        {
            obj.insert("mode".to_string(), json!("hybrid"));
        }
        obj.insert("memory_reranked".to_string(), Value::Bool(memory_reranked));
        obj.insert(
            "inferred_as_of".to_string(),
            temporal_hint
                .map(|h| Value::String(h.as_of))
                .unwrap_or(Value::Null),
        );
        obj.insert("memory_records".to_string(), Value::Array(mem_hits));
        obj.insert(
            "completeness".to_string(),
            serde_json::to_value(completeness).unwrap_or(Value::Null),
        );
    }
    Ok(())
}

pub fn call(config: &Config, name: &str, args: &Value) -> Result<Value> {
    call_with_build(config, name, args, index::build)
}

pub(crate) fn call_with_build(
    config: &Config,
    name: &str,
    args: &Value,
    build: fn(&Config) -> Result<index::Index>,
) -> Result<Value> {
    config.validate()?;
    let limit = args
        .get("limit")
        .and_then(parse_json_u64_tolerant)
        .unwrap_or(20)
        .clamp(1, 100) as usize;
    match name {
        "memory_expand_span" => {
            let req = serde_json::from_value(args.clone()).context("invalid expand_span arguments")?;
            Ok(serde_json::to_value(MemoryStore::open(&config.state_root)?.expand_span(&req)?)?)
        }
        "memory_recall_occurrences" => {
            let req = serde_json::from_value(args.clone())
                .context("invalid occurrence recall arguments")?;
            Ok(serde_json::to_value(
                MemoryStore::open(&config.state_root)?.recall_occurrences(&req)?,
            )?)
        }
        "read_page" => {
            let path = string(args, "path")?;
            let text = String::from_utf8(index::read_bounded(
                index::open_page(&config.vault_root, path, false)?,
                config.max_page_bytes,
            )?)?;
            Ok(
                json!({"path":path,"text":text,"citation":format!("{path}:1-{}",text.lines().count().max(1))}),
            )
        }
        "append_log" => {
            let path = string(args, "path")?;
            let relative = path
                .strip_prefix("Notes/History/")
                .context("append restricted to Notes/History")?;
            ensure!(
                !relative.contains('/') && !relative.contains('\\'),
                "history filename required"
            );
            index::member(&config.vault_root, path)?;
            let text = string(args, "text")?;
            ensure!(
                !text.is_empty() && text.len() <= 65536,
                "log text must be 1..65536 bytes"
            );
            let mut file = index::open_page(&config.vault_root, path, true)?;
            file.lock_exclusive()?;
            writeln!(file, "\n## {}\n{}", chrono::Utc::now().to_rfc3339(), text)?;
            file.sync_all()?;
            // The append has committed; report index freshness separately if rebuilding fails.
            let indexed = build(config).is_ok();
            Ok(json!({"path":path,"appended":true,"indexed":indexed}))
        }
        "search" => {
            let query = string(args, "query")?;
            search::validate_query(query)?;
            let kind = args
                .get("kind")
                .map(|v| {
                    serde_json::from_value::<search::KindFilter>(v.clone())
                        .map_err(|_| anyhow::anyhow!("invalid search kind"))
                })
                .transpose()?
                .unwrap_or_default();
            let layer = args
                .get("layer")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let corpus = args
                .get("corpus")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let rerank_mode = args
                .get("rerank_mode")
                .map(|v| {
                    serde_json::from_value::<crate::config::RerankMode>(v.clone())
                        .map_err(|_| anyhow::anyhow!("invalid rerank_mode"))
                })
                .transpose()?;
            let mode = args.get("mode").map(|v| serde_json::from_value::<search::SearchMode>(v.clone()).map_err(|_| anyhow::anyhow!("invalid search mode"))).transpose()?.unwrap_or_default();
            let opts = search::SearchOptions {
                kind,
                mode,
                layer,
                corpus,
                rerank_mode,
            };
            let index =
                index::load_shared(config).or_else(|_| build(config).map(std::sync::Arc::new))?;
            let embedder = Embedder::new(config)?;
            let mut resp =
                search::search_with_config(&index, config, &embedder, query, limit, &opts)?;
            attach_memory_search(config, &embedder, query, args, limit, &mut resp)?;
            Ok(resp)
        }
        "memory_layers" => {
            let store = MemoryStore::open(&config.state_root)?;
            let layers = store.list_layers()?;
            Ok(json!({"layers": layers}))
        }
        "memory_store_payload" => {
            let req = serde::Deserialize::deserialize(args)
                .map_err(|_| anyhow::anyhow!("invalid payload arguments"))?;
            let store = MemoryStore::open_with_config(config)?;
            Ok(serde_json::to_value(store.store_payload(&req)?)?)
        }
        "memory_upload_payload_chunk" => {
            let req: crate::payload_upload::PayloadUploadChunkRequest =
                serde_json::from_value(args.clone())
                    .map_err(|_| anyhow::anyhow!("invalid chunked upload arguments"))?;
            let store = MemoryStore::open_with_config(config)?;
            Ok(serde_json::to_value(store.upload_payload_chunk(config, &req)?)?)
        }
        "memory_read_payload_span" => {
            let req = serde::Deserialize::deserialize(args)
                .map_err(|_| anyhow::anyhow!("invalid payload span arguments"))?;
            let store = MemoryStore::open_with_config(config)?;
            Ok(serde_json::to_value(store.read_payload_span(&req)?)?)
        }
        "memory_add_episode" => {
            let extract = args
                .get("extract")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            write_episode(config, args.clone(), extract, true)
        }
        "memory_add_fact" => {
            let req: NewFact =
                serde_json::from_value(args.clone()).context("invalid fact arguments")?;
            let store = MemoryStore::open(&config.state_root)?;
            let embedder = Embedder::new(config).ok();
            let fact = store.add_fact_with_embedder(&req, embedder.as_ref(), &config.model)?;
            Ok(serde_json::to_value(fact)?)
        }
        "memory_consolidate" => {
            let layer = args
                .get("layer")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let corpus = args
                .get("corpus")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let apply = args.get("apply").and_then(Value::as_bool).unwrap_or(false);
            let store = MemoryStore::open(&config.state_root)?;
            store.consolidate(layer, corpus, apply)
        }
        "memory_sleep" => {
            let store = MemoryStore::open(&config.state_root)?;
            if MaintenancePassRequest::requested_by_sleep_args(args) {
                let req = MaintenancePassRequest::from_sleep_args(args);
                return Ok(serde_json::to_value(store.run_maintenance_pass(&req)?)?);
            }
            let layer = args
                .get("layer")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let corpus = args
                .get("corpus")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let apply = args.get("apply").and_then(Value::as_bool).unwrap_or(false);
            let safe = args.get("safe").and_then(Value::as_bool).unwrap_or(false);
            let preview_only = args.get("preview_only").and_then(Value::as_bool).unwrap_or(false);
            let embedder = Embedder::new(config).ok();
            store.sleep_consolidate_with_policy(
                config,
                embedder.as_ref(),
                layer,
                corpus,
                apply,
                crate::memory::SleepPolicy { safe, preview_only },
            )
        }
        "memory_block_get" => {
            let namespace = args
                .get("namespace")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let block_key = args
                .get("block_key")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let store = MemoryStore::open(&config.state_root)?;
            if let (Some(ns), Some(key)) = (namespace, block_key) {
                let block = store.get_memory_block(ns, key)?;
                let blocks: Vec<_> = block.iter().cloned().collect();
                Ok(json!({"block": block, "blocks": blocks}))
            } else {
                let blocks = store.list_memory_blocks(namespace, block_key)?;
                Ok(json!({"blocks": blocks}))
            }
        }
        "memory_block_set" => {
            let req: UpsertMemoryBlock =
                serde_json::from_value(args.clone()).context("invalid memory block arguments")?;
            let store = MemoryStore::open(&config.state_root)?;
            let block = store.set_memory_block(&req)?;
            Ok(serde_json::to_value(block)?)
        }
        "memory_ingest_batch" => {
            let req: BatchIngestRequest =
                serde_json::from_value(args.clone()).context("invalid batch ingest arguments")?;
            let store = MemoryStore::open(&config.state_root)?;
            let embedder = Embedder::new(config).ok();
            store.ingest_batch(&req, embedder.as_ref(), &config.model)
        }
        "memory_compile_context" => {
            let mut req: compiler::CompileRequest = serde_json::from_value(args.clone())
                .context("invalid context compile arguments")?;
            if args.get("pack_format").is_none()
                && let Some(fmt) = config.effective_default_pack_format()
            {
                req.pack_format = fmt;
            }
            ensure!(args.get("strict_envelope_budget").is_none(),"use max_envelope_bytes for a serialized payload limit");
            let envelope = args.get("delivery_envelope").map(|v| v.as_bool().context("expected boolean")).transpose()?.unwrap_or(false);
            let cap = args.get("max_envelope_bytes").map(|v| v.as_u64().context("expected byte limit")).transpose()?;
            ensure!(envelope || cap.is_none(),"byte limit requires delivery_envelope");
            crate::prefix_cache::apply_request_prefix_cache_mode(&mut req);
            // Bounded probes are read-only. Never credit an undeliverable result.
            if envelope { req.speculative = true; req.pack_format=compiler::PackFormat::Compact; }
            let resp = compiler::compile_context_with_build(config, &req, build)?;
            if !envelope { return Ok(serde_json::to_value(resp)?); }
            let value=json!({"compiled_text":resp.compiled_text,"citation_map":resp.citation_map,
                "omitted_support":resp.omitted_support,"tokens_used":resp.tokens_used,"token_budget":resp.token_budget,
                "degraded":resp.retrieval["degraded"],"why_empty":resp.why_empty,"completeness":resp.completeness});
            if let Some(max)=cap {
                ensure!(serde_json::to_vec(&value)?.len() as u64<=max,"ENVELOPE_TOO_LARGE");
            }
            Ok(value)
        }
        "memory_verify_ledger" => {
            let store = MemoryStore::open(&config.state_root)?;
            let check: crate::ledger::Checkpoint = serde_json::from_value(args.clone())?;
            check.verify(&store)
        }
        "memory_scenes" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("list");
            let corpus = args
                .get("corpus")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let store = MemoryStore::open(&config.state_root)?;
            match action {
                "rebuild" => {
                    let window = args
                        .get("temporal_window_secs")
                        .and_then(parse_json_i64_tolerant)
                        .unwrap_or(scenes::DEFAULT_TEMPORAL_WINDOW_SECS);
                    let report = scenes::rebuild_scenes(store.connection(), corpus, window)?;
                    let _ = store.record_audit(
                        "scenes_rebuild",
                        "all",
                        corpus.unwrap_or("all"),
                        "scenes",
                        &format!("Rebuilt {} scene(s)", report.scenes_rebuilt),
                    );
                    Ok(serde_json::to_value(report)?)
                }
                "list" => {
                    let query = args
                        .get("query")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty());
                    if let Some(q_str) = query {
                        let matches =
                            scenes::match_scenes(store.connection(), q_str, corpus, limit)?;
                        let items: Vec<_> = matches.iter().map(|m| m.scene.clone()).collect();
                        Ok(json!({"scenes": items, "matches": matches}))
                    } else {
                        let items = scenes::list_scenes(store.connection(), corpus, limit)?;
                        Ok(json!({"scenes": items}))
                    }
                }
                _ => bail!("invalid memory_scenes action"),
            }
        }
        "memory_foresight" => {
            let action = string(args, "action")?;
            let store = MemoryStore::open(&config.state_root)?;
            match action {
                "add" => {
                    let req: NewForesightState = serde_json::from_value(args.clone())
                        .context("invalid foresight arguments")?;
                    let item = scenes::add_foresight(store.connection(), &req)?;
                    let _ = store.record_audit(
                        "foresight_add",
                        "all",
                        &item.corpus,
                        &format!("foresight:{}", item.id),
                        &item.title,
                    );
                    Ok(serde_json::to_value(item)?)
                }
                "list" => {
                    let corpus = args
                        .get("corpus")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let status = args
                        .get("status")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let items =
                        scenes::list_foresight(store.connection(), corpus, status, limit)?;
                    Ok(json!({"foresight": items}))
                }
                "resolve" => {
                    let id = args
                        .get("id")
                        .and_then(parse_json_i64_tolerant)
                        .context("missing integer id")?;
                    let note = args
                        .get("note")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let item = scenes::resolve_foresight(store.connection(), id, note)?;
                    let _ = store.record_audit(
                        "foresight_resolve",
                        "all",
                        &item.corpus,
                        &format!("foresight:{}", item.id),
                        &format!("Resolved foresight:{}", item.id),
                    );
                    Ok(serde_json::to_value(item)?)
                }
                "match" => {
                    let query = args.get("query").and_then(Value::as_str).unwrap_or("");
                    let as_of = args
                        .get("as_of")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let corpus = args
                        .get("corpus")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let horizon_secs = args
                        .get("horizon_secs")
                        .and_then(parse_json_i64_tolerant)
                        .unwrap_or(scenes::DEFAULT_FORESIGHT_HORIZON_SECS);
                    if args.get("auto_expire").and_then(Value::as_bool).unwrap_or(false) {
                        bail!("auto_expire is not allowed on read-only match; use action=expire with an explicit corpus");
                    }
                    let matches = scenes::query_active_foresight_with_options(
                        store.connection(),
                        query,
                        as_of,
                        corpus,
                        limit,
                        horizon_secs,
                        false,
                    )?;
                    let items: Vec<_> = matches.iter().map(|m| m.foresight.clone()).collect();
                    Ok(json!({"foresight": items, "matches": matches}))
                }
                "expire" => {
                    let corpus = string(args, "corpus")?.trim();
                    if corpus.is_empty() {
                        bail!("corpus is required for action=expire");
                    }
                    let expired = scenes::expire_overdue_foresight(
                        store.connection(),
                        None,
                        Some(corpus),
                    )?;
                    let _ = store.record_audit(
                        "foresight_expire",
                        "all",
                        corpus,
                        "foresight",
                        &format!("Expired {expired} overdue foresight state(s) in corpus '{corpus}'"),
                    );
                    Ok(json!({"corpus": corpus, "expired_count": expired}))
                }
                _ => bail!("invalid memory_foresight action"),
            }
        }
        "memory_trajectories" => {
            let action = string(args, "action")?;
            let store = MemoryStore::open(&config.state_root)?;
            match action {
                "record" => {
                    let req: RecordTrajectoryRequest = serde_json::from_value(args.clone())
                        .context("invalid trajectory arguments")?;
                    let traj = scenes::record_trajectory(store.connection(), &req)?;
                    let _ = store.record_audit(
                        "trajectory_record",
                        "procedural",
                        &traj.corpus,
                        &format!("trajectory:{}", traj.id),
                        &traj.task_pattern,
                    );
                    Ok(serde_json::to_value(traj)?)
                }
                "match" => {
                    let query = args.get("query").and_then(Value::as_str).unwrap_or("");
                    let corpus = args
                        .get("corpus")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    if query.trim().is_empty() {
                        let items = scenes::list_trajectories(store.connection(), corpus, limit)?;
                        Ok(json!({"trajectories": items, "matches": []}))
                    } else {
                        let matches =
                            scenes::match_trajectories(store.connection(), query, corpus, limit)?;
                        let items: Vec<_> =
                            matches.iter().map(|m| m.trajectory.clone()).collect();
                        Ok(json!({"trajectories": items, "matches": matches}))
                    }
                }
                "list" => {
                    let corpus = args
                        .get("corpus")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let items = scenes::list_trajectories(store.connection(), corpus, limit)?;
                    Ok(json!({"trajectories": items}))
                }
                _ => bail!("invalid memory_trajectories action"),
            }
        }
        "backlinks" | "recent_changes" => {
            let index =
                index::load_shared(config).or_else(|_| build(config).map(std::sync::Arc::new))?;
            match name {
                "backlinks" => {
                    let path = string(args, "path")?;
                    index::member(&config.vault_root, path)?;
                    let results: Vec<_> = index.edges.iter().filter(|e|e.target==path).map(|e|json!({"path":e.source,"citation":format!("{}:{}-{}",e.source,e.line,e.line),"edge":e})).collect();
                    Ok(json!({"results":results}))
                }
                _ => {
                    let mut pages: Vec<_> = index
                        .pages
                        .iter()
                        .filter(|p| p.kind == crate::chunk::Kind::Vault)
                        .collect();
                    pages.sort_by(|a, b| b.modified.cmp(&a.modified).then(a.path.cmp(&b.path)));
                    Ok(
                        json!({"results":pages.into_iter().take(limit).map(|p|json!({"path":p.path,"modified":p.modified,"citation":format!("{}:1-{}",p.path,p.text.lines().count().max(1))})).collect::<Vec<_>>()}),
                    )
                }
            }
        }
        _ => bail!("unknown tool"),
    }
}

fn append_line_number_chunk_tip(text: &mut String, value: &Value, args: &Value, max: i64) {
    use std::fmt::Write;
    let Some(start) = args.get("chunk_start").and_then(Value::as_i64) else {
        return;
    };
    if start <= max {
        return;
    }
    let Some(lines) = value["total_lines"].as_u64() else {
        return;
    };
    let Some(map) = value["chunk_line_map"].as_array() else {
        return;
    };
    if start < 1 || start > lines as i64 {
        return;
    }
    let line = start as usize;
    let Some(entry) = map.iter().find(|entry| {
        entry["line_start"]
            .as_u64()
            .is_some_and(|ls| line >= ls as usize)
            && entry["line_end"]
                .as_u64()
                .is_some_and(|le| line <= le as usize)
    }) else {
        return;
    };
    let chunk_pos = entry["chunk_pos"].as_i64().unwrap_or(start);
    let ls = entry["line_start"].as_u64().unwrap_or(0);
    let le = entry["line_end"].as_u64().unwrap_or(0);
    let _ = write!(
        text,
        "\nTip: requested value {start} looks like a line number; line {start} is in chunk_pos {chunk_pos} (lines {ls}..={le}). Call memory_expand_span with chunk_start={chunk_pos}, chunk_end={chunk_pos}."
    );
}

fn span_preview(value: &Value, args: &Value) -> String {
    use std::fmt::Write;
    let chunks = value["chunks"].as_array().expect("serialized span chunks");
    let mut text = format!(
        "Span {}. Returned {} of {} active chunks. Missing positions {}. Withdrawn positions {}.",
        value["completeness_status"].as_str().unwrap_or_default(),
        chunks.len(),
        value["total_known_chunks"],
        value["missing_chunk_positions"],
        value["withdrawn_chunk_positions"],
    );
    if let Some(max) = value["max_chunk_pos"].as_i64() {
        let _ = write!(text, "\nValid chunk range 0..={max}");
        if let Some(lines) = value["total_lines"].as_u64() {
            let _ = write!(text, " ({lines} lines)");
        }
        text.push('.');
        append_line_number_chunk_tip(&mut text, value, args, max);
    }
    for chunk in chunks {
        let body = chunk["content"].as_str().unwrap_or_default();
        let end = body.char_indices().nth(240).map_or(body.len(), |(i, _)| i);
        let _ = write!(text, "\nChunk {}\n{}", chunk["chunk_pos"], compiler::sanitize_span_preview(&body[..end]));
        if end < body.len() {
            text.push_str("...");
        }
    }
    text
}

pub fn dispatch(config: &Config, request: &Value) -> Option<Value> {
    let id = request.get("id")?.clone();
    let method = request.get("method").and_then(Value::as_str).unwrap_or("");
    let result = match method {
        "initialize" => {
            json!({"protocolVersion":"2024-11-05","capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"crew-vault-mcp","version":env!("CARGO_PKG_VERSION")}})
        }
        "ping" => json!({}),
        "tools/list" => json!({"tools":tools_for_config(config)}),
        "tools/call" => {
            let params = &request["params"];
            let outcome = call(
                config,
                params["name"].as_str().unwrap_or(""),
                &params["arguments"],
            );
            match outcome {
                Ok(value) if params["name"] == "memory_expand_span" => {
                    let preview = span_preview(&value, &params["arguments"]);
                    json!({"structuredContent":value,"content":[{"type":"text","text":preview}],"isError":false})
                }
                Ok(value) if params["name"] == "memory_recall_occurrences" => {
                    let summary = value["chronology_summary"]
                        .as_str()
                        .unwrap_or("Occurrence recall complete.")
                        .to_string();
                    json!({"structuredContent":value,"content":[{"type":"text","text":summary}],"isError":false})
                }
                Ok(value) => {
                    json!({"content":[{"type":"text","text":value.to_string()}],"isError":false})
                }
                Err(error) => {
                    crate::log::error("mcp", format_args!("MCP tool failed: {error:#}"));
                    let msg = if error.to_string()=="ENVELOPE_TOO_LARGE" {
                        "ENVELOPE_TOO_LARGE"
                    } else if memory::is_redaction_blocked(&error).is_some() {
                        "REDACTION_BLOCKED: Content blocked by secret redaction policy."
                    } else if memory::is_version_conflict(&error).is_some() {
                        "VERSION_CONFLICT: Memory block version mismatch."
                    } else {
                        "TOOL_FAILED: Unable to complete tool request."
                    };
                    json!({"content":[{"type":"text","text":msg}],"isError":true})
                }
            }
        }
        _ => {
            return Some(
                json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Method not found"}}),
            );
        }
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}

#[cfg(test)]
mod stdio_limit_tests {
    use super::{stdio_extended_read_must_abort, stdio_line_qualifies_for_payload_body};

    #[test]
    fn no_stdio_tool_calls_qualify_for_extended_payload_reads() {
        assert!(!stdio_line_qualifies_for_payload_body(
            r#"{"method":"tools/call","params":{"name":"memory_store_payload","arguments":{"title":"t","content":"abc"}}}"#
                .as_bytes(),
        ));
        assert!(!stdio_line_qualifies_for_payload_body(
            r#"{"method":"tools/call","params":{"name":"memory_upload_payload_chunk","arguments":{"op":"append","data":"x"}}}"#
                .as_bytes(),
        ));
        assert!(stdio_extended_read_must_abort(
            br#"{"method":"tools/call","params":{"name":"memory_store_payload","name":"search","arguments":{"query":"x"}}}"#,
        ));
    }

    #[test]
    fn oversized_stdio_line_never_permitted() {
        use super::oversized_stdio_line_permitted;
        use serde_json::json;

        assert!(!oversized_stdio_line_permitted(&json!({
            "method":"tools/call","params":{"name":"memory_store_payload","arguments":{}}
        })));
    }
}
