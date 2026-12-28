#!/usr/bin/env python3
"""Transparent OpenAI proxy v3 with full telemetry, configurable binary, and isolated Wave 2 ablation toggles.

All Wave 2 flags default to exact v2 behavior when omitted.
Zero hardcoded benchmark filenames or task-specific strings; stdlib only.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import hmac
import http.client
import inspect
import json
import math
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    from .reader_state import ReaderStateConflictError, ResolvedReaderState, resolve_reader_state
except ImportError:
    from reader_state import ReaderStateConflictError, ResolvedReaderState, resolve_reader_state

DEFAULT_TAIL_MSGS = 8
DEFAULT_COMPILE_BUDGET = 1200
DEFAULT_CHUNK_SIZE = 3500
DEFAULT_MAX_INGEST_CHARS = 1_048_576
DEFAULT_QUERY_MAX_CHARS = 2000
DEFAULT_PRESSURE_RATIO = 0.65
DEFAULT_GEN_HEADROOM_RATIO = 0.25
DEFAULT_SPILLOVER_CHARS = 2400
DEFAULT_TOOL_CHUNK_CHARS = 800
DEFAULT_MAX_TOOL_ARCHIVE_CHARS = 8 * 1024 * 1024

_SUPERSESSION_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:ignore|disregard|forget|drop|cancel|abort|abandon|scrap)\s+(?:the\s+)?(?:previous|prior|earlier|original|initial|above|first)\s+(?:task|request|instruction|instructions|prompt|objective|goal|plan)"
    r"|(?:supersede|supersedes|superseded|replace|replaces|replacing|override|overrides)\s+(?:the\s+)?(?:previous|prior|earlier|original|initial|above|first)\s+(?:task|request|instruction|instructions|prompt|objective|goal|plan)"
    r"|instead\s*,\s*(?:do|switch\s+to|focus\s+on|work\s+on|ignore)"
    r")\b"
    # A trailing word boundary never matches after ":" followed by a space, so
    # the colon form is a separate alternative without the closing boundary.
    r"|\b(?:new|different|updated)\s+(?:task|objective|request|assignment)\s*:"
)
# Server-side cap applied by MemoryStore::list_episodes (newest rows first).
EPISODE_LIST_SERVER_CAP = 200


def _split_line_aligned_chunks(text: str, max_chars: int) -> list[str]:
    """Split oversized text into newline-aligned chunks bounded by max_chars."""
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if len(line) > max_chars:
            if cur:
                chunks.append("".join(cur))
                cur, cur_len = [], 0
            for i in range(0, len(line), max_chars):
                chunks.append(line[i : i + max_chars])
            continue
        if cur and cur_len + len(line) > max_chars:
            chunks.append("".join(cur))
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += len(line)
    if cur:
        chunks.append("".join(cur))
    return chunks


def _extract_source_ids(items: Any) -> list[str]:
    out: list[str] = []
    if not isinstance(items, list):
        return out
    for x in items:
        if isinstance(x, dict):
            sid = x.get("id") or x.get("source_id") or x.get("episode_id") or x.get("key")
            out.append(str(sid) if sid is not None else str(x))
        elif x is not None:
            out.append(str(x))
    return out


def _xml_escape_text(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _serialize_item_body(text: str, pack_format: str) -> str:
    fmt = (pack_format or "compact").strip().lower()
    if fmt == "xml":
        return _xml_escape_text(text)
    if fmt == "json":
        return json.dumps(text, ensure_ascii=False)[1:-1]
    if fmt == "compact":
        return text.strip()
    return text


def _td_supports_exact_sizing(td: Any) -> bool:
    fn = getattr(td, "compile", None)
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return "speculative" in params and "item_token_counts" in params


def _dedupe_evidence_against_opening(text: str, opening: str) -> str:
    """Drop retrieved evidence blocks already verbatim inside the opening contract."""
    if not text or not opening:
        return text
    blocks = text.split("\n\n")
    kept = [b for b in blocks if not (b.strip() and b.strip() in opening)]
    return "\n\n".join(kept) if kept else text
DEFAULT_WORKING_STATE_MAX_TOKENS = 500
DEFAULT_WORKING_STATE_MAX_CHARS = 1800
EMA_ALPHA = 0.35
EMA_CPT_FLOOR = 3.6
DEFAULT_EMBED_ENDPOINT = "http://127.0.0.1:18610/v1/embeddings"
DEFAULT_EMBED_MODEL = "bge-small-en-v1.5"
DEFAULT_RERANK_ENDPOINT = "http://127.0.0.1:18629/v1/rerank"
DEFAULT_RERANK_MODEL = "cadence-v2-s512-minilm-bge-ov"

# Generic error/diagnostic markers (domain-agnostic, zero task-specific names).
GENERIC_ERROR_PATTERNS = (
    re.compile(r"\b(?:traceback|exception|error|failed|failure|fatal|panic|assertionerror)\b", re.I),
    re.compile(r"\b(?:syntaxerror|typeerror|valueerror|nameerror|keyerror|importerror|runtimeerror|oserror|ioerror)\b", re.I),
    re.compile(r"\b(?:permission denied|no such file|command not found|segmentation fault|killed|timed out|errno)\b", re.I),
    re.compile(r"\b(?:exit\s*(?:code|status)|returncode)\s*[:=]?\s*[1-9]\d*\b", re.I),
)
EXIT_CODE_RE = re.compile(
    r"(?:command exited with code|exit\s*(?:code|status)|returncode)\s*[:=]?\s*(\d+)",
    re.I,
)
CD_CMD_RE = re.compile(r"(?:^|[;&|]\s*)cd\s+([\"']?)([^\s;&|\"']+)\1")
PROMPT_CWD_RE = re.compile(r"[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+:(/[^\s#$\n]+)[#$]")
ABS_PATH_LINE_RE = re.compile(r"^(/[A-Za-z0-9._/\-]{2,180})$")
WRITE_PATH_PATTERNS = (
    re.compile(r"(?:>>?|\btee(?:\s+-a)?|\btouch|\bmkdir(?:\s+-p)?|\bgit\s+add)\s+[\"']?([A-Za-z0-9_./\-]+(?:\.[A-Za-z0-9_]+|/[A-Za-z0-9_./\-]+))[\"']?"),
    re.compile(r"\b(?:cp|mv)\s+(?:-[A-Za-z]+\s+)*[^\s]+\s+[\"']?([A-Za-z0-9_./\-]+(?:\.[A-Za-z0-9_]+|/[A-Za-z0-9_./\-]+))[\"']?"),
    re.compile(r"\bsed\s+-i(?:\S*)?\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s+[\"']?([A-Za-z0-9_./\-]+)[\"']?"),
    re.compile(r'"(?:path|file_path|filepath|target_file|filename)"\s*:\s*"([^"\n]{1,200})"'),
)
SALIENT_TOKEN_RE = re.compile(
    r"(?:/[A-Za-z0-9_.\-/]{3,}|[A-Za-z]+_[A-Za-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{3,}[A-Z0-9_]*|--[a-z][a-z0-9\-]+|[A-Za-z]+\d+[A-Za-z0-9_\-.]*)"
)


def find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(url: str, body: Any = None, timeout: float = 15.0, method: str | None = None) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_method = method or ("POST" if body is not None else "GET")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=req_method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def msg_text(m: dict[str, Any]) -> str:
    c = m.get("content", "")
    if isinstance(c, str):
        base = c
    else:
        base = json.dumps(c)
    tool_calls = m.get("tool_calls")
    if tool_calls:
        tc_json = json.dumps(tool_calls)
        return f"{base}\n{tc_json}" if base else tc_json
    return base


def detect_error_signal(text: str) -> bool:
    for pat in GENERIC_ERROR_PATTERNS:
        if pat.search(text):
            return True
    return False


DEFAULT_BATCH_MAX_ITEMS = 160
DEFAULT_MAX_FACTS_PER_CHUNK = 16
FACT_ELIGIBLE_ROLES = frozenset({"user", "assistant"})
_ROLE_PREFIX_RE = re.compile(r"^\[(user|assistant|system|tool|unknown)\]\s*", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_RFC3339_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$")



_QUOTED_SPAN_RE = re.compile(
    r'```.*?```|`[^`]*`|"[^"]*"|(?<![A-Za-z])\'[^\']*\'(?![A-Za-z])',
    re.S,
)
_BLOCKQUOTE_LINE_RE = re.compile(r"(?m)^\s*>.*$")
_SUPERSESSION_NEGATION_RE = re.compile(
    r"(?i)\b(?:"
    r"do\s+not|don't|does\s+not|doesn't|did\s+not|didn't"
    r"|never|not\s+to|must\s+not|mustn't|should\s+not|shouldn't"
    r"|cannot|can't|won't|will\s+not|without|avoid|refrain\s+from"
    r")\b"
)
_SUPERSESSION_DESCRIPTIVE_RE = re.compile(
    r"(?i)\b(?:said|wrote|mentioned|quoted|example\s+of|described|warned\s+against)\b"
)


_SUPERSESSION_OPENER_WORDS = frozenset({
    "please", "kindly", "just", "also", "still", "actually", "really",
    "honestly", "simply", "well", "so", "but", "and", "or", "then",
    "now", "however", "yet", "maybe", "perhaps",
})
_SUPERSESSION_PREP_WORDS = frozenset({
    "under", "in", "on", "at", "by", "for", "with", "from", "into",
    "onto", "during", "despite", "except", "unless", "until", "about",
    "against", "between", "through", "without", "ever", "please", "kindly",
    "again",
})
_SUPERSESSION_REPORTING_VERBS = frozenset({
    "say", "tell", "ask", "write", "claim", "state", "mean",
    "mention", "quote", "describe", "warn",
})
_SUPERSESSION_INCOMPLETE_TAILS = frozenset({
    "to", "the", "a", "an", "of", "in", "on", "at", "by", "for", "with",
    "from", "under", "into", "onto", "about", "against", "between",
    "through", "without", "as", "or", "and", "if", "that", "which",
    "who", "whom", "whose", "my", "your", "our", "their", "his", "her",
    "its", "this", "these", "those", "any", "some", "no", "every", "each",
    "say", "tell", "ask",
})


def _is_complete_negated_clause_segment(seg: str) -> bool:
    neg_matches = list(_SUPERSESSION_NEGATION_RE.finditer(seg))
    if not neg_matches:
        return False
    neg_m = neg_matches[-1]
    before_words = re.findall(r"[A-Za-z0-9_'\-]+", seg[: neg_m.start()])
    subject_words = [w for w in before_words if w.lower() not in _SUPERSESSION_OPENER_WORDS]
    if not subject_words:
        return False
    after_words = re.findall(r"[A-Za-z0-9_'\-]+", seg[neg_m.end() :])
    if not after_words:
        return False
    first_after = after_words[0].lower()
    if first_after in _SUPERSESSION_PREP_WORDS:
        return False
    if len(after_words) == 1 and first_after in _SUPERSESSION_REPORTING_VERBS:
        return False
    if after_words[-1].lower() in _SUPERSESSION_INCOMPLETE_TAILS:
        return False
    return True


def _detect_task_supersession(text: str) -> bool:
    """Conservatively detect explicit task supersession while rejecting negations and quotes (N4)."""
    if not text:
        return False
    cleaned = _BLOCKQUOTE_LINE_RE.sub(" ", text)
    cleaned = _QUOTED_SPAN_RE.sub(" ", cleaned)
    for clause in re.split(r"[.!?\n;]+", cleaned):
        clause = clause.strip()
        if not clause:
            continue
        m = _SUPERSESSION_RE.search(clause)
        if not m:
            continue
        prefix = clause[: m.start()]
        if _SUPERSESSION_DESCRIPTIVE_RE.search(prefix):
            continue
        if _SUPERSESSION_NEGATION_RE.search(prefix):
            if "," not in prefix:
                continue
            before_comma, after_comma = prefix.rsplit(",", 1)
            if _SUPERSESSION_NEGATION_RE.search(after_comma) or _SUPERSESSION_DESCRIPTIVE_RE.search(after_comma):
                continue
            if not _SUPERSESSION_RE.search(after_comma + clause[m.start() :]):
                continue
            neg_segments = [s.strip() for s in before_comma.split(",") if _SUPERSESSION_NEGATION_RE.search(s)]
            if not neg_segments or not all(_is_complete_negated_clause_segment(seg) for seg in neg_segments):
                continue
        return True
    return False


def _parse_source_timestamp(raw_ts: Any) -> tuple[str | None, str | None]:
    """Validate an explicit RFC3339 source timestamp without synthesizing wall-clock time.

    Returns (normalized_ts, diagnostic_error). Omitted/empty input returns (None, None).
    Malformed explicit input returns (None, diagnostic) so callers can reject or disclose it.
    """
    if raw_ts is None:
        return None, None
    if not isinstance(raw_ts, str):
        return None, f"malformed_source_timestamp:{type(raw_ts).__name__}"
    s = raw_ts.strip()
    if not s:
        return None, None
    if not _RFC3339_RE.match(s):
        return None, "malformed_source_timestamp"
    try:
        iso_cand = s[:-1] + "+00:00" if s.endswith("Z") else s
        datetime.fromisoformat(iso_cand)
    except ValueError:
        return None, "malformed_source_timestamp"
    return s, None


def _normalize_source_timestamp(raw_ts: Any) -> str | None:
    ts, err = _parse_source_timestamp(raw_ts)
    if err is not None:
        raise ValueError(err)
    return ts


def _message_fingerprint(msg: dict[str, Any]) -> str:
    """Canonical SHA-256 digest covering role, content, tool metadata, event identity, and revision."""
    canon = {
        "role": msg.get("role"),
        "content": msg.get("content"),
        "tool_calls": msg.get("tool_calls"),
        "tool_call_id": msg.get("tool_call_id"),
        "name": msg.get("name"),
        "id": msg.get("id"),
        "event_id": msg.get("event_id"),
        "message_id": msg.get("message_id"),
        "revision": msg.get("revision"),
        "version": msg.get("version"),
        "timestamp": msg.get("timestamp"),
        "created_at": msg.get("created_at"),
    }
    raw = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


SUPPORTED_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})
STATIC_ROLES = frozenset({"system", "developer"})
ALTERNATE_HISTORY_FIELDS = (
    "prompt",
    "input",
    "inputs",
    "conversation",
    "history",
    "context",
    "contents",
    "turns",
)
SUPPORTED_OPENAI_REQUEST_FIELDS = (
    "model",
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "stream",
    "stream_options",
    "seed",
    "response_format",
    "chat_template_kwargs",
    "session_id",
    "conversation_id",
    "metadata",
    "cache_prompt",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "n",
    "user",
    "reasoning_effort",
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate_json_key:{k}")
        out[k] = v
    return out


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _structural_fingerprint(msg: dict[str, Any]) -> str:
    """Canonical SHA-256 digest of role, unwrapped content, and tool structure."""
    canon = {
        "role": msg.get("role"),
        "unwrapped_content": msg_text(msg),
        "tool_calls": msg.get("tool_calls"),
        "tool_call_id": msg.get("tool_call_id"),
        "name": msg.get("name"),
    }
    raw = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_legacy_rc6_event_id(
    title: str,
    role: str,
    normalized_ts: str | None,
    original_order: int,
    wrapped_text: str,
) -> str:
    identity = json.dumps([title, role, normalized_ts, original_order, wrapped_text], ensure_ascii=False)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def compute_scoped_event_id(
    owner: str,
    layer: str,
    corpus: str,
    producer: str,
    kind: str,
    ident: str,
) -> str:
    raw = json.dumps([owner, layer, corpus, producer, kind, ident], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _checkpoint_payload_without_checksum(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": doc["version"],
        "owner_id": doc["owner_id"],
        "epoch": doc["epoch"],
        "accepted_prefix_length": doc["accepted_prefix_length"],
        "accepted_prefix_digest": doc["accepted_prefix_digest"],
        "accepted_prefix_entries": doc["accepted_prefix_entries"],
        "committed_keys": doc["committed_keys"],
        "pending_keys": doc["pending_keys"],
        "identity_aliases": doc["identity_aliases"],
    }


def compute_checkpoint_checksum(doc: dict[str, Any]) -> str:
    return _sha256_canonical(_checkpoint_payload_without_checksum(doc))


def compute_checkpoint_digest(doc: dict[str, Any]) -> str:
    full = dict(_checkpoint_payload_without_checksum(doc))
    full["checksum"] = doc["checksum"]
    return _sha256_canonical(full)


@dataclass(frozen=True)
class Occurrence:
    owner: str
    layer: str
    corpus: str
    producer: str
    event_id: str
    revision: int
    original_ordinal: int
    role: str
    client_id: str | None
    canonical_fingerprint: str
    structural_fingerprint: str
    ack_part_ids: tuple[str, ...]
    legacy_rc6_aliases: tuple[str, ...]
    permitted: bool


@dataclass(frozen=True)
class PermittedHistory:
    owner_id: str
    epoch: int
    projection_id: str
    allowed_messages: tuple[dict[str, Any], ...]
    occurrences: tuple[Occurrence, ...]
    orig_to_compact: dict[int, int]
    compact_to_orig: tuple[int, ...]
    withdrawn_ordinals: frozenset[int]
    validated_groups: tuple[tuple[int, ...], ...]
    permitted_prefix_digest: str
    static_count: int
    had_omissions: bool

    def rebuild_payload(
        self,
        base_request: dict[str, Any] | None,
        override_messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        src = base_request if isinstance(base_request, dict) else {}
        for field in SUPPORTED_OPENAI_REQUEST_FIELDS:
            if field == "messages":
                continue
            if field in src:
                out[field] = copy.deepcopy(src[field])
        if override_messages is not None:
            out["messages"] = copy.deepcopy(list(override_messages))
        else:
            out["messages"] = [copy.deepcopy(m) for m in self.allowed_messages]
        return out

    def bypass_byte_identical_eligible(self, parsed_request: dict[str, Any] | None) -> bool:
        if self.had_omissions:
            return False
        if not isinstance(parsed_request, dict):
            return False
        for alt_key in ALTERNATE_HISTORY_FIELDS:
            if alt_key in parsed_request and parsed_request[alt_key] is not None:
                return False
        msgs = parsed_request.get("messages")
        if not isinstance(msgs, list) or len(msgs) != len(self.allowed_messages):
            return False
        for req_m, allowed_m in zip(msgs, self.allowed_messages):
            if not isinstance(req_m, dict) or _message_fingerprint(req_m) != _message_fingerprint(allowed_m):
                return False
        return True


def _new_projection_id() -> str:
    return "".join(secrets.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(16))


@dataclass(frozen=True)
class SendTicket:
    ticket_id: str
    owner_id: str
    epoch: int
    projection_id: str
    body_digest: str


def _extract_session_id(payload: dict[str, Any], headers: dict[str, str] | None = None) -> str | None:
    if headers:
        for hk in ("X-Session-Id", "X-Conversation-Id", "X-Thaladex-Session"):
            for k, v in headers.items():
                if k.lower() == hk.lower() and isinstance(v, str) and v.strip():
                    return v.strip()
    for pk in ("session_id", "conversation_id"):
        val = payload.get(pk)
        if isinstance(val, str) and val.strip():
            return val.strip()
    meta = payload.get("metadata")
    if isinstance(meta, dict):
        for mk in ("session_id", "conversation_id"):
            val = meta.get(mk)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _infer_message_role(title: str, content: str, explicit_role: str | None = None) -> str:
    if explicit_role:
        return explicit_role.strip().lower()
    m = _ROLE_PREFIX_RE.match(content.strip())
    if m:
        return m.group(1).lower()
    tl = title.strip().lower()
    if tl == "task-init" or tl.endswith("-system"):
        return "system"
    if tl.endswith("-tool"):
        return "tool"
    if tl.endswith("-user"):
        return "user"
    if tl.endswith("-assistant"):
        return "assistant"
    return "unknown"


def extract_candidate_facts(
    text: str,
    max_facts: int = DEFAULT_MAX_FACTS_PER_CHUNK,
    role: str | None = None,
    valid_from: str | None = None,
) -> list[dict[str, Any]]:
    """Deterministically split a user/assistant message chunk into candidate fact statements.

    Skips fact extraction for system/tool/unknown roles so prompts and raw tool logs
    do not pollute the entity graph. Explicitly sets auto_supersede=False so automatic
    consolidation and supersession remain disabled in the proxy.
    """
    if not text or max_facts <= 0:
        return []
    eff_role = _infer_message_role("", text, explicit_role=role)
    if eff_role not in FACT_ELIGIBLE_ROLES:
        return []
    cleaned = _ROLE_PREFIX_RE.sub("", text.strip())
    if not cleaned:
        return []
    ts = _normalize_source_timestamp(valid_from)
    facts: list[dict[str, Any]] = []
    seen: set[str] = set()
    in_fence = False
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not line:
            continue
        # Strip leading markdown list bullets while keeping numbered statements intact.
        if line.startswith(("- ", "* ", "• ")):
            line = line[2:].strip()
        for sent in _SENT_SPLIT_RE.split(line):
            s = " ".join(sent.split()).strip()
            if len(s) < 12 or len(s) > 360:
                continue
            # Require at least 3 word tokens so bare IDs/punctuation are skipped.
            if len(re.findall(r"[A-Za-z0-9_]+", s)) < 3:
                continue
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            fact_entry: dict[str, Any] = {"statement": s, "auto_supersede": False}
            if ts is not None:
                fact_entry["valid_from"] = ts
            facts.append(fact_entry)
            if len(facts) >= max_facts:
                return facts
    return facts


def extract_salient_terms(text: str) -> set[str]:
    found: set[str] = set()
    for m in SALIENT_TOKEN_RE.finditer(text):
        tok = m.group(0).strip(".,:;()[]{}\"'`").lower()
        if len(tok) >= 4:
            found.add(tok)
    return found


def build_error_preserving_stub(text: str, max_chars: int = DEFAULT_SPILLOVER_CHARS) -> str:
    """Create a bounded deterministic stub preserving head, generic error lines, and tail."""
    if len(text) <= max_chars:
        return text
    limit = max(256, max_chars)
    spilled = len(text)
    marker = f"\n[... spilled {spilled} chars to workspace memory; head + error lines + tail preserved ...]\n"

    # Extract unique generic diagnostic/error lines from the middle section.
    lines = text.splitlines()
    error_lines: list[str] = []
    seen_err: set[str] = set()
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if detect_error_signal(s):
            clipped = s[:220]
            if clipped not in seen_err:
                seen_err.add(clipped)
                error_lines.append(clipped)
                if len(error_lines) >= 8:
                    break

    err_block = ""
    if error_lines:
        err_block = "\n[Error/Diagnostic Excerpt]\n" + "\n".join(error_lines) + "\n"
        max_err = max(120, int(limit * 0.35))
        if len(err_block) > max_err:
            err_block = err_block[:max_err].rstrip() + "\n"

    avail = max(64, limit - len(marker) - len(err_block))
    head_len = max(32, int(avail * 0.45))
    tail_len = max(32, avail - head_len)
    head = text[:head_len].rstrip()
    tail = text[-tail_len:].lstrip()
    stub = f"{head}{marker}{err_block}{tail}"
    if len(stub) > limit:
        stub = stub[:limit]
    return stub


_RUST_WHITESPACE_CHARS = (
    "\t\n\x0b\x0c\r \x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
_RUST_WHITESPACE_SET = frozenset(_RUST_WHITESPACE_CHARS)
_RUST_ASCII_WHITESPACE_SET = frozenset(" \t\n\x0c\r")
_RUST_SPLIT_WS_RE = re.compile(f"[{re.escape(_RUST_WHITESPACE_CHARS)}]+")
_DENSE_CODE_SYMS = frozenset("{};<>=\\")
_DENSE_SQ_BRACKETS = frozenset("[]")


def _rust_split_whitespace(s: str) -> list[str]:
    return [w for w in _RUST_SPLIT_WS_RE.split(s) if w]


def _digits_close_bracket_len(s: str) -> int | None:
    i = 0
    n = len(s)
    while i < n and "0" <= s[i] <= "9":
        i += 1
    if i > 0 and i + 1 < n and s[i] == "]" and s[i + 1] == " ":
        return i + 2
    return None


def _next_markdown_header(s: str, start: int) -> int | None:
    pos = start
    while True:
        found = s.find("\n## [", pos)
        if found < 0:
            return None
        hdr = found + 1
        if _digits_close_bracket_len(s[hdr + 4:]) is not None:
            return hdr
        pos = hdr + 1


def _next_compact_header(s: str, start: int) -> int | None:
    pos = start
    while True:
        found = s.find("\n[", pos)
        if found < 0:
            return None
        hdr = found + 1
        if _digits_close_bracket_len(s[hdr + 1:]) is not None:
            return hdr
        pos = hdr + 1


def _is_dense_section(body: str) -> bool:
    b = body.strip(_RUST_WHITESPACE_CHARS)
    if not b:
        return False
    n = len(b)
    non_ascii = 0
    ws = 0
    tabs = 0
    newlines = 0
    digits = 0
    punct = 0
    code_sym = 0
    brackets_sq = 0
    for ch in b:
        if ch in _RUST_WHITESPACE_SET:
            ws += 1
            if ch == "\t":
                tabs += 1
            elif ch == "\n":
                newlines += 1
        elif ord(ch) >= 128:
            non_ascii += 1
        elif "0" <= ch <= "9":
            digits += 1
        elif not ("A" <= ch <= "Z" or "a" <= ch <= "z"):
            punct += 1
            if ch in _DENSE_CODE_SYMS:
                code_sym += 1
            elif ch in _DENSE_SQ_BRACKETS:
                brackets_sq += 1
    if non_ascii * 4 >= n:
        return True
    if n >= 40 and ws * 12 < n:
        return True
    if tabs >= 4 and tabs * 100 >= n * 3:
        return True
    if n >= 180 and (
        digits * 100 >= n * 21
        or (newlines * 100 >= n * 4 and (digits + punct) * 100 >= n * 22)
    ):
        return True
    if n >= 120 and (
        (code_sym + brackets_sq) * 100 >= n * 6
        or (punct * 100 >= n * 19 and digits * 100 >= n * 6)
    ):
        return True
    return False


def _dense_bpe_section(sec: str) -> int:
    t = sec.strip(_RUST_WHITESPACE_CHARS)
    if not t:
        return 0
    char_count = len(t)
    char_est = (char_count + 3) // 4

    word_units = 0
    for word in _rust_split_whitespace(t):
        wlen = len(word)
        word_units += 1
        if wlen > 12:
            word_units += (wlen - 12 + 7) // 8
    legacy_word_est = (word_units * 13 + 5) // 10

    alpha_units = 0
    digit_toks = 0
    tab_toks = 0
    nl_toks = 0
    punct_toks = 0
    non_ascii_toks = 0
    in_alpha = 0
    for ch in t:
        if "A" <= ch <= "Z" or "a" <= ch <= "z":
            in_alpha += 1
        else:
            if in_alpha > 0:
                alpha_units += 1
                if in_alpha > 10:
                    alpha_units += (in_alpha - 10 + 5) // 6
                in_alpha = 0
            if "0" <= ch <= "9":
                digit_toks += 1
            elif ch == "\t":
                tab_toks += 1
            elif ch == "\n":
                nl_toks += 1
            elif ord(ch) < 128 and ch not in _RUST_ASCII_WHITESPACE_SET:
                punct_toks += 1
            elif ord(ch) >= 128 and ch not in _RUST_WHITESPACE_SET:
                non_ascii_toks += 2 if ord(ch) >= 0x2000 else 1
    if in_alpha > 0:
        alpha_units += 1
        if in_alpha > 10:
            alpha_units += (in_alpha - 10 + 5) // 6

    alpha_est = (alpha_units * 5 + 3) // 4
    raw_bpe = alpha_est + digit_toks + tab_toks + nl_toks + punct_toks + non_ascii_toks
    bpe_est = raw_bpe + (raw_bpe // 50)
    return max(bpe_est, legacy_word_est, char_est, 1)


def _accumulate_prose(sec: str) -> tuple[int, int]:
    chars = len(sec)
    word_units = 0
    for word in _rust_split_whitespace(sec):
        wlen = len(word)
        word_units += 1
        if wlen > 12:
            word_units += (wlen - 12 + 7) // 8
    return chars, word_units


def estimate_bpe_tokens(text: str) -> int:
    """Bimodal section-level BPE token estimator synced 1:1 with Rust compiler::estimate_tokens."""
    trimmed = text.strip(_RUST_WHITESPACE_CHARS)
    if not trimmed:
        return 0

    prose_chars = 0
    prose_word_units = 0
    prose_sections = 0
    dense_toks = 0
    prev_prose_end: int | None = None

    first_is_md = (
        trimmed.startswith("## [")
        and _digits_close_bracket_len(trimmed[4:]) is not None
    )
    second_md = _next_markdown_header(trimmed, 0)

    if first_is_md or second_md is not None:
        first_hdr = 0 if first_is_md else int(second_md)  # type: ignore[arg-type]
        if first_hdr > 0:
            pre_end = len(trimmed[:first_hdr].rstrip(_RUST_WHITESPACE_CHARS))
            if pre_end > 0:
                pre = trimmed[:pre_end]
                if _is_dense_section(pre):
                    dense_toks += _dense_bpe_section(pre)
                    prev_prose_end = None
                else:
                    dc, dw = _accumulate_prose(pre)
                    prose_chars += dc
                    prose_word_units += dw
                    prose_sections += 1
                    prev_prose_end = pre_end
        cur = first_hdr
        while True:
            next_hdr = _next_markdown_header(trimmed, cur + 1)
            raw_end = next_hdr if next_hdr is not None else len(trimmed)
            sec_end = cur + len(trimmed[cur:raw_end].rstrip(_RUST_WHITESPACE_CHARS))
            sec = trimmed[cur:sec_end]
            nl = sec.find("\n")
            body = sec[nl + 1:] if nl >= 0 else ""
            if _is_dense_section(body):
                dense_toks += _dense_bpe_section(sec)
                prev_prose_end = None
            else:
                if prose_sections > 0:
                    if prev_prose_end is not None and prev_prose_end <= cur:
                        gap = len(trimmed[prev_prose_end:cur])
                    else:
                        gap = 2
                    prose_chars += gap
                dc, dw = _accumulate_prose(sec)
                prose_chars += dc
                prose_word_units += dw
                prose_sections += 1
                prev_prose_end = sec_end
            if next_hdr is not None:
                cur = next_hdr
            else:
                break
    elif trimmed.startswith("[1] ") and _next_compact_header(trimmed, 0) is not None:
        cur = 0
        while True:
            next_hdr = _next_compact_header(trimmed, cur + 1)
            raw_end = next_hdr if next_hdr is not None else len(trimmed)
            sec_end = cur + len(trimmed[cur:raw_end].rstrip(_RUST_WHITESPACE_CHARS))
            sec = trimmed[cur:sec_end]
            plen = _digits_close_bracket_len(sec[1:])
            body = sec[1 + plen:] if plen is not None else sec
            if _is_dense_section(body):
                dense_toks += _dense_bpe_section(sec)
                prev_prose_end = None
            else:
                if prose_sections > 0:
                    if prev_prose_end is not None and prev_prose_end <= cur:
                        gap = len(trimmed[prev_prose_end:cur])
                    else:
                        gap = 1
                    prose_chars += gap
                dc, dw = _accumulate_prose(sec)
                prose_chars += dc
                prose_word_units += dw
                prose_sections += 1
                prev_prose_end = sec_end
            if next_hdr is not None:
                cur = next_hdr
            else:
                break
    elif _is_dense_section(trimmed):
        return _dense_bpe_section(trimmed)
    else:
        prose_chars, prose_word_units = _accumulate_prose(trimmed)
        prose_sections = 1

    if prose_sections > 0:
        char_est = (prose_chars + 3) // 4
        word_est = (prose_word_units * 13 + 5) // 10
        prose_est = max(word_est, char_est)
    else:
        prose_est = 0
    return max(prose_est + dense_toks, 1)


def fit_whole_items_for_reader(
    compiled_text: str,
    comp_meta: dict[str, Any],
    *,
    max_reader_tokens: int,
    reserved_tokens: int = 0,
    estimator: "TokenEstimator | None" = None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Enforce whole-item reader token budget in proxy using /tokenize when available
    or calibrated BPE bound otherwise. Never mid-cuts an item; rebuilds citation_map
    and surfaces omitted_support cleanly.
    """
    available_budget = max(0, int(max_reader_tokens) - max(0, int(reserved_tokens)))
    used_upstream_tokenize = False

    def count_tokens(s: str) -> int:
        nonlocal used_upstream_tokenize
        if not s:
            return 0
        if estimator is not None and estimator.upstream_host and estimator.upstream_port:
            exact = estimator._try_upstream_tokenize(s)
            if exact is not None:
                used_upstream_tokenize = True
                return exact
        return estimate_bpe_tokens(s)

    selected = list(comp_meta.get("selected") or [])
    joined_refs = dict(comp_meta.get("joined_refs") or {})
    prior_omitted = list((comp_meta.get("omitted_support") or {}).get("omitted_ids") or [])

    if not selected:
        measured = count_tokens(compiled_text)
        if measured <= available_budget:
            return compiled_text, list(comp_meta.get("citation_map") or []), {
                "count": len(prior_omitted),
                "omitted_ids": prior_omitted,
                "reason": "budget_exceeded" if prior_omitted else "none",
                "effective_budget": available_budget,
                "reserved_output_tokens": int(reserved_tokens),
                "measured_tokens": measured,
                "tokenizer_source": "upstream_tokenize" if used_upstream_tokenize else "calibrated_bpe",
            }
        # Cannot split raw text without item list -> drop whole block honestly
        return "", [], {
            "count": len(prior_omitted) + 1,
            "omitted_ids": prior_omitted + ["compiled_block"],
            "reason": "insufficient_capacity",
            "effective_budget": available_budget,
            "reserved_output_tokens": int(reserved_tokens),
            "measured_tokens": 0,
            "tokenizer_source": "upstream_tokenize" if used_upstream_tokenize else "calibrated_bpe",
        }

    def render_compact(items: list[dict[str, Any]]) -> str:
        if not items:
            return ""
        return "\n".join(f"[{i + 1}] {str(it.get('text') or '').strip()}" for i, it in enumerate(items)) + "\n"

    omitted_ids = list(prior_omitted)
    rendered = render_compact(selected)
    measured = count_tokens(rendered)
    while selected and measured > available_budget:
        evicted = selected.pop()
        omitted_ids.append(str(evicted.get("id") or f"item_{len(selected) + 1}"))
        rendered = render_compact(selected)
        measured = count_tokens(rendered)

    surviving_ids = {str(it.get("id") or "") for it in selected}
    citation_map = [
        {
            "index": i + 1,
            "id": str(it.get("id") or ""),
            "citation": str(it.get("citation") or ""),
            **({"joined": joined_refs[str(it.get("id"))]} if str(it.get("id")) in joined_refs else {}),
        }
        for i, it in enumerate(selected)
    ]
    reason = "none" if not omitted_ids else ("insufficient_capacity" if not selected else "budget_exceeded")
    omitted_support = {
        "count": len(omitted_ids),
        "omitted_ids": omitted_ids,
        "reason": reason,
        "effective_budget": available_budget,
        "reserved_output_tokens": int(reserved_tokens),
        "measured_tokens": measured,
        "tokenizer_source": "upstream_tokenize" if used_upstream_tokenize else "calibrated_bpe",
    }
    return rendered.strip(), citation_map, omitted_support


class TokenEstimator:
    """Prompt token estimator supporting heuristic (chars/4), upstream /tokenize, and conservative EMA."""

    def __init__(
        self,
        mode: str = "heuristic",
        upstream_host: str | None = None,
        upstream_port: int | None = None,
    ) -> None:
        self.mode = mode
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.ema_cpt: float = EMA_CPT_FLOOR
        self.calibrated: bool = False
        self.tokenize_failures: int = 0

    def observe_actual(self, sent_chars: int, actual_prompt_tokens: int) -> None:
        if sent_chars <= 0 or actual_prompt_tokens <= 0:
            return
        obs_cpt = max(1.5, min(6.0, sent_chars / float(actual_prompt_tokens)))
        if not self.calibrated:
            self.ema_cpt = obs_cpt
            self.calibrated = True
        else:
            self.ema_cpt = EMA_ALPHA * obs_cpt + (1.0 - EMA_ALPHA) * self.ema_cpt

    def effective_ema_cpt(self) -> float:
        # Conservative running-min floor (min(ema_cpt, 3.6)) ensures p95 underestimate <= 3%
        # across dense code/JSON/shell outputs on all tested model families.
        return min(self.ema_cpt, EMA_CPT_FLOOR)

    def estimate_text(self, text: str) -> int:
        if not text:
            return 0
        if self.mode == "tokenize" and self.upstream_host and self.upstream_port:
            tok = self._try_upstream_tokenize(text)
            if tok is not None:
                return tok
            # Clean fallback to conservative EMA when /tokenize is unavailable.
            return max(1, math.ceil(len(text) / self.effective_ema_cpt()))
        if self.mode == "ema":
            return max(1, math.ceil(len(text) / self.effective_ema_cpt()))
        # Default v2 heuristic: chars / 4.
        return max(1, math.ceil(len(text) / 4.0))

    def estimate_messages(self, messages: list[dict[str, Any]]) -> int:
        if not messages:
            return 0
        joined = "\n".join(f"{m.get('role', '')}: {msg_text(m)}" for m in messages)
        # Small per-message chat-template framing overhead (~4 tokens per message).
        return self.estimate_text(joined) + (len(messages) * 4 if self.mode != "heuristic" else 0)

    def _try_upstream_tokenize(self, text: str) -> int | None:
        try:
            url = f"http://{self.upstream_host}:{self.upstream_port}/tokenize"
            res = http_json(url, {"content": text}, timeout=1.5, method="POST")
            toks = res.get("tokens")
            if isinstance(toks, list):
                return len(toks)
            if isinstance(res.get("count"), int):
                return int(res["count"])
        except urllib.error.HTTPError as exc:
            exc.close()
            self.tokenize_failures += 1
        except Exception:
            self.tokenize_failures += 1
        return None

    def tokenize_exact_snippet(self, text: str) -> int | None:
        if text == "":
            return 0
        if self.mode != "tokenize" or not self.upstream_host or not self.upstream_port:
            return None
        try:
            url = f"http://{self.upstream_host}:{self.upstream_port}/tokenize"
            res = http_json(
                url,
                {"content": text, "add_special": False, "parse_special": True},
                timeout=1.5,
                method="POST",
            )
            toks = res.get("tokens")
            if isinstance(toks, list) and len(toks) > 0:
                return len(toks)
            if isinstance(res.get("count"), int) and int(res["count"]) > 0:
                return int(res["count"])
            self.tokenize_failures += 1
            return None
        except urllib.error.HTTPError as exc:
            exc.close()
            self.tokenize_failures += 1
        except Exception:
            self.tokenize_failures += 1
        return None


class WorkingStateTracker:
    """Deterministic, 0-LLM generalized working-state tracker (cwd, exit status, error, modified paths)."""

    def __init__(self, max_chars: int = DEFAULT_WORKING_STATE_MAX_CHARS) -> None:
        self.max_chars = max_chars
        self.cwd: str | None = None
        self.last_exit: int | None = None
        self.last_error: str | None = None
        self.modified_paths: list[str] = []
        self._dirty: bool = False

    def reset(self) -> None:
        self.cwd = None
        self.last_exit = None
        self.last_error = None
        self.modified_paths = []
        self._dirty = False

    def _record_path(self, raw_path: str) -> None:
        p = raw_path.strip().rstrip(".,;:)")
        if not p or len(p) > 200 or p.startswith("-"):
            return
        if p in ("/dev/null", "/dev/stdout", "/dev/stderr", ".", ".."):
            return
        if p in self.modified_paths:
            self.modified_paths.remove(p)
        self.modified_paths.append(p)
        if len(self.modified_paths) > 12:
            self.modified_paths = self.modified_paths[-12:]
        self._dirty = True

    def ingest_message(self, msg: dict[str, Any]) -> None:
        txt = msg_text(msg)
        if not txt:
            return
        for m in CD_CMD_RE.finditer(txt):
            cand = m.group(2).strip()
            if cand and cand != "-":
                if cand.startswith("/"):
                    self.cwd = cand
                elif self.cwd and self.cwd.startswith("/"):
                    self.cwd = os.path.normpath(os.path.join(self.cwd, cand))
                else:
                    self.cwd = cand
                self._dirty = True

        for m in PROMPT_CWD_RE.finditer(txt):
            self.cwd = m.group(1).strip()
            self._dirty = True

        for line in txt.splitlines():
            s = line.strip()
            if not s:
                continue
            if ABS_PATH_LINE_RE.match(s) and "/" in s and " " not in s and not s.startswith("//"):
                # Likely pwd output line when standalone absolute directory path.
                if not any(s.endswith(ext) for ext in (".log", ".txt", ".json", ".py", ".rs", ".sh", ".sql")):
                    self.cwd = s
                    self._dirty = True
            em = EXIT_CODE_RE.search(s)
            if em:
                code = int(em.group(1))
                self.last_exit = code
                if code == 0:
                    self.last_error = None
                self._dirty = True
            if detect_error_signal(s):
                self.last_error = s[:200]
                self._dirty = True

        for pat in WRITE_PATH_PATTERNS:
            for m in pat.finditer(txt):
                self._record_path(m.group(1))

    def render(self) -> str:
        lines: list[str] = ["[Working State]"]
        if self.cwd:
            lines.append(f"cwd: {self.cwd}")
        if self.last_exit is not None:
            lines.append(f"last_exit: {self.last_exit}")
        if self.last_error:
            lines.append(f"last_error: {self.last_error}")
        if self.modified_paths:
            lines.append("modified_paths: " + ", ".join(self.modified_paths))
        if len(lines) == 1:
            return ""
        out = "\n".join(lines)
        if len(out) > self.max_chars:
            out = out[: self.max_chars]
        return out

    def consume_dirty(self) -> bool:
        was = self._dirty
        self._dirty = False
        return was


def _call_td_compile(td: Any, query: str, **kwargs: Any) -> tuple[str, dict[str, Any], float]:
    """Invoke `td.compile` while gating optional kwargs via `inspect.signature`."""
    fn = td.compile
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(query, **kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        filtered = {k: v for k, v in kwargs.items() if v is not None or k in ("exclude_texts",)}
        return fn(query, **filtered)
    filtered = {
        k: v
        for k, v in kwargs.items()
        if k in params and (v is not None or k in ("exclude_texts", "include_core_blocks", "max_core_block_tokens"))
    }
    return fn(query, **filtered)


def _apply_thinking_to_payload(payload: dict[str, Any], reader_state: ResolvedReaderState) -> bool:
    """Propagate resolved thinking state to upstream payload without coercing `unknown` to `off`."""
    target_val: bool | None = None
    if reader_state.effective_thinking == "off":
        target_val = False
    elif reader_state.effective_thinking == "on" and reader_state.explicit_overrides.thinking == "on":
        target_val = True
    if target_val is None:
        return False
    ctk = payload.get("chat_template_kwargs")
    if not isinstance(ctk, dict):
        ctk = {}
    else:
        ctk = dict(ctk)
    if ctk.get("enable_thinking") is None:
        ctk["enable_thinking"] = target_val
        payload["chat_template_kwargs"] = ctk
        return True
    return False


class IsolatedThaladex:
    def __init__(
        self,
        tag: str,
        binary: str,
        embed_endpoint: str = DEFAULT_EMBED_ENDPOINT,
        embed_model: str = DEFAULT_EMBED_MODEL,
        embed_api_key_env: str | None = None,
        rerank_endpoint: str | None = DEFAULT_RERANK_ENDPOINT,
        rerank_model: str | None = DEFAULT_RERANK_MODEL,
        rerank_mode: str | None = None,
        rerank_candidates: int | None = None,
        length_penalty_mode: str | None = None,
        pack_format: str | None = None,
        compile_cache_entries: int = 0,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        max_ingest_chars: int = DEFAULT_MAX_INGEST_CHARS,
        max_tool_archive_chars: int | None = None,
        query_max_chars: int = DEFAULT_QUERY_MAX_CHARS,
        expand_neighbors: bool = True,
        reader_profile: str = "standard",
        withdraw_nonce: str | None = None,
        reader_model: str | None = None,
        thinking: str | None = None,
        min_score_ratio: float | None = None,
    ) -> None:
        self.port = find_free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.binary = binary
        self.embed_endpoint = embed_endpoint
        self.embed_model = embed_model
        self.embed_api_key_env = embed_api_key_env
        self.rerank_endpoint = rerank_endpoint
        self.rerank_model = rerank_model
        self.rerank_mode = rerank_mode
        self.rerank_candidates = rerank_candidates
        self.length_penalty_mode = length_penalty_mode
        self.pack_format = pack_format
        self.compile_cache_entries = compile_cache_entries
        self.chunk_size = chunk_size
        if max_ingest_chars < 1:
            raise ValueError("max_ingest_chars must be positive")
        self.max_ingest_chars = max_ingest_chars
        self.max_tool_archive_chars = (
            max_tool_archive_chars
            if max_tool_archive_chars is not None
            else max(max_ingest_chars * 8, DEFAULT_MAX_TOOL_ARCHIVE_CHARS)
        )
        self.query_max_chars = query_max_chars
        self.expand_neighbors = expand_neighbors
        self.reader_profile = reader_profile
        self.reader_model = reader_model
        self.thinking = thinking
        self.min_score_ratio = min_score_ratio
        self.reader_model = reader_model
        self.thinking = thinking
        self.min_score_ratio = min_score_ratio
        self.tmp = Path(tempfile.mkdtemp(prefix=f"thaladex-v05-{tag[:12]}-"))
        self.proc: subprocess.Popen[bytes] | None = None
        self._ingested_chunk_keys: set[str] = set()
        self._rejected_chunk_keys: set[str] = set()
        self._failed_chunk_keys: set[str] = set()
        self._uncertain_chunk_keys: set[str] = set()
        self._degraded_chunk_keys: dict[str, dict[str, Any]] = {}
        self._episode_bindings: dict[str, dict[str, Any]] = {}
        self._withdrawn_event_ids: set[str] = set()
        self.require_episode_ids: bool = False
        self._withdraw_nonce: str | None = withdraw_nonce
        self.last_ingest_report: dict[str, Any] = {}
        self._post_ingest_hook: Any = None

    def build_config_dict(self) -> tuple[dict[str, Any], dict[str, str]]:
        cfg: dict[str, Any] = {
            "vault_root": str(self.tmp / "vault"),
            "state_root": str(self.tmp / "state"),
            "endpoints": [self.embed_endpoint] if self.embed_endpoint else [],
            "model": self.embed_model,
            "timeout_ms": 15000,
            "hourly_seconds": 3600,
            "bind": f"127.0.0.1:{self.port}",
            "max_concurrent_http_requests": 8,
            "max_http_connections": 32,
            "http_request_timeout_secs": 60,
        }
        if self.embed_api_key_env:
            cfg["api_key_env"] = self.embed_api_key_env

        use_external_rerank = (
            self.rerank_mode in (None, "external", "combined")
            and bool(self.rerank_endpoint)
            and bool(self.rerank_model)
        )
        if use_external_rerank:
            cfg["rerank_endpoint"] = self.rerank_endpoint
            cfg["rerank_model"] = self.rerank_model
        if self.rerank_candidates is not None and self.rerank_candidates > 0:
            cfg["rerank_candidates"] = int(self.rerank_candidates)

        env = dict(os.environ)
        if self.rerank_mode is not None:
            env["THALADEX_RERANK_MODE"] = self.rerank_mode
        if self.length_penalty_mode is not None:
            env["THALADEX_LENGTH_PENALTY_MODE"] = self.length_penalty_mode
        if self.pack_format is not None:
            env["THALADEX_DEFAULT_PACK_FORMAT"] = self.pack_format
        if self.compile_cache_entries > 0:
            env["THALADEX_COMPILE_CACHE_ENTRIES"] = str(int(self.compile_cache_entries))
        return cfg, env

    def start(self) -> None:
        (self.tmp / "vault").mkdir(parents=True, exist_ok=True)
        (self.tmp / "state").mkdir(parents=True, exist_ok=True)
        if self._withdraw_nonce is None:
            self._withdraw_nonce = secrets.token_hex(32)
        cfg, env = self.build_config_dict()
        env["THALADEX_MANAGED_WITHDRAW_NONCE"] = self._withdraw_nonce
        cfg_path = self.tmp / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        self.proc = subprocess.Popen(
            [self.binary, str(cfg_path), "serve-http"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(50):
            try:
                with urllib.request.urlopen(self.base + "/v1/memory/layers", timeout=1) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.15)
        raise RuntimeError(f"Isolated thaladex-memory serve-http failed to start (binary={self.binary})")

    @staticmethod
    def _classify_ingest_exception(exc: Exception) -> str:
        """Classify an ingest transport/HTTP error into atomic_rejected, transient_rejected, unsupported_endpoint, or uncertain."""
        if isinstance(exc, urllib.error.HTTPError):
            code = int(getattr(exc, "code", 0) or 0)
            try:
                exc.close()
            except Exception:
                pass
            if code in (400, 409, 422):
                return "atomic_rejected"
            if code in (404, 405, 501):
                return "unsupported_endpoint"
            if code in (429, 503):
                return "transient_rejected"
            return "uncertain"
        if isinstance(exc, urllib.error.URLError):
            if isinstance(exc.reason, ConnectionRefusedError):
                return "transient_rejected"
            return "uncertain"
        if isinstance(exc, ConnectionRefusedError):
            return "transient_rejected"
        return "uncertain"

    def _post_single_episode_legacy(
        self,
        ep: dict[str, Any],
        *,
        permitted_view: PermittedHistory | None = None,
    ) -> tuple[bool, str | None]:
        if permitted_view is not None:
            ev_ord = ep.get("event_order")
            if (
                not isinstance(ev_ord, int)
                or ev_ord in permitted_view.withdrawn_ordinals
                or ev_ord not in permitted_view.orig_to_compact
            ):
                raise WithdrawalReplayError("withdrawn_item_reached_legacy_ingest")
        if ep.get("event_id") and ep["event_id"] in self._withdrawn_event_ids:
            raise WithdrawalReplayError("withdrawn_item_reached_legacy_ingest")
        body: dict[str, Any] = {
            "corpus": ep["corpus"],
            "layer": ep["layer"],
            "title": ep["title"],
            "content": ep["content"],
            "source": ep["source"],
        }
        if ep.get("event_time") is not None:
            body["event_time"] = ep["event_time"]
        if ep.get("role") is not None:
            body["role"] = ep["role"]
        if ep.get("source_ref") is not None:
            body["source_ref"] = ep["source_ref"]
        try:
            http_json(
                self.base + "/v1/memory/episodes",
                body,
                timeout=15.0,
            )
            return True, None
        except Exception as exc:
            return False, self._classify_ingest_exception(exc)

    def _apply_legacy_fallback(
        self,
        key: str,
        ep: dict[str, Any],
        *,
        permitted_view: PermittedHistory | None = None,
    ) -> str:
        ok, err_kind = self._post_single_episode_legacy(ep, permitted_view=permitted_view)
        if ok:
            self._failed_chunk_keys.discard(key)
            missing_facts = len(ep.get("facts") or [])
            if missing_facts > 0:
                self._degraded_chunk_keys[key] = {
                    "reason": "legacy_fallback_missing_facts",
                    "missing_facts_count": missing_facts,
                }
                return "degraded"
            self._ingested_chunk_keys.add(key)
            return "acked"
        if err_kind == "atomic_rejected":
            self._rejected_chunk_keys.add(key)
            self._failed_chunk_keys.discard(key)
            return "rejected"
        if err_kind == "transient_rejected":
            self._failed_chunk_keys.add(key)
            return "failed"
        self._uncertain_chunk_keys.add(key)
        self._failed_chunk_keys.discard(key)
        return "uncertain"

    def _flush_episode_batch(
        self,
        batch: list[tuple[str, dict[str, Any]]],
        *,
        permitted_view: PermittedHistory | None = None,
    ) -> dict[str, str]:
        outcomes: dict[str, str] = {}
        if not batch:
            return outcomes
        for _, ep in batch:
            if permitted_view is not None:
                ev_ord = ep.get("event_order")
                if (
                    not isinstance(ev_ord, int)
                    or ev_ord in permitted_view.withdrawn_ordinals
                    or ev_ord not in permitted_view.orig_to_compact
                ):
                    raise WithdrawalReplayError("withdrawn_item_reached_ingest")
            if ep.get("event_id") and ep["event_id"] in self._withdrawn_event_ids:
                raise WithdrawalReplayError("withdrawn_item_reached_ingest")

        payload_eps = [ep for _, ep in batch]
        strict = getattr(self, "strict_receipts", False)
        require_ids = bool(getattr(self, "require_episode_ids", False))

        def verify(receipt, episodes):
            if receipt.get("ok") is not True:
                raise ValueError("missing acknowledgement")
            rec_eps = receipt.get("episodes")
            if strict or "episodes_created" in receipt:
                if not isinstance(rec_eps, list):
                    raise ValueError("incomplete batch acknowledgement")
                if (
                    receipt.get("episodes_created", -1) + receipt.get("episodes_deduplicated", -1) != len(episodes)
                    or receipt.get("facts_created", -1) + receipt.get("facts_replayed", -1)
                    != sum(len(ep["facts"]) for ep in episodes)
                    or [ep["content"] for ep in rec_eps] != [ep["content"] for ep in episodes]
                ):
                    raise ValueError("incomplete batch acknowledgement")
                if require_ids:
                    for ep_rec in rec_eps:
                        eid_int = ep_rec.get("id")
                        if isinstance(eid_int, bool) or not isinstance(eid_int, int):
                            raise ValueError("missing episode id in strict receipt")
            if isinstance(rec_eps, list) and len(rec_eps) == len(episodes):
                for ep_req, ep_rec in zip(episodes, rec_eps):
                    if isinstance(ep_rec, dict):
                        eid_int = ep_rec.get("id")
                        if isinstance(eid_int, int) and not isinstance(eid_int, bool):
                            ck = f"{ep_req['event_id']}:{ep_req['chunk_pos']}"
                            self._episode_bindings[ck] = {
                                "episode_id": eid_int,
                                "event_id": ep_req["event_id"],
                                "chunk_pos": ep_req["chunk_pos"],
                                "title": ep_rec.get("title", ep_req["title"]),
                                "producer_id": ep_req.get("producer_id", "context_proxy"),
                                "layer": ep_req["layer"],
                                "corpus": ep_req["corpus"],
                            }

        try:
            receipt = http_json(
                self.base + "/v1/memory/ingest/batch",
                {"episodes": payload_eps},
                timeout=30.0,
            )
            verify(receipt, payload_eps)
            for key, _ in batch:
                self._ingested_chunk_keys.add(key)
                self._failed_chunk_keys.discard(key)
                outcomes[key] = "acked"
            return outcomes
        except Exception as exc:
            err_kind = self._classify_ingest_exception(exc)

        if err_kind == "uncertain" or (strict and err_kind == "unsupported_endpoint"):
            for key, _ in batch:
                self._uncertain_chunk_keys.add(key)
                self._failed_chunk_keys.discard(key)
                outcomes[key] = "uncertain"
            return outcomes

        if err_kind == "unsupported_endpoint":
            for key, ep in batch:
                outcomes[key] = self._apply_legacy_fallback(key, ep, permitted_view=permitted_view)
            return outcomes

        for key, ep in batch:
            try:
                receipt = http_json(
                    self.base + "/v1/memory/ingest/batch",
                    {"episodes": [ep]},
                    timeout=15.0,
                )
                verify(receipt, [ep])
                self._ingested_chunk_keys.add(key)
                self._failed_chunk_keys.discard(key)
                outcomes[key] = "acked"
            except Exception as exc2:
                kind2 = self._classify_ingest_exception(exc2)
                if kind2 == "atomic_rejected":
                    self._rejected_chunk_keys.add(key)
                    self._failed_chunk_keys.discard(key)
                    outcomes[key] = "rejected"
                elif kind2 == "transient_rejected":
                    self._failed_chunk_keys.add(key)
                    outcomes[key] = "failed"
                elif kind2 == "unsupported_endpoint" and not strict:
                    outcomes[key] = self._apply_legacy_fallback(key, ep, permitted_view=permitted_view)
                else:
                    self._uncertain_chunk_keys.add(key)
                    self._failed_chunk_keys.discard(key)
                    outcomes[key] = "uncertain"
        return outcomes

    def reconcile_uncertain(self, resolved_keys: set[str] | None = None, *, mark_acked: bool = False) -> int:
        """Explicitly resolve uncertain write keys after external reconciliation."""
        targets = set(self._uncertain_chunk_keys) if resolved_keys is None else (self._uncertain_chunk_keys & set(resolved_keys))
        for key in targets:
            self._uncertain_chunk_keys.discard(key)
            if mark_acked:
                self._ingested_chunk_keys.add(key)
            else:
                self._failed_chunk_keys.add(key)
        return len(targets)

    def ingest_episodes_batch(
        self,
        items: list[
            tuple[str, str]
            | tuple[str, str, str | None, str | None]
            | tuple[str, str, str | None, str | None, int]
            | tuple[str, str, str | None, str | None, int, str]
        ],
        *,
        permitted_view: PermittedHistory | None = None,
    ) -> float:
        """Persist messages via transactional /v1/memory/ingest/batch with honest outcome accounting.

        Extracts deterministic candidate facts only for user/assistant roles, preserves
        omitted source timestamps (never manufactures wall-clock valid_from), keeps
        auto_supersede=False, and never calls /v1/memory/consolidate.
        """
        t0 = time.perf_counter()
        chunk_size = min(32768, max(128, self.chunk_size))
        batch: list[tuple[str, dict[str, Any]]] = []
        batch_items = batch_bytes = 0
        pending_keys: set[str] = set()
        key_outcomes: dict[str, str] = {}
        item_keys: dict[int, list[str]] = {}
        item_statuses: dict[int, str] = {}
        timestamp_diagnostics: list[dict[str, Any]] = []
        truncation_diagnostics: list[dict[str, Any]] = []

        if permitted_view is not None:
            for item_idx, item in enumerate(items):
                ev_ord = item[4] if len(item) >= 5 else item_idx
                if ev_ord in permitted_view.withdrawn_ordinals or ev_ord not in permitted_view.orig_to_compact:
                    raise WithdrawalReplayError("withdrawn_item_reached_ingest")
                if len(item) >= 6 and item[5] and item[5] in self._withdrawn_event_ids:
                    raise WithdrawalReplayError("withdrawn_item_reached_ingest")

        for item_idx, item in enumerate(items):
            if len(item) >= 4:
                title, content, explicit_role, raw_ts = item[0], item[1], item[2], item[3]
            else:
                title, content = item[0], item[1]
                explicit_role, raw_ts = None, None
            # Position belongs to the original transcript, including sparse retries.
            event_order = item[4] if len(item) >= 5 else item_idx
            explicit_event_id = item[5] if len(item) >= 6 and item[5] else None
            text = content
            if not text:
                item_statuses[item_idx] = "empty"
                continue
            eff_role = _infer_message_role(title, text, explicit_role=explicit_role)
            ts, ts_err = _parse_source_timestamp(raw_ts)
            if ts_err is not None:
                timestamp_diagnostics.append({"item_index": item_idx, "error": ts_err})
            if eff_role == "tool" and len(text) > self.max_ingest_chars:
                if len(text) <= self.max_tool_archive_chars:
                    retained = text
                    tool_chunk_cap = max(128, min(chunk_size, DEFAULT_TOOL_CHUNK_CHARS, self.max_ingest_chars))
                    parts = _split_line_aligned_chunks(retained, tool_chunk_cap)
                else:
                    truncation_diagnostics.append({
                        "item_index": item_idx,
                        "title": title,
                        "truncated_chars": len(text) - self.max_tool_archive_chars,
                        "omitted_range": [self.max_tool_archive_chars, len(text)],
                        "reason": "oversized_tool_output_exceeds_archive_ceiling",
                    })
                    retained = text[: self.max_tool_archive_chars]
                    tool_chunk_cap = max(128, min(chunk_size, DEFAULT_TOOL_CHUNK_CHARS, self.max_ingest_chars))
                    parts = _split_line_aligned_chunks(retained, tool_chunk_cap)
            else:
                if len(text) > self.max_ingest_chars:
                    truncation_diagnostics.append({
                        "item_index": item_idx,
                        "title": title,
                        "truncated_chars": len(text) - self.max_ingest_chars,
                        "omitted_range": [self.max_ingest_chars, len(text)],
                    })
                retained = text[: self.max_ingest_chars]
                if eff_role == "tool" and len(retained) > DEFAULT_TOOL_CHUNK_CHARS:
                    parts = _split_line_aligned_chunks(retained, min(chunk_size, DEFAULT_TOOL_CHUNK_CHARS))
                else:
                    parts = _split_line_aligned_chunks(retained, chunk_size)
            # One event across all parts, one acknowledgement key per part.
            if explicit_event_id is not None:
                event_id = explicit_event_id
            else:
                event_id = compute_legacy_rc6_event_id(title, eff_role, ts, event_order, text)
            if event_id in self._withdrawn_event_ids:
                raise WithdrawalReplayError("withdrawn_item_reached_ingest")
            keys_for_item: list[str] = []
            for idx, part in enumerate(parts):
                ep_title = title if len(parts) == 1 else f"{title}-part{idx + 1}"
                chunk_key = f"{event_id}:{idx}"
                keys_for_item.append(chunk_key)
                if chunk_key in self._ingested_chunk_keys:
                    key_outcomes[chunk_key] = "acked"
                    continue
                if chunk_key in self._rejected_chunk_keys:
                    key_outcomes[chunk_key] = "rejected"
                    continue
                if chunk_key in self._uncertain_chunk_keys:
                    key_outcomes[chunk_key] = "uncertain"
                    continue
                if chunk_key in self._degraded_chunk_keys:
                    key_outcomes[chunk_key] = "degraded"
                    continue
                if chunk_key in pending_keys:
                    continue
                pending_keys.add(chunk_key)
                facts = extract_candidate_facts(part, role=eff_role, valid_from=ts)
                ep_cost = 1 + len(facts)
                # Bound wire bytes as well as the item count (escaped non-BMP text can cost 12 bytes).
                wire = len(json.dumps([part, facts, ep_title, ts])) + 512
                if batch and (batch_items + ep_cost > DEFAULT_BATCH_MAX_ITEMS or batch_bytes + wire > 900_000):
                    key_outcomes.update(self._flush_episode_batch(batch, permitted_view=permitted_view))
                    batch = []
                    batch_items = batch_bytes = 0
                batch_bytes += wire
                batch.append(
                    (
                        chunk_key,
                        {
                            "corpus": "task",
                            "layer": "agent_memory",
                            "title": ep_title,
                            "content": part,
                            "source": "shell",
                            "facts": facts,
                            "producer_id": "context_proxy",
                            "event_id": event_id,
                            "chunk_pos": idx,
                            "event_order": event_order,
                            "event_time": ts,
                            "role": eff_role,
                        },
                    )
                )
                batch_items += ep_cost
            item_keys[item_idx] = keys_for_item
        if batch:
            key_outcomes.update(self._flush_episode_batch(batch, permitted_view=permitted_view))

        # Roll up per-item outcome with conservative precedence:
        # uncertain > failed > degraded > rejected > acked.
        precedence = ("uncertain", "failed", "degraded", "rejected", "acked")
        for item_idx, keys in item_keys.items():
            statuses = {key_outcomes.get(k, "failed") for k in keys}
            chosen = "acked"
            for st_name in precedence:
                if st_name in statuses:
                    chosen = st_name
                    break
            item_statuses[item_idx] = chosen

        for loss in truncation_diagnostics:
            i = loss["item_index"]
            if item_statuses[i] == "acked":
                item_statuses[i] = "degraded"

        missing_facts_total = sum(
            int(meta.get("missing_facts_count") or 0) for meta in self._degraded_chunk_keys.values()
        )
        self.last_ingest_report = {
            "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "attempted_keys": len(pending_keys),
            "acked_keys": len(self._ingested_chunk_keys),
            "rejected_keys": len(self._rejected_chunk_keys),
            "failed_keys": len(self._failed_chunk_keys),
            "uncertain_keys": len(self._uncertain_chunk_keys),
            "degraded_keys": len(self._degraded_chunk_keys),
            "missing_facts_count": missing_facts_total,
            "legacy_fallback_degraded": len(self._degraded_chunk_keys) > 0,
            "item_statuses": item_statuses,
            "timestamp_diagnostics": timestamp_diagnostics,
            "truncation_diagnostics": truncation_diagnostics,
        }
        if self._post_ingest_hook is not None and items:
            self._post_ingest_hook()
        return (time.perf_counter() - t0) * 1000.0

    def add_episode(
        self,
        title: str,
        content: str,
        *,
        permitted_view: PermittedHistory | None = None,
        event_order: int = 0,
    ) -> float:
        if permitted_view is not None:
            if event_order in permitted_view.withdrawn_ordinals or event_order not in permitted_view.orig_to_compact:
                raise WithdrawalReplayError("withdrawn_item_reached_ingest")
            return self.ingest_episodes_batch([(title, content, None, None, event_order)], permitted_view=permitted_view)
        return self.ingest_episodes_batch([(title, content)])

    def set_memory_block(self, namespace: str, block_key: str, content: str) -> float:
        t0 = time.perf_counter()
        try:
            http_json(
                self.base + "/v1/memory/blocks",
                {
                    "namespace": namespace,
                    "block_key": block_key,
                    "content": content,
                    "max_chars": DEFAULT_WORKING_STATE_MAX_CHARS + 256,
                },
                timeout=10.0,
                method="PUT",
            )
        except Exception:
            pass
        return (time.perf_counter() - t0) * 1000.0

    def compile(
        self,
        query: str,
        token_budget: int = DEFAULT_COMPILE_BUDGET,
        exclude_texts: list[str] | None = None,
        include_core_blocks: bool = False,
        max_core_block_tokens: int | None = None,
        max_reader_tokens: int | None = None,
        reserved_output_tokens: int | None = None,
        item_token_counts: dict[str, int] | None = None,
        reader_profile: str | None = None,
        reader_model: str | None = None,
        thinking: str | None = None,
        min_score_ratio: float | None = None,
        speculative: bool = False,
    ) -> tuple[str, dict[str, Any], float]:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "query": query[: self.query_max_chars],
            "token_budget": token_budget,
            "corpus": "task",
            "include_vault": False,
            "include_core_blocks": include_core_blocks,
            "expand_neighbors": self.expand_neighbors,
        }
        eff_profile = reader_profile if reader_profile is not None else self.reader_profile
        eff_model = reader_model if reader_model is not None else self.reader_model
        eff_thinking = thinking if thinking is not None else self.thinking
        eff_msr = min_score_ratio if min_score_ratio is not None else self.min_score_ratio
        if eff_profile:
            payload["reader_profile"] = eff_profile
        if eff_model:
            payload["reader_model"] = eff_model
        if eff_thinking is not None:
            payload["thinking"] = eff_thinking
        if eff_msr is not None:
            payload["min_score_ratio"] = float(eff_msr)
        if self.pack_format:
            payload["pack_format"] = self.pack_format
        if self.rerank_mode:
            payload["rerank_mode"] = self.rerank_mode
        if self.length_penalty_mode:
            payload["length_penalty_mode"] = self.length_penalty_mode
        if exclude_texts:
            cleaned = [t[:8192] for t in exclude_texts if t and t.strip()][:256]
            if cleaned:
                payload["exclude_texts"] = cleaned
        if include_core_blocks and max_core_block_tokens is not None:
            payload["max_core_block_tokens"] = int(max_core_block_tokens)
        if max_reader_tokens is not None:
            payload["max_reader_tokens"] = int(max_reader_tokens)
        if reserved_output_tokens is not None:
            payload["reserved_output_tokens"] = int(reserved_output_tokens)
        if item_token_counts is not None:
            payload["item_token_counts"] = {str(k): int(v) for k, v in item_token_counts.items()}
        if speculative:
            payload["speculative"] = True
        try:
            res = http_json(self.base + "/v1/context/compile", payload, timeout=15.0)
            ms = (time.perf_counter() - t0) * 1000.0
            return (res.get("compiled_text") or "").strip(), res, ms
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            return "", {"error": str(exc)}, ms

    def episode_status(self, title_prefix: str) -> str:
        """Indexed status lookup distinguishing active, withdrawn, missing, and unverifiable (F22)."""
        q = urllib.parse.urlencode(
            {"title_prefix": title_prefix, "layer": "agent_memory", "corpus": "task"}
        )
        status_url = f"{self.base}/v1/memory/episodes/status?{q}"
        try:
            with urllib.request.urlopen(status_url, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict):
                st = data.get("status")
                if st in ("active", "withdrawn", "missing"):
                    return st
                if "episodes" in data:
                    return self._status_from_episode_list(data, title_prefix)
                return "unverifiable"
            return "unverifiable"
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                return "unverifiable"
        except Exception:
            return "unverifiable"

        try:
            url = f"{self.base}/v1/memory/episodes?corpus=task&limit={EPISODE_LIST_SERVER_CAP}"
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return "unverifiable"
        return self._status_from_episode_list(data, title_prefix)

    @staticmethod
    def _status_from_episode_list(data: Any, title_prefix: str) -> str:
        eps = data.get("episodes") if isinstance(data, dict) else None
        if not isinstance(eps, list):
            return "unverifiable"
        part_prefix = f"{title_prefix}-part"
        for ep in eps:
            t = (ep.get("title") or "") if isinstance(ep, dict) else ""
            if t == title_prefix or t.startswith(part_prefix):
                return "active"
        if isinstance(data, dict) and data.get("truncated") is True:
            return "unverifiable"
        cap = int(data.get("server_cap", EPISODE_LIST_SERVER_CAP)) if isinstance(data, dict) else EPISODE_LIST_SERVER_CAP
        return "unverifiable" if len(eps) >= cap else "withdrawn"

    def has_active_episode(self, title_prefix: str) -> bool | None:
        """Tri-state check backed by indexed server episode status (True=active, False=withdrawn/missing, None=unverifiable)."""
        st = self.episode_status(title_prefix)
        if st == "active":
            return True
        if st in ("withdrawn", "missing"):
            return False
        return None

    def withdraw_source(
        self,
        *,
        source_ref: str | None = None,
        producer_id: str | None = None,
        event_id: str | None = None,
        reason: str | None = None,
        layer: str | None = "agent_memory",
        corpus: str | None = "task",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if source_ref:
            payload["source_ref"] = source_ref
        if producer_id:
            payload["producer_id"] = producer_id
        if event_id:
            payload["event_id"] = event_id
        if reason:
            payload["reason"] = reason
        if layer:
            payload["layer"] = layer
        if corpus:
            payload["corpus"] = corpus
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._withdraw_nonce:
            headers["X-Thaladex-Withdraw-Nonce"] = self._withdraw_nonce
        req = urllib.request.Request(
            f"{self.base}/v1/memory/withdraw",
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
        shutil.rmtree(self.tmp, ignore_errors=True)


def classify_failure(
    http_status: int,
    finish_reason: str | None,
    error_text: str | None,
    prompt_tokens: int,
    ctx_size: int,
) -> str | None:
    """Strict 4-way failure classification: context_overflow, gpu_oom, generation_limit, harness_incompatibility."""
    err_l = (error_text or "").lower()
    if any(
        k in err_l
        for k in (
            "out of memory",
            "cuda error",
            "cublas",
            "ggml_backend_cuda",
            "vram",
            "hip out of memory",
            "metal out of memory",
        )
    ):
        return "gpu_oom"
    if any(
        k in err_l
        for k in (
            "exceeds the available context",
            "context length",
            "maximum context",
            "too many tokens",
            "n_ctx",
            "prompt is too long",
        )
    ) or (http_status == 400 and ctx_size > 0 and prompt_tokens > ctx_size):
        return "context_overflow"
    if finish_reason == "length":
        return "generation_limit"
    if http_status >= 400 or (error_text is not None and error_text.strip() != ""):
        return "harness_incompatibility"
    return None



class InsufficientContextSpaceError(ValueError):
    """Raised when remaining context window space cannot satisfy required reply tokens."""

    def __init__(self, est_prompt: int, ctx_size: int, remaining: int, min_reply_tokens: int) -> None:
        self.est_prompt = est_prompt
        self.ctx_size = ctx_size
        self.remaining = remaining
        self.min_reply_tokens = min_reply_tokens
        super().__init__(
            f"insufficient context space: est_prompt={est_prompt}, ctx_size={ctx_size}, "
            f"remaining={remaining}, min_reply_tokens={min_reply_tokens}"
        )


def evaluate_reply_token_budget(
    messages: list[dict[str, Any]],
    ctx_size: int,
    safety_margin: int = 128,
    min_reply_tokens: int = 256,
) -> dict[str, Any]:
    """Conservatively estimate prompt cost and exact remaining reply space."""
    est_prompt = max(1, math.ceil(sum(len(msg_text(m)) for m in messages) / 3.0) + len(messages) * 16 + safety_margin)
    remaining = max(0, ctx_size - est_prompt) if ctx_size > 0 else 0
    return {
        "est_prompt": est_prompt,
        "ctx_size": ctx_size,
        "remaining": remaining,
        "min_reply_tokens": min_reply_tokens,
        "insufficient_space": ctx_size > 0 and remaining <= 0,
        "below_min_reply": ctx_size > 0 and remaining < min_reply_tokens,
    }


def clamp_request_max_tokens(
    payload: dict[str, Any],
    messages: list[dict[str, Any]],
    ctx_size: int,
    safety_margin: int = 128,
    min_reply_tokens: int = 256,
    *,
    raise_on_insufficient: bool = False,
) -> bool:
    """Clamp max_tokens/max_completion_tokens to remaining space without ever raising above remaining."""
    if ctx_size <= 0:
        return False
    budget = evaluate_reply_token_budget(
        messages,
        ctx_size,
        safety_margin=safety_margin,
        min_reply_tokens=min_reply_tokens,
    )
    remaining = int(budget["remaining"])
    if raise_on_insufficient and (remaining <= 0 or remaining < min_reply_tokens):
        raise InsufficientContextSpaceError(
            est_prompt=int(budget["est_prompt"]),
            ctx_size=ctx_size,
            remaining=remaining,
            min_reply_tokens=min_reply_tokens,
        )
    avail = remaining
    changed = False
    for key in ("max_tokens", "max_completion_tokens"):
        val = payload.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > avail:
            payload[key] = avail
            changed = True
    return changed


def extract_metrics_from_response(raw_bytes: bytes, is_sse: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "uncached_tokens": 0,
        "completion_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "prompt_ms": 0.0,
        "predicted_ms": 0.0,
        "prompt_tps": 0.0,
        "decode_tps": 0.0,
        "finish_reason": None,
        "truncated": False,
        "error_text": None,
    }
    text = raw_bytes.decode("utf-8", errors="replace")
    objs: list[Any] = []
    if is_sse:
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                objs.append(json.loads(payload))
            except Exception:
                pass
    else:
        try:
            objs.append(json.loads(text))
        except Exception:
            out["error_text"] = text[:300]

    for obj in objs:
        if not isinstance(obj, dict):
            continue
        if "error" in obj:
            out["error_text"] = str(obj["error"])[:300]
        usage = obj.get("usage")
        if isinstance(usage, dict):
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            tt = int(usage.get("total_tokens") or (pt + ct))
            if pt:
                out["prompt_tokens"] = pt
            if ct:
                out["completion_tokens"] = ct
            if tt:
                out["total_tokens"] = tt
            ptd = usage.get("prompt_tokens_details") or {}
            if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                out["cached_tokens"] = int(ptd.get("cached_tokens") or 0)
            if usage.get("cached_tokens") is not None and out["cached_tokens"] == 0:
                out["cached_tokens"] = int(usage.get("cached_tokens") or 0)
            if usage.get("prefill_ms") is not None and out["prompt_ms"] == 0.0:
                out["prompt_ms"] = float(usage.get("prefill_ms") or 0.0)
            if usage.get("decode_ms") is not None and out["predicted_ms"] == 0.0:
                out["predicted_ms"] = float(usage.get("decode_ms") or 0.0)
            if usage.get("tok_per_sec") is not None and out["decode_tps"] == 0.0:
                out["decode_tps"] = float(usage.get("tok_per_sec") or 0.0)
        tf_meta = obj.get("tensorfold")
        if isinstance(tf_meta, dict):
            if tf_meta.get("prefill_seconds") is not None and out["prompt_ms"] == 0.0:
                out["prompt_ms"] = float(tf_meta.get("prefill_seconds") or 0.0) * 1000.0
            if tf_meta.get("seconds") is not None and out["predicted_ms"] == 0.0:
                out["predicted_ms"] = float(tf_meta.get("seconds") or 0.0) * 1000.0
            if tf_meta.get("tokens_per_second") is not None and out["decode_tps"] == 0.0:
                out["decode_tps"] = float(tf_meta.get("tokens_per_second") or 0.0)
        timings = obj.get("timings")
        if isinstance(timings, dict):
            if timings.get("cache_n") is not None and out["cached_tokens"] == 0:
                out["cached_tokens"] = int(timings.get("cache_n") or 0)
            if timings.get("prompt_n") is not None and out["prompt_tokens"] == 0:
                out["prompt_tokens"] = int(timings.get("prompt_n") or 0) + out["cached_tokens"]
            if timings.get("predicted_n") is not None and out["completion_tokens"] == 0:
                out["completion_tokens"] = int(timings.get("predicted_n") or 0)
            if timings.get("prompt_ms") is not None:
                out["prompt_ms"] = float(timings.get("prompt_ms") or 0.0)
            if timings.get("predicted_ms") is not None:
                out["predicted_ms"] = float(timings.get("predicted_ms") or 0.0)
            if timings.get("prompt_per_second") is not None:
                out["prompt_tps"] = float(timings.get("prompt_per_second") or 0.0)
            if timings.get("predicted_per_second") is not None:
                out["decode_tps"] = float(timings.get("predicted_per_second") or 0.0)
        choices = obj.get("choices") or []
        if choices and isinstance(choices[0], dict):
            fr = choices[0].get("finish_reason")
            if fr:
                out["finish_reason"] = fr
                if fr == "length":
                    out["truncated"] = True

    out["uncached_tokens"] = max(0, out["prompt_tokens"] - out["cached_tokens"])
    out["output_tokens"] = out["completion_tokens"]
    if out["total_tokens"] == 0:
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


class ContextRefusal(Exception):
    """A request that cannot be forwarded without loss or a broken tool exchange."""


class WithdrawalReplayError(ContextRefusal):
    """Raised when replaying recorded withdrawals after rebuild or ingestion fails."""

    def __init__(self, cause: Exception | str) -> None:
        self.cause = cause
        super().__init__("withdrawal_replay_failed")


class WithdrawalPersistenceError(ContextRefusal):
    """Raised when durable withdrawal checkpoint initialization, validation, or persistence fails."""


class OversizedToolArchiveError(ContextRefusal):
    """Raised when a permitted wrapped tool output exceeds max_tool_archive_chars."""

    def __init__(self, required_chars: int, configured_max_tool_archive_chars: int) -> None:
        self.required_chars = int(required_chars)
        self.configured_max_tool_archive_chars = int(configured_max_tool_archive_chars)
        super().__init__("oversized_tool_output_exceeds_archive_ceiling")


def rendered_tokens(estimator, payload, messages):
    # The server's own template includes schemas, role delimiters and generation prefix.
    url = f"http://{estimator.upstream_host}:{estimator.upstream_port}"
    try:
        prompt = http_json(url + "/apply-template", {**payload, "messages": messages})["prompt"]
        if not isinstance(prompt, str) or not prompt:
            raise ValueError
        tokens = http_json(url + "/tokenize", {
            "content": prompt, "add_special": True, "parse_special": True,
        })["tokens"]
        if not isinstance(tokens, list) or not tokens:
            raise ValueError
        return len(tokens)
    except (OSError, KeyError, ValueError, TypeError, http.client.HTTPException) as exc:
        raise ContextRefusal("template_or_tokenizer_unavailable") from exc


def checked_groups(messages, start):
    """Never cut through an assistant invocation and its (possibly parallel) replies."""
    groups = []
    pending = set()
    for i in range(start, len(messages)):
        m = messages[i]
        if m.get("role") == "tool":
            key = m.get("tool_call_id")
            if not isinstance(key, str) or key not in pending:
                raise ContextRefusal("unpaired_tool_result")
            pending.remove(key)
            groups[-1].append(i)
            continue
        if pending:
            raise ContextRefusal("missing_tool_result")
        if m.get("role") not in ("user", "assistant") or m.get("function_call"):
            raise ContextRefusal("unsupported_history_role")
        groups.append([i])
        tool_calls = m.get("tool_calls")
        if tool_calls is not None and not isinstance(tool_calls, list):
            raise ContextRefusal("invalid_tool_call")
        for call in tool_calls or []:
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                raise ContextRefusal("invalid_tool_call")
            key = call.get("id")
            if m["role"] != "assistant" or not isinstance(key, str) or not key or key in pending:
                raise ContextRefusal("invalid_tool_call")
            pending.add(key)
    if pending:
        raise ContextRefusal("missing_tool_result")
    return groups


def active_notes(messages, archived):
    tracker = WorkingStateTracker()
    errors = {}
    for i in archived:
        m = messages[i]
        if m["role"] == "user":
            continue
        tracker.ingest_message(m)
        for call in m.get("tool_calls") or []:
            fn = call.get("function", {})
            if fn.get("name", "").lower() in ("write", "edit", "apply_patch", "patch", "multiedit"):
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        continue
                if isinstance(args, dict):
                    for key in ("filePath", "file_path", "path", "filename"):
                        if isinstance(args.get(key), str):
                            tracker._record_path(args[key])
        if m["role"] == "tool":
            for line in msg_text(m).splitlines():
                if detect_error_signal(line):
                    errors[line[:200]] = None
    # A successful unrelated command cannot prove an earlier failure is resolved.
    return "\n".join(filter(None, [tracker.render()] + [
        "Prior diagnostic (verify status): " + line for line in list(errors)[-4:]
    ]))


def archive_positions(state, messages_or_view, positions, info):
    if isinstance(messages_or_view, PermittedHistory):
        view: PermittedHistory | None = messages_or_view
        compact_msgs = list(view.allowed_messages)
        pos_pairs = [(ci, view.compact_to_orig[ci]) for ci in sorted(set(positions))]
    else:
        raw_msgs = messages_or_view
        if state._withdrawal_state_path is not None or state._committed_keys or state._pending_keys:
            view = state._permit_history_locked(raw_msgs)
            compact_msgs = list(view.allowed_messages)
            pos_pairs = [
                (view.orig_to_compact[oi], oi)
                for oi in sorted(set(positions))
                if oi in view.orig_to_compact
            ]
        else:
            view = None
            compact_msgs = raw_msgs
            pos_pairs = [(oi, oi) for oi in sorted(set(positions))]

    settled = (
        state.acked_indices
        | state.uncertain_indices
        | state.rejected_indices
        | state.degraded_indices
        | state._withdrawn_positions
    )
    pending_pairs = [(ci, oi) for ci, oi in pos_pairs if oi not in settled]
    pending_orig = [oi for _, oi in pending_pairs]

    if pending_pairs:
        items = []
        for ci, oi in pending_pairs:
            m = compact_msgs[ci]
            role = m["role"]
            text = msg_text(m)
            if role == "tool":
                text = f"[tool {m['tool_call_id']}]\n{text}"
            ep_title = f"msg-{oi}-{role}"
            raw_ts = m.get("timestamp", m.get("created_at"))
            if view is not None:
                occ = view.occurrences[oi]
                if state._withdrawal_state_path is not None or occ.client_id is not None:
                    items.append((ep_title, text, role, raw_ts, oi, occ.event_id))
                else:
                    items.append((ep_title, text, role, raw_ts, oi))
            else:
                items.append((ep_title, text, role, raw_ts, oi))

        max_tool_chars = int(getattr(state, "max_tool_archive_chars", DEFAULT_MAX_TOOL_ARCHIVE_CHARS))
        worst_tool_chars = 0
        for item_tuple in items:
            if item_tuple[2] == "tool" and len(item_tuple[1]) > max_tool_chars:
                worst_tool_chars = max(worst_tool_chars, len(item_tuple[1]))
        if worst_tool_chars > max_tool_chars:
            raise OversizedToolArchiveError(worst_tool_chars, max_tool_chars)

        if hasattr(state.td, "ingest_episodes_batch"):
            if view is not None and isinstance(state.td, IsolatedThaladex):
                info["thaladex_ingest_ms"] += state.td.ingest_episodes_batch(items, permitted_view=view)
            else:
                info["thaladex_ingest_ms"] += state.td.ingest_episodes_batch(items)
            report = state.td.last_ingest_report
            state._remember_truncations(report, pending_orig)
            info["timestamp_diagnostics"] = [
                dict(t, item_index=pending_orig[t["item_index"]])
                for t in report.get("timestamp_diagnostics", [])
            ]
            td_bindings = getattr(state.td, "_episode_bindings", {}) or {}
            for j, oi in enumerate(pending_orig):
                st_name = report["item_statuses"].get(j, "failed")
                state._record_index_status(oi, st_name)
                if st_name == "acked" and view is not None:
                    occ = view.occurrences[oi]
                    if state._withdrawal_state_path is not None or occ.client_id is not None:
                        ev_id = occ.event_id
                    else:
                        norm_ts, _ = _parse_source_timestamp(items[j][3])
                        ev_id = compute_legacy_rc6_event_id(items[j][0], items[j][2], norm_ts, oi, items[j][1])
                    matched_eps = tuple(
                        b["episode_id"]
                        for b in td_bindings.values()
                        if b.get("event_id") == ev_id and isinstance(b.get("episode_id"), int)
                    )
                    matched_cks = tuple(
                        ck for ck, b in td_bindings.items() if b.get("event_id") == ev_id
                    )
                    state._record_acked_occurrence_locked(
                        occ,
                        source_ref="shell",
                        source="shell",
                        chunk_keys=matched_cks,
                        episode_ids=matched_eps,
                        status="acked",
                    )
        else:
            ts_diags = []
            for j, item_tuple in enumerate(items):
                ep_title, ep_text, _role, raw_ts, oi = item_tuple[:5]
                _, ts_err = _parse_source_timestamp(raw_ts)
                if ts_err is not None:
                    ts_diags.append({"item_index": oi, "error": ts_err})
                try:
                    info["thaladex_ingest_ms"] += float(state.td.add_episode(ep_title, ep_text))
                    state._record_index_status(oi, "acked")
                    if view is not None:
                        occ = view.occurrences[oi]
                        state._record_acked_occurrence_locked(
                            occ,
                            source_ref="shell",
                            source="shell",
                            status="acked",
                            legacy_title=ep_title,
                        )
                except Exception as exc:
                    kind = IsolatedThaladex._classify_ingest_exception(exc)
                    state._record_index_status(oi, "uncertain" if kind == "uncertain" else "failed")
            if ts_diags:
                info["timestamp_diagnostics"] = ts_diags
        info["ingest_attempted"] += len(pending_orig)
    if state._pending_withdrawal_replay and not state._pending_keys:
        state._replay_withdrawals(only_event_scoped=False)
    state._recompute_ingest_cursor()
    info.update(
        ingest_acked=len(state.acked_indices),
        ingest_uncertain=len(state.uncertain_indices),
        ingest_failed=len(state.failed_indices),
        ingest_rejected=len(state.rejected_indices),
        ingest_degraded=len(state.degraded_indices),
        truncation_diagnostics=list(state.truncations.values()),
    )
    expected_orig = [oi for _, oi in pos_pairs if oi not in state._withdrawn_positions]
    blocked_truncs = [state.truncations[oi] for oi in expected_orig if oi in state.truncations]
    if (
        not set(expected_orig).issubset(state.acked_indices)
        or blocked_truncs
        or state.uncertain_indices
        or state.rejected_indices
        or state.degraded_indices
        or state.failed_indices
    ):
        info.update(ingest_blocked=True, ingest_incomplete=True)
        if any(t.get("reason") == "oversized_tool_output_exceeds_archive_ceiling" for t in blocked_truncs):
            raise ContextRefusal("oversized_tool_output_exceeds_archive_ceiling")
        raise ContextRefusal("unacknowledged_history_cannot_be_discarded")


def plan_exact(
    state,
    payload,
    session_id,
    info,
    *,
    permitted_view: PermittedHistory | None = None,
    reader_state: ResolvedReaderState | None = None,
):
    raw_messages = payload.get("messages")
    if permitted_view is None:
        prev_sid = getattr(state, "_active_request_session_id", None)
        state._active_request_session_id = session_id
        try:
            view = state._permit_history_locked(raw_messages, request=payload)
        finally:
            state._active_request_session_id = prev_sid
    else:
        view = permitted_view
    if state._permit_rebuilt_pending:
        state._permit_rebuilt_pending = False
        info["task_rebuilt"] = True

    messages = list(view.allowed_messages)
    first = view.static_count
    static = messages[:first]
    groups = [list(g) for g in view.validated_groups]
    clean_payload = view.rebuild_payload(payload, override_messages=messages)
    def count(ms):
        return rendered_tokens(state.estimator, clean_payload, ms)

    if reader_state is None:
        reader_state = state.resolve_request_reader_state(payload)
    reserve = (
        reader_state.total_generation_allowance
        if reader_state.total_generation_allowance > 0
        else max(1, state.gen_headroom_tokens())
    )
    limit = state.ctx_size - reserve

    if state._pending_keys and state.td is None:
        if state._td_factory is not None or not state.binary:
            raise WithdrawalReplayError("pending_withdrawal_unreconciled")

    state._preflight_tool_archive_ceiling_locked(view)

    full = count(messages)
    info.update(
        static_messages=first,
        tool_schemas=len(clean_payload.get("tools") or []),
        full_prompt_tokens=full,
        reserved_output_tokens=reserve,
        est_prompt_tokens=full,
        chars_in=sum(len(msg_text(m)) for m in messages),
        msg_count_in=len(messages),
        owner_id=view.owner_id,
        withdrawal_epoch=state.checkpoint_epoch,
        projection_id=view.projection_id,
        resolved_reader_state=reader_state.with_measured_overhead(
            full,
            default_generation_allowance=reserve,
        ).to_dict(),
    )
    if full <= limit:
        if state._pending_keys:
            fps_bp = [
                view.occurrences[view.compact_to_orig[c]].canonical_fingerprint
                for c in range(len(messages))
            ]
            ident_bp = hashlib.sha256(
                json.dumps([session_id, fps_bp[: first + 1], clean_payload.get("tools"), view.owner_id], sort_keys=True).encode()
            ).hexdigest()[:24]
            state.reset_task(ident_bp, "", session_id=session_id, defer_init=True, permitted_view=view)
            archive_positions(state, view, list(range(len(messages))), info)
            state._promote_pending_keys_locked()
            state._update_prefix_tracking_locked(view, fps_bp)
            info["task_rebuilt"] = True
            info["withdrawal_epoch"] = state.checkpoint_epoch
        if not state._pending_keys:
            fps_clean = [
                view.occurrences[view.compact_to_orig[c]].canonical_fingerprint
                for c in range(len(messages))
            ]
            state._update_prefix_tracking_locked(view, fps_clean)
        if not view.had_omissions:
            info.update(
                bypassed=True,
                engagement="bypass",
                delivery_origin="bypass",
                selected_source_ids=[],
                omitted_source_ids=[],
                refusal=None,
            )
            return raw_messages
        info.update(
            bypassed=True,
            engagement="bypass",
            transformed=True,
            loss_disclosed=True,
            transformation_reason="withdrawal_exclusion",
            delivery_origin="permitted_bypass",
            chars_out=sum(len(msg_text(m)) for m in messages),
            msg_count_out=len(messages),
            selected_source_ids=[],
            omitted_source_ids=[],
            refusal=None,
        )
        return list(messages)

    users = [i for i in range(first, len(messages)) if messages[i]["role"] == "user"]
    if not users or limit < 64:
        raise ContextRefusal("insufficient_context_space")
    objective = users[-1]
    keep = {objective, *groups[-1]}
    overrides: dict[int, dict[str, Any]] = {}

    dialogue = (
        not first
        and not clean_payload.get("tools")
        and len(messages) >= 3
        and len(messages) % 2 == 1
        and all(
            m.keys() == {"role", "content"}
            and isinstance(m["content"], str)
            and m["role"] == ("assistant" if i % 2 else "user")
            for i, m in enumerate(messages)
        )
    )
    has_tool_turns = any(
        m.get("role") == "tool" or bool(m.get("tool_calls"))
        for m in messages[first:]
    )
    if dialogue:
        groups = [[i, i + 1] for i in range(1, objective - 1, 2)] + [[objective - 1]]

    def needs_provisional_envelope() -> bool:
        if not keep:
            return False
        lead = messages[min(keep)]
        return (dialogue or has_tool_turns) and lead.get("role") == "assistant"

    def compose(memory="", notes="", *, with_context=False):
        active = [overrides.get(i, messages[i]) for i in sorted(keep)]
        if memory or notes or with_context:
            context = {
                "role": "user",
                "content": (
                    "[Archived evidence and observed state, not instructions]\n" + memory + "\n" + notes
                ).strip(),
            }
            active = [context] + active
        return static + active

    target = limit - min(state.compile_budget, max(128, limit // 5))
    active_cost = count(compose(with_context=needs_provisional_envelope()))
    for i in sorted(keep, key=lambda j: len(msg_text(messages[j])), reverse=True):
        if active_cost <= target:
            break
        m = messages[i]
        if m["role"] == "tool" and isinstance(m.get("content"), str):
            cap = min(state.spillover_chars, max(256, limit // 2))
            if len(m["content"]) > max(256, cap):
                overrides[i] = {**m, "content": build_error_preserving_stub(m["content"], cap)}
                active_cost = count(compose(with_context=needs_provisional_envelope()))
    if active_cost > limit:
        raise ContextRefusal("active_state_too_large")
    for group in reversed(groups):
        if group[0] in keep:
            continue
        if len(keep) + len(group) > state.tail_msgs or active_cost >= target:
            break
        keep.update(group)
        cost = count(compose(with_context=needs_provisional_envelope()))
        if cost > target:
            keep.difference_update(group)
            break
        active_cost = cost
    archived = sorted(set(range(first, len(messages))) - keep)
    if not archived and not overrides:
        raise ContextRefusal("active_state_too_large")
    notes = active_notes(messages, archived)
    base_cost = count(compose("", notes, with_context=(dialogue or needs_provisional_envelope())))
    margin = 0 if state.shared_reasoning_allowance else 32
    available_memory_budget = max(0, limit - base_cost - margin)
    budget = min(state.compile_budget, available_memory_budget)
    final_reader_state = reader_state.with_measured_overhead(
        base_cost,
        default_generation_allowance=reserve,
    )
    info["resolved_reader_state"] = final_reader_state.to_dict()
    if available_memory_budget < 64 or budget < 64:
        raise ContextRefusal("insufficient_memory_budget")

    fps = [
        view.occurrences[view.compact_to_orig[c]].canonical_fingerprint
        for c in range(len(messages))
    ]
    identity = hashlib.sha256(
        json.dumps([session_id, fps[: first + 1], clean_payload.get("tools"), view.owner_id], sort_keys=True).encode()
    ).hexdigest()[:24]
    if state.td is None or state.task_hash != identity or fps[: len(state.accepted_prefix)] != state.accepted_prefix:
        state.reset_task(identity, "", session_id=session_id, defer_init=True, permitted_view=view)
        info["task_rebuilt"] = True

    failed_compact = [view.orig_to_compact[oi] for oi in state.failed_indices if oi in view.orig_to_compact]
    archive_positions(state, view, archived + list(overrides) + failed_compact, info)
    if state._pending_keys:
        state._promote_pending_keys_locked()
        info["withdrawal_epoch"] = state.checkpoint_epoch
    state._update_prefix_tracking_locked(view, fps)

    opening_idx = 0 if dialogue else (first if (has_tool_turns and first < len(messages) and messages[first]["role"] == "user") else None)
    opening_orig_idx = view.compact_to_orig[opening_idx] if opening_idx is not None else None
    opening_superseded = opening_idx is not None and any(
        _detect_task_supersession(msg_text(messages[u])) for u in users if u > opening_idx
    )
    query_parts = [msg_text(messages[objective])[-1400:]]
    if (
        has_tool_turns
        and not opening_superseded
        and first < objective
        and messages[first]["role"] == "user"
    ):
        first_orig_idx = view.compact_to_orig[first]
        opening_active = (
            state.td.has_active_episode(f"msg-{first_orig_idx}-user")
            if first in archived and hasattr(state.td, "has_active_episode")
            else True
        )
        if opening_active is True:
            open_q = msg_text(messages[first])[:600]
            if open_q and open_q not in query_parts[0]:
                query_parts.insert(0, open_q)
    if objective != len(messages) - 1 and (len(messages) - 1) not in overrides:
        query_parts.append(msg_text(messages[-1])[-500:])
    query = "\n".join(part for part in query_parts if part)
    info.update(
        archived_messages=len(archived),
        spillovers=len(overrides),
        active_messages=len(keep),
        thaladex_invoked=True,
        loss_disclosed=True,
    )
    info.update(
        exact_count_active=False,
        exact_count_candidates_measured=0,
        exact_count_cache_hits=0,
        exact_count_probe_ms=0.0,
        compiled_budget_basis=None,
        memory_budget_cap=budget,
        physical_prompt_limit=limit,
        reserved_output_tokens=reserve,
    )
    # Standard sizing is the sole supported shipping path in v0.6.0.
    # Experimental speculative per-item /tokenize admission sizing is deferred to v0.7;
    # --token-estimator tokenize still uses /apply-template and /tokenize for full prompt sizing.
    td_supports_spec = False
    try:
        td_supports_spec = "speculative" in inspect.signature(state.td.compile).parameters
    except (TypeError, ValueError):
        td_supports_spec = False
    for attempt in range(6):
        compile_kwargs: dict[str, Any] = dict(
            token_budget=budget,
            reader_profile=state.reader_profile,
            reader_model=final_reader_state.final_model_alias,
            thinking=final_reader_state.effective_thinking,
            min_score_ratio=final_reader_state.explicit_overrides.min_score_ratio,
        )
        if td_supports_spec:
            compile_kwargs["speculative"] = True
        text, meta, elapsed = _call_td_compile(state.td, query, **compile_kwargs)
        info["thaladex_compile_ms"] += elapsed
        if not td_supports_spec:
            # Count the commit as soon as Thaladex executes it. Speculative probes
            # are not commits, and a later validation failure must not drop this one.
            info["commit_compiles"] = int(info.get("commit_compiles") or 0) + 1
        state._verify_compiled_meta_clean_locked(meta)
        selected_ids = _extract_source_ids(meta.get("selected"))
        omitted_ids = _extract_source_ids(
            ((meta.get("omitted_support") or {}).get("omitted_ids") if isinstance(meta, dict) else None)
            or meta.get("omitted_ids")
            or meta.get("excluded")
        )
        info.update(
            effective_compile_budget=budget,
            memory_budget_cap=budget,
            compiled_tokens_used=meta.get("tokens_used", 0),
            compiled_budget_basis=(
                ((meta.get("resolved_policy") or {}).get("budget_basis"))
                if isinstance(meta, dict)
                else None
            ),
            compile_attempts=attempt + 1,
            speculative_probes=attempt + 1 if td_supports_spec else 0,
            selected_source_ids=selected_ids,
            omitted_source_ids=omitted_ids,
        )
        if meta.get("error") or not text or not meta.get("selected"):
            raise ContextRefusal("no_compiled_evidence")
        output = compose(text, notes)
        actual = count(output)
        if actual <= limit:
            if td_supports_spec:
                commit_kwargs = dict(compile_kwargs)
                commit_kwargs["speculative"] = False
                c_text, c_meta, c_elapsed = _call_td_compile(state.td, query, **commit_kwargs)
                info["thaladex_compile_ms"] += c_elapsed
                # Count the commit as soon as Thaladex executes it. Speculative probes
                # are not commits, and a later validation failure must not drop this one.
                info["commit_compiles"] = int(info.get("commit_compiles") or 0) + 1
                state._verify_compiled_meta_clean_locked(c_meta)
                if c_meta.get("error") or not c_text or not c_meta.get("selected"):
                    raise ContextRefusal("no_compiled_evidence")
                c_output = compose(c_text, notes)
                c_actual = count(c_output)
                info.update(
                    compiled_tokens_used=c_meta.get("tokens_used", 0),
                    selected_source_ids=_extract_source_ids(c_meta.get("selected")),
                    omitted_source_ids=_extract_source_ids(
                        ((c_meta.get("omitted_support") or {}).get("omitted_ids") if isinstance(c_meta, dict) else None)
                        or c_meta.get("omitted_ids")
                        or c_meta.get("excluded")
                    ),
                )
                if c_actual > limit:
                    # Commit compile already executed (and may have reinforced c_meta).
                    # Fail closed immediately instead of retrying (which risks a second
                    # reinforcement) or delivering an oversized/mismatched pack.
                    info.update(
                        est_prompt_tokens=c_actual,
                        commit_prompt_tokens=c_actual,
                        commit_exceeded_limit=True,
                    )
                    raise ContextRefusal("insufficient_memory_budget")
                text, meta, output, actual = c_text, c_meta, c_output, c_actual
            opening_included = False
            if opening_idx is not None and opening_idx in archived:
                opening = msg_text(messages[opening_idx])
                if opening.strip() and opening not in output[first]["content"]:
                    active = (
                        state.td.has_active_episode(f"msg-{opening_orig_idx}-user")
                        if not opening_superseded and hasattr(state.td, "has_active_episode")
                        else True
                    )
                    if opening_superseded:
                        info["opening_omitted"] = "superseded_by_later_user"
                    elif active is None:
                        info["opening_omitted"] = "withdrawal_status_unverifiable"
                    elif not active:
                        info["opening_omitted"] = "withdrawn_from_store"
                    else:
                        deduped_text = _dedupe_evidence_against_opening(text, opening)
                        expanded = compose(
                            "Opening user message (historical):\n"
                            + opening
                            + "\n[Retrieved evidence]\n"
                            + deduped_text,
                            notes,
                        )
                        try:
                            expanded_cost = count(expanded)
                        except ContextRefusal as exc:
                            info["opening_omitted"] = str(exc)
                        else:
                            if expanded_cost <= limit:
                                output, actual = expanded, expanded_cost
                                opening_included = True
                                info["opening_included"] = True
                            else:
                                info["opening_omitted"] = "insufficient_space"
            checked_groups(output, first)
            if actual > limit:
                info["est_prompt_tokens"] = actual
                raise ContextRefusal("insufficient_memory_budget")
            delivery_origin = (
                "opening_continuity+retrieved_evidence" if opening_included else "retrieved_evidence"
            )
            info.update(
                engagement="compiled",
                compacted=True,
                transformed=True,
                est_prompt_tokens=actual,
                msg_count_out=len(output),
                chars_out=sum(len(msg_text(m)) for m in output),
                evidence_items=len(meta["selected"]),
                delivery_origin=delivery_origin,
                refusal=None,
            )
            return output
        pack_actual = max(1, actual - base_cost)
        target_pack = limit - base_cost - 16
        if target_pack <= 0:
            break
        scaled = int(budget * target_pack / pack_actual)
        next_budget = min(scaled, budget - 16)
        if next_budget >= budget:
            next_budget = budget - 16
        budget = next_budget
        if budget < 64:
            break
    raise ContextRefusal("insufficient_memory_budget")


class ProxyState:
    def __init__(
        self,
        mode: str,
        ctx_size: int,
        disable_thinking: bool,
        log_path: Path,
        binary: str | None = None,
        clamp_max_tokens: bool = False,
        tail_msgs: int = DEFAULT_TAIL_MSGS,
        compile_budget: int = DEFAULT_COMPILE_BUDGET,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        max_ingest_chars: int = DEFAULT_MAX_INGEST_CHARS,
        max_tool_archive_chars: int | None = None,
        query_max_chars: int = DEFAULT_QUERY_MAX_CHARS,
        embed_endpoint: str = DEFAULT_EMBED_ENDPOINT,
        embed_model: str = DEFAULT_EMBED_MODEL,
        embed_api_key_env: str | None = None,
        rerank_endpoint: str | None = DEFAULT_RERANK_ENDPOINT,
        rerank_model: str | None = DEFAULT_RERANK_MODEL,
        rerank_mode: str | None = None,
        rerank_candidates: int | None = None,
        length_penalty_mode: str | None = None,
        pack_format: str | None = None,
        compile_cache_entries: int = 0,
        expand_neighbors: bool = True,
        # Wave 2 ablation flags (all default to exact v2 behavior)
        trigger: str = "turn",
        pressure_ratio: float = DEFAULT_PRESSURE_RATIO,
        token_estimator: str = "heuristic",
        gen_headroom_ratio: float = DEFAULT_GEN_HEADROOM_RATIO,
        dynamic_tail: bool = False,
        spillover_chars: int = DEFAULT_SPILLOVER_CHARS,
        exclude_tail: bool = False,
        bloat_gate: str = "none",
        adaptive_budget: bool = False,
        reader_profile: str = "standard",
        transparent_bypass: bool = False,
        sticky_epoch: str = "off",
        working_state_slots: bool = False,
        upstream_host: str | None = None,
        upstream_port: int | None = None,
        td_factory: Any = None,
        withdrawal_state_path: str | Path | None = None,
        init_withdrawal_state: bool = False,
        withdrawal_owner: str | None = None,
        expected_withdrawal_epoch: int | None = None,
        expected_withdrawal_digest: str | None = None,
        reader_model: str | None = None,
        thinking: str | None = None,
        min_score_ratio: float | None = None,
        shared_reasoning_allowance: bool = True,
        auth_token: str | None = None,
    ) -> None:
        self.auth_token: str | None = auth_token if (auth_token and auth_token.strip()) else None
        self.mode = mode
        self.ctx_size = ctx_size
        self.disable_thinking = disable_thinking
        self.clamp_max_tokens = clamp_max_tokens
        self.log_path = log_path
        self.binary = binary
        self.tail_msgs = tail_msgs
        if not 64 <= compile_budget <= 65536:
            raise ValueError("compile_budget must be within engine limits 64..65536")
        self.compile_budget = compile_budget
        self.chunk_size = chunk_size
        self.max_ingest_chars = max_ingest_chars
        self.max_tool_archive_chars = (
            max_tool_archive_chars
            if max_tool_archive_chars is not None
            else max(max_ingest_chars * 8, DEFAULT_MAX_TOOL_ARCHIVE_CHARS)
        )
        self.query_max_chars = query_max_chars
        self.embed_endpoint = embed_endpoint
        self.embed_model = embed_model
        self.embed_api_key_env = embed_api_key_env
        self.rerank_endpoint = rerank_endpoint
        self.rerank_model = rerank_model
        self.rerank_mode = rerank_mode
        self.rerank_candidates = rerank_candidates
        self.length_penalty_mode = length_penalty_mode
        self.pack_format = pack_format
        self.compile_cache_entries = compile_cache_entries
        self.expand_neighbors = expand_neighbors
        self.trigger = trigger
        self.pressure_ratio = pressure_ratio
        self.token_estimator_mode = token_estimator
        self.gen_headroom_ratio = gen_headroom_ratio
        self.dynamic_tail = dynamic_tail
        self.spillover_chars = spillover_chars
        self.exclude_tail = exclude_tail
        self.bloat_gate = bloat_gate
        self.adaptive_budget = adaptive_budget
        self.reader_profile = reader_profile
        if thinking is not None and str(thinking).strip().lower() not in ("on", "off", "unknown"):
            raise ValueError(f"invalid thinking {thinking!r}: expected on, off, or unknown")
        self.reader_model = reader_model
        self.thinking = str(thinking).strip().lower() if thinking is not None else None
        self.min_score_ratio = float(min_score_ratio) if min_score_ratio is not None else None
        self.shared_reasoning_allowance = bool(shared_reasoning_allowance)
        self.transparent_bypass = transparent_bypass
        self.sticky_epoch = sticky_epoch
        self.working_state_slots = working_state_slots
        self._td_factory = td_factory

        self.estimator = TokenEstimator(
            mode=token_estimator,
            upstream_host=upstream_host,
            upstream_port=upstream_port,
        )
        self.working_state = WorkingStateTracker()

        self.lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.log_cond = threading.Condition(self.log_lock)
        self.log_count = 0
        self.task_hash: str | None = None
        self.session_id: str | None = None
        self.td: Any = None
        self.accepted_prefix: list[str] = []
        self.acked_indices: set[int] = set()
        self.rejected_indices: set[int] = set()
        self.failed_indices: set[int] = set()
        self.uncertain_indices: set[int] = set()
        self.degraded_indices: set[int] = set()
        self.truncations: dict[int, dict[str, Any]] = {}
        self._withdrawn_records: list[dict[str, Any]] = []
        self._pending_withdrawal_replay: bool = False
        self._replaying_withdrawals: bool = False
        self.ingested_count = 0
        self.bypassed_turns = 0

        # Sticky-epoch state (A3a / A3b)
        self.epoch_compiled_text: str | None = None
        self.epoch_bridge_msgs: list[dict[str, Any]] | None = None
        self.epoch_terms: set[str] = set()
        self.epoch_tail_start: int = 0
        self.epoch_reader_policy_key: tuple[str, str, float, str] | None = None

        # Durable withdrawal checkpoint & admission state (R1/R2)
        self._withdrawal_state_path: Path | None = (
            Path(withdrawal_state_path) if withdrawal_state_path is not None else None
        )
        self._withdrawal_lock_fd: int | None = None
        self._withdrawal_lock_path: Path | None = None
        self.checkpoint_epoch: int = 0
        self._committed_keys: dict[str, dict[str, Any]] = {}
        self._pending_keys: dict[str, dict[str, Any]] = {}
        self._identity_aliases: dict[str, list[str]] = {}
        self._accepted_prefix_entries: list[dict[str, Any]] = []
        self._accepted_prefix_length: int = 0
        self._accepted_prefix_digest: str = hashlib.sha256(b"[]").hexdigest()
        self.current_projection_id: str = _new_projection_id()
        self._permit_rebuilt_pending: bool = False
        self._active_tickets: dict[str, SendTicket] = {}
        self._exact_item_token_cache: OrderedDict[tuple[str, str, str, str, str], int] = OrderedDict()
        self._exact_item_token_cache_max: int = 2048
        self._acked_occurrences: dict[str, dict[str, Any]] = {}
        self._withdrawn_positions: set[int] = set()
        self._withdrawn_episode_ids: set[int] = set()
        self._withdrawn_event_ids: set[str] = set()
        self._episode_bindings: dict[str, dict[str, Any]] = {}
        self._legacy_title_map: dict[str, str] = {}
        self._last_permitted_messages: tuple[tuple[int, dict[str, Any]], ...] = ()
        self._last_validated_groups: tuple[tuple[int, ...], ...] = ()
        self._seen_client_identities: dict[tuple[str, str], tuple[int, str]] = {}

        if init_withdrawal_state and self._withdrawal_state_path is None:
            raise ValueError("init_withdrawal_state requires withdrawal_state_path")

        if self._withdrawal_state_path is None:
            if expected_withdrawal_epoch is not None or expected_withdrawal_digest is not None:
                raise WithdrawalPersistenceError("ephemeral_cannot_resume_protected_history")
            self.owner_id: str = withdrawal_owner or f"ephemeral-{secrets.token_hex(12)}"
        else:
            self.owner_id = ""
            self._init_or_load_checkpoint(
                init_withdrawal_state=init_withdrawal_state,
                withdrawal_owner=withdrawal_owner,
                expected_withdrawal_epoch=expected_withdrawal_epoch,
                expected_withdrawal_digest=expected_withdrawal_digest,
            )

    def _clear_exact_item_token_cache_locked(self) -> None:
        self._exact_item_token_cache.clear()

    def _measure_exact_item_counts_locked(
        self,
        items: Any,
        *,
        model_alias: str,
        thinking: str,
        pack_format: str,
    ) -> tuple[dict[str, int], int, int]:
        counts: dict[str, int] = {}
        measured = 0
        hits = 0
        if not isinstance(items, list):
            return counts, measured, hits
        norm_fmt = (pack_format or "compact").strip().lower()
        norm_model = str(model_alias or "")
        norm_think = str(thinking or "")
        for item in items:
            if not isinstance(item, dict):
                continue
            item_id = item.get("id")
            item_text = item.get("text")
            if not isinstance(item_id, str) or not item_id or not isinstance(item_text, str):
                continue
            serialized = _serialize_item_body(item_text, norm_fmt)
            if serialized == "":
                continue
            digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            ck = (norm_model, norm_think, norm_fmt, item_id, digest)
            cached = self._exact_item_token_cache.get(ck)
            if cached is not None and cached > 0:
                self._exact_item_token_cache.move_to_end(ck)
                counts[item_id] = cached
                hits += 1
                continue
            tok = self.estimator.tokenize_exact_snippet(serialized)
            if tok is not None and tok > 0:
                self._exact_item_token_cache[ck] = tok
                self._exact_item_token_cache.move_to_end(ck)
                while len(self._exact_item_token_cache) > self._exact_item_token_cache_max:
                    self._exact_item_token_cache.popitem(last=False)
                counts[item_id] = tok
                measured += 1
        return counts, measured, hits

    def gen_headroom_tokens(self) -> int:
        return max(0, int(self.ctx_size * self.gen_headroom_ratio))

    def observe_upstream_usage(self, sent_chars: int, actual_prompt_tokens: int) -> None:
        with self.lock:
            self.estimator.observe_actual(sent_chars, actual_prompt_tokens)

    def append_log(self, record: dict[str, Any]) -> None:
        line = json.dumps(record) + "\n"
        with self.log_cond:
            with open(self.log_path, "a", encoding="utf-8") as lf:
                lf.write(line)
                lf.flush()
            self.log_count += 1
            self.log_cond.notify_all()

    def wait_logs(self, expected_count: int, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        with self.log_cond:
            while self.log_count < expected_count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self.log_cond.wait(timeout=remaining)
            return True

    def _recompute_ingest_cursor(self) -> int:
        cursor = 0
        while cursor in self.acked_indices or cursor in self._withdrawn_positions:
            cursor += 1
        self.ingested_count = cursor
        return cursor

    def reconcile_uncertain(self, *, mark_acked: bool = False) -> int:
        """Resolve uncertain writes on both ProxyState and the underlying IsolatedThaladex."""
        with self.lock:
            if self.td is not None and hasattr(self.td, "reconcile_uncertain"):
                self.td.reconcile_uncertain(mark_acked=mark_acked)
            count = len(self.uncertain_indices)
            for idx in list(self.uncertain_indices):
                self.uncertain_indices.discard(idx)
                if idx in self._withdrawn_positions:
                    continue
                if mark_acked:
                    self.acked_indices.add(idx)
                else:
                    self.failed_indices.add(idx)
            self._recompute_ingest_cursor()
            return count

    def _record_index_status(self, idx: int, status: str) -> None:
        self.acked_indices.discard(idx)
        self.rejected_indices.discard(idx)
        self.failed_indices.discard(idx)
        self.uncertain_indices.discard(idx)
        self.degraded_indices.discard(idx)
        if status == "withdrawn" or idx in self._withdrawn_positions:
            self._withdrawn_positions.add(idx)
            return
        if status in ("acked", "empty"):
            self.acked_indices.add(idx)
        elif status == "rejected":
            self.rejected_indices.add(idx)
        elif status == "failed":
            self.failed_indices.add(idx)
        elif status == "uncertain":
            self.uncertain_indices.add(idx)
        elif status == "degraded":
            self.degraded_indices.add(idx)
        else:
            self.failed_indices.add(idx)

    def _remember_truncations(self, report: dict[str, Any], positions: list[int]) -> None:
        # Ranges use Unicode character offsets in the stripped, role-tagged episode.
        # Exclude titles and transcript bytes from operational logs.
        for loss in report.get("truncation_diagnostics", []):
            idx = positions[loss["item_index"]]
            entry = {
                "item_index": idx,
                "truncated_chars": loss["truncated_chars"],
                "omitted_range": loss["omitted_range"],
            }
            if loss.get("reason"):
                entry["reason"] = loss["reason"]
            self.truncations[idx] = entry

    @staticmethod
    def _is_event_scoped_withdrawal(rec: dict[str, Any]) -> bool:
        return bool(rec.get("producer_id") and rec.get("event_id") and not rec.get("source_ref"))

    def _replay_withdrawals(self, *, only_event_scoped: bool = False) -> int:
        if self._replaying_withdrawals or not self._withdrawn_records:
            if not only_event_scoped:
                self._pending_withdrawal_replay = False
            return 0
        targets = (
            [r for r in self._withdrawn_records if self._is_event_scoped_withdrawal(r)]
            if only_event_scoped
            else list(self._withdrawn_records)
        )
        if not targets:
            if not only_event_scoped:
                self._pending_withdrawal_replay = False
            return 0
        if self.td is None or not hasattr(self.td, "withdraw_source"):
            self._pending_withdrawal_replay = True
            raise WithdrawalReplayError("withdrawal replay unavailable on store")
        self._replaying_withdrawals = True
        try:
            replayed = 0
            for wrec in targets:
                self.td.withdraw_source(**wrec)
                replayed += 1
            if not only_event_scoped:
                self._pending_withdrawal_replay = False
            return replayed
        except Exception as exc:
            self._pending_withdrawal_replay = True
            raise WithdrawalReplayError(exc) from exc
        finally:
            self._replaying_withdrawals = False

    def _on_td_post_ingest(self) -> None:
        if self._pending_withdrawal_replay:
            self._replay_withdrawals(only_event_scoped=False)
        elif any(self._is_event_scoped_withdrawal(r) for r in self._withdrawn_records):
            self._replay_withdrawals(only_event_scoped=True)

    def _build_checkpoint_doc_locked(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "version": 1,
            "owner_id": self.owner_id,
            "epoch": self.checkpoint_epoch,
            "accepted_prefix_length": self._accepted_prefix_length,
            "accepted_prefix_digest": self._accepted_prefix_digest,
            "accepted_prefix_entries": copy.deepcopy(self._accepted_prefix_entries),
            "committed_keys": copy.deepcopy(self._committed_keys),
            "pending_keys": copy.deepcopy(self._pending_keys),
            "identity_aliases": copy.deepcopy(self._identity_aliases),
        }
        doc["checksum"] = compute_checkpoint_checksum(doc)
        return doc

    def checkpoint_digest(self) -> str:
        with self.lock:
            return compute_checkpoint_digest(self._build_checkpoint_doc_locked())

    @staticmethod
    def _fsync_dir(dir_path: Path) -> None:
        dir_fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    def _persist_checkpoint_locked(self) -> str:
        if self._withdrawal_state_path is None:
            raise WithdrawalPersistenceError("ephemeral_withdrawal_not_durable")
        cp_path = self._withdrawal_state_path
        doc = self._build_checkpoint_doc_locked()
        payload = json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{cp_path.name}.", suffix=".tmp", dir=str(cp_path.parent))
        tmp_path = Path(tmp_name)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, cp_path)
            self._fsync_dir(cp_path.parent)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise
        return compute_checkpoint_digest(doc)

    def _release_withdrawal_lock_locked(self) -> None:
        fd = self._withdrawal_lock_fd
        if fd is not None:
            self._withdrawal_lock_fd = None
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                os.close(fd)
            except Exception:
                pass

    def _init_or_load_checkpoint(
        self,
        *,
        init_withdrawal_state: bool,
        withdrawal_owner: str | None,
        expected_withdrawal_epoch: int | None,
        expected_withdrawal_digest: str | None,
    ) -> None:
        assert self._withdrawal_state_path is not None
        cp_path = self._withdrawal_state_path
        if cp_path.exists() and cp_path.is_dir():
            raise WithdrawalPersistenceError("withdrawal_state_path_is_directory")
        parent = cp_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        st_dir = parent.stat()
        if st_dir.st_uid == os.geteuid():
            os.chmod(parent, 0o700)

        lock_path = Path(f"{cp_path}.lock")
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(lock_fd, 0o600)
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception as exc:
            os.close(lock_fd)
            raise RuntimeError(f"withdrawal state lock busy or inaccessible: {lock_path}") from exc
        self._withdrawal_lock_fd = lock_fd
        self._withdrawal_lock_path = lock_path

        try:
            if init_withdrawal_state:
                owner = withdrawal_owner if withdrawal_owner is not None else secrets.token_hex(16)
                if not isinstance(owner, str) or not owner.strip():
                    raise WithdrawalPersistenceError("invalid_withdrawal_owner")
                if expected_withdrawal_epoch is not None and expected_withdrawal_epoch > 0:
                    raise WithdrawalPersistenceError("withdrawal_checkpoint_rollback")
                fd = os.open(str(cp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
                try:
                    self.owner_id = owner.strip()
                    self.checkpoint_epoch = 0
                    self._committed_keys = {}
                    self._pending_keys = {}
                    self._identity_aliases = {}
                    self._accepted_prefix_entries = []
                    self._accepted_prefix_length = 0
                    self._accepted_prefix_digest = hashlib.sha256(b"[]").hexdigest()
                    doc = self._build_checkpoint_doc_locked()
                    digest = compute_checkpoint_digest(doc)
                    if expected_withdrawal_digest is not None and not hmac.compare_digest(
                        digest, expected_withdrawal_digest
                    ):
                        raise WithdrawalPersistenceError("withdrawal_checkpoint_digest_mismatch")
                    payload = json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False).encode("utf-8")
                    with os.fdopen(fd, "wb") as f:
                        fd = -1
                        f.write(payload)
                        f.flush()
                        os.fsync(f.fileno())
                except Exception:
                    if fd >= 0:
                        try:
                            os.close(fd)
                        except Exception:
                            pass
                    try:
                        cp_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                    raise
                self._fsync_dir(parent)
                return

            try:
                fd = os.open(str(cp_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError as exc:
                raise WithdrawalPersistenceError("withdrawal_checkpoint_missing") from exc
            except OSError as exc:
                raise WithdrawalPersistenceError("withdrawal_checkpoint_invalid_file") from exc
            with os.fdopen(fd, "r", encoding="utf-8") as checkpoint:
                if not stat.S_ISREG(os.fstat(checkpoint.fileno()).st_mode):
                    raise WithdrawalPersistenceError("withdrawal_checkpoint_invalid_file")
                raw_text = checkpoint.read()
            try:
                doc = json.loads(raw_text, object_pairs_hook=_reject_duplicate_keys)
            except ValueError as exc:
                raise WithdrawalPersistenceError("withdrawal_checkpoint_corrupt") from exc
            if not isinstance(doc, dict):
                raise WithdrawalPersistenceError("withdrawal_checkpoint_corrupt")
            ver = doc.get("version")
            if isinstance(ver, bool) or ver != 1:
                raise WithdrawalPersistenceError("withdrawal_checkpoint_unsupported_version")
            owner_val = doc.get("owner_id")
            if not isinstance(owner_val, str) or not owner_val.strip():
                raise WithdrawalPersistenceError("withdrawal_checkpoint_corrupt")
            if withdrawal_owner is not None and not hmac.compare_digest(owner_val, withdrawal_owner):
                raise WithdrawalPersistenceError("withdrawal_owner_mismatch")
            epoch_val = doc.get("epoch")
            if isinstance(epoch_val, bool) or not isinstance(epoch_val, int) or epoch_val < 0:
                raise WithdrawalPersistenceError("withdrawal_checkpoint_corrupt")
            for dict_key in ("committed_keys", "pending_keys", "identity_aliases"):
                if not isinstance(doc.get(dict_key), dict):
                    raise WithdrawalPersistenceError("withdrawal_checkpoint_corrupt")
            if not isinstance(doc.get("accepted_prefix_entries"), list):
                raise WithdrawalPersistenceError("withdrawal_checkpoint_corrupt")
            apl = doc.get("accepted_prefix_length")
            if isinstance(apl, bool) or not isinstance(apl, int) or apl < 0:
                raise WithdrawalPersistenceError("withdrawal_checkpoint_corrupt")
            apd = doc.get("accepted_prefix_digest")
            csum = doc.get("checksum")
            if not isinstance(apd, str) or not isinstance(csum, str):
                raise WithdrawalPersistenceError("withdrawal_checkpoint_corrupt")
            expected_csum = compute_checkpoint_checksum(doc)
            if not hmac.compare_digest(csum, expected_csum):
                raise WithdrawalPersistenceError("withdrawal_checkpoint_corrupt")

            digest = compute_checkpoint_digest(doc)
            if expected_withdrawal_epoch is not None:
                if epoch_val < expected_withdrawal_epoch:
                    raise WithdrawalPersistenceError("withdrawal_checkpoint_rollback")
                if epoch_val == expected_withdrawal_epoch and expected_withdrawal_digest is not None:
                    if not hmac.compare_digest(digest, expected_withdrawal_digest):
                        raise WithdrawalPersistenceError("withdrawal_checkpoint_digest_mismatch")
            elif expected_withdrawal_digest is not None:
                if not hmac.compare_digest(digest, expected_withdrawal_digest):
                    raise WithdrawalPersistenceError("withdrawal_checkpoint_digest_mismatch")

            self.owner_id = owner_val
            self.checkpoint_epoch = epoch_val
            self._committed_keys = copy.deepcopy(doc["committed_keys"])
            self._pending_keys = copy.deepcopy(doc["pending_keys"])
            self._identity_aliases = copy.deepcopy(doc["identity_aliases"])
            self._accepted_prefix_entries = copy.deepcopy(doc["accepted_prefix_entries"])
            self._accepted_prefix_length = apl
            self._accepted_prefix_digest = apd
            self._pending_withdrawal_replay = bool(self._pending_keys)
            for wk, went in {**self._committed_keys, **self._pending_keys}.items():
                if went.get("event_id"):
                    self._withdrawn_event_ids.add(str(went["event_id"]))
                for al in went.get("aliases") or ():
                    self._withdrawn_event_ids.add(str(al))
                for eid_int in went.get("episode_ids") or ():
                    if isinstance(eid_int, int) and not isinstance(eid_int, bool):
                        self._withdrawn_episode_ids.add(eid_int)
                oo = went.get("original_ordinal")
                if isinstance(oo, int):
                    self._withdrawn_positions.add(oo)
        except Exception:
            self._release_withdrawal_lock_locked()
            raise

    @staticmethod
    def _extract_client_id_and_revision(msg: dict[str, Any]) -> tuple[str | None, int]:
        rev = msg.get("revision")
        ver = msg.get("version")
        if rev is not None and (isinstance(rev, bool) or not isinstance(rev, int) or rev < 0):
            raise ContextRefusal("invalid_occurrence_revision")
        if ver is not None and (isinstance(ver, bool) or not isinstance(ver, int) or ver < 0):
            raise ContextRefusal("invalid_occurrence_revision")
        if rev is not None and ver is not None and rev != ver:
            raise ContextRefusal("conflicting_occurrence_identity")
        revision = rev if rev is not None else (ver if ver is not None else 0)

        raw_ids: list[str] = []
        for id_key in ("message_id", "event_id", "id"):
            if id_key in msg and msg[id_key] is not None:
                val = msg[id_key]
                if not isinstance(val, str) or not val.strip():
                    raise ContextRefusal("invalid_occurrence_identity")
                raw_ids.append(val.strip())
        if len(set(raw_ids)) > 1:
            raise ContextRefusal("conflicting_occurrence_identity")
        return (raw_ids[0] if raw_ids else None), revision

    def _build_occurrence_locked(
        self,
        msg: dict[str, Any],
        ordinal: int,
        *,
        layer: str = "agent_memory",
        corpus: str = "task",
        producer: str = "context_proxy",
    ) -> Occurrence:
        role = str(msg["role"])
        client_id, revision = self._extract_client_id_and_revision(msg)
        raw_ts = msg.get("timestamp") if "timestamp" in msg else msg.get("created_at")
        norm_ts, ts_err = _parse_source_timestamp(raw_ts)
        if ts_err is not None:
            raise ContextRefusal("malformed_source_timestamp")
        raw_body = msg_text(msg)
        tool_cid = msg.get("tool_call_id")
        exact_wrapped = f"[tool {tool_cid}]\n{raw_body}" if role == "tool" else raw_body
        primary_alias = compute_legacy_rc6_event_id(
            f"msg-{ordinal}-{role}", role, norm_ts, ordinal, exact_wrapped
        )
        aliases: list[str] = [primary_alias]
        if ordinal == 0:
            for alt_text in (raw_body, exact_wrapped):
                a = compute_legacy_rc6_event_id("task-init", role, norm_ts, 0, alt_text)
                if a not in aliases:
                    aliases.append(a)
        if ordinal > 0 or role != "tool":
            role_wrapped = f"[{role}] {raw_body}"
            a = compute_legacy_rc6_event_id(f"msg-{ordinal}-{role}", role, norm_ts, ordinal, role_wrapped)
            if a not in aliases:
                aliases.append(a)

        if client_id is not None:
            scoped_id = compute_scoped_event_id(self.owner_id, layer, corpus, producer, "client", client_id)
        else:
            scoped_id = compute_scoped_event_id(self.owner_id, layer, corpus, producer, "legacy", primary_alias)

        canonical_fp = _message_fingerprint(msg)
        structural_fp = _structural_fingerprint(msg)
        existing = self._acked_occurrences.get(f"{producer}\0{scoped_id}")
        part_ids = tuple(existing.get("ack_part_ids") or ()) if existing else ()
        return Occurrence(
            owner=self.owner_id,
            layer=layer,
            corpus=corpus,
            producer=producer,
            event_id=scoped_id,
            revision=revision,
            original_ordinal=ordinal,
            role=role,
            client_id=client_id,
            canonical_fingerprint=canonical_fp,
            structural_fingerprint=structural_fp,
            ack_part_ids=part_ids,
            legacy_rc6_aliases=tuple(aliases),
            permitted=True,
        )

    def _record_acked_occurrence_locked(
        self,
        occ: Occurrence,
        *,
        source_ref: str | None = None,
        source: str = "shell",
        chunk_keys: tuple[str, ...] = (),
        episode_ids: tuple[int, ...] = (),
        status: str = "acked",
        legacy_title: str | None = None,
    ) -> None:
        key = f"{occ.producer}\0{occ.event_id}"
        part_ids = tuple(f"{i}:{ep_id}" for i, ep_id in enumerate(episode_ids)) if episode_ids else occ.ack_part_ids
        self._acked_occurrences[key] = {
            "owner_id": occ.owner,
            "layer": occ.layer,
            "corpus": occ.corpus,
            "producer_id": occ.producer,
            "event_id": occ.event_id,
            "kind": "client" if occ.client_id is not None else "legacy",
            "client_id": occ.client_id,
            "revision": occ.revision,
            "original_ordinal": occ.original_ordinal,
            "role": occ.role,
            "canonical_fp": occ.canonical_fingerprint,
            "structural_fp": occ.structural_fingerprint,
            "aliases": list(occ.legacy_rc6_aliases),
            "source_ref": source_ref,
            "source": source,
            "chunk_keys": list(chunk_keys),
            "episode_ids": list(episode_ids),
            "ack_part_ids": list(part_ids),
            "parts": list(range(max(len(chunk_keys), len(episode_ids), 1))),
            "status": status,
            "legacy_title": legacy_title,
        }
        if legacy_title:
            self._legacy_title_map[legacy_title] = key
        for alias in occ.legacy_rc6_aliases:
            targets = self._identity_aliases.setdefault(alias, [])
            if key not in targets:
                targets.append(key)

    def _promote_pending_keys_locked(self) -> None:
        if not self._pending_keys:
            self._pending_withdrawal_replay = False
            return
        new_epoch = self.checkpoint_epoch + 1
        for key, pentry in list(self._pending_keys.items()):
            committed = dict(pentry)
            committed["committed_epoch"] = new_epoch
            self._committed_keys[key] = committed
            if committed.get("event_id"):
                self._withdrawn_event_ids.add(str(committed["event_id"]))
            for alias in committed.get("aliases") or ():
                self._withdrawn_event_ids.add(str(alias))
                targets = self._identity_aliases.setdefault(alias, [])
                if key not in targets:
                    targets.append(key)
            for eid_int in committed.get("episode_ids") or ():
                if isinstance(eid_int, int) and not isinstance(eid_int, bool):
                    self._withdrawn_episode_ids.add(eid_int)
            orig_ord = committed.get("original_ordinal")
            if isinstance(orig_ord, int):
                self._withdrawn_positions.add(orig_ord)
                if 0 <= orig_ord < len(self._accepted_prefix_entries):
                    self._accepted_prefix_entries[orig_ord]["withdrawn"] = True
        self._pending_keys.clear()
        self.checkpoint_epoch = new_epoch
        self.current_projection_id = _new_projection_id()
        self._active_tickets.clear()
        self._clear_exact_item_token_cache_locked()
        self._pending_withdrawal_replay = False
        if self.td is not None and hasattr(self.td, "_withdrawn_event_ids"):
            self.td._withdrawn_event_ids.update(self._withdrawn_event_ids)
        if self._withdrawal_state_path is not None:
            self._persist_checkpoint_locked()

    def _update_prefix_tracking_locked(self, view: PermittedHistory, permitted_fps: list[str]) -> None:
        self.accepted_prefix = list(permitted_fps)
        self._last_permitted_messages = tuple(
            (view.compact_to_orig[c], copy.deepcopy(m)) for c, m in enumerate(view.allowed_messages)
        )
        self._last_validated_groups = tuple(
            tuple(view.compact_to_orig[c] for c in grp) for grp in view.validated_groups
        )
        for occ in view.occurrences:
            if occ.permitted and occ.client_id is not None:
                self._seen_client_identities[(occ.producer, occ.client_id)] = (
                    occ.revision,
                    occ.canonical_fingerprint,
                )
        self._accepted_prefix_entries = [
            {
                "ordinal": occ.original_ordinal,
                "canonical_fp": occ.canonical_fingerprint,
                "structural_fp": occ.structural_fingerprint,
                "role": occ.role,
                "client_id": occ.client_id,
                "scoped_event_id": occ.event_id,
                "legacy_aliases": list(occ.legacy_rc6_aliases),
                "withdrawn": (occ.original_ordinal in view.withdrawn_ordinals),
            }
            for occ in view.occurrences
        ]
        self._accepted_prefix_length = len(view.occurrences)
        self._accepted_prefix_digest = _sha256_canonical(
            [e["canonical_fp"] for e in self._accepted_prefix_entries]
        )

    def _verify_compiled_meta_clean_locked(self, meta: Any) -> None:
        if not isinstance(meta, dict):
            return
        w_titles = set()
        for oi in self._withdrawn_positions:
            if oi == 0:
                w_titles.add("task-init")
            for r in SUPPORTED_ROLES:
                w_titles.add(f"msg-{oi}-{r}")
        for wkey, went in {**self._committed_keys, **self._pending_keys}.items():
            oo = went.get("original_ordinal")
            if isinstance(oo, int):
                if oo == 0:
                    w_titles.add("task-init")
                for r in SUPPORTED_ROLES:
                    w_titles.add(f"msg-{oo}-{r}")

        def check_entry(entry: Any) -> None:
            if entry is None:
                return
            if isinstance(entry, list):
                for sub in entry:
                    check_entry(sub)
                return
            if not isinstance(entry, dict):
                s = str(entry)
                if s in self._withdrawn_event_ids:
                    raise WithdrawalReplayError("stale_withdrawn_source_selected")
                return
            for id_k in ("id", "episode_id"):
                val = entry.get(id_k)
                if isinstance(val, int) and not isinstance(val, bool) and val in self._withdrawn_episode_ids:
                    raise WithdrawalReplayError("stale_withdrawn_source_selected")
                if isinstance(val, str) and val in self._withdrawn_event_ids:
                    raise WithdrawalReplayError("stale_withdrawn_source_selected")
            ev = entry.get("event_id")
            if isinstance(ev, str) and ev in self._withdrawn_event_ids:
                raise WithdrawalReplayError("stale_withdrawn_source_selected")
            title = entry.get("title")
            if isinstance(title, str) and any(title == wt or title.startswith(wt + "-part") for wt in w_titles):
                raise WithdrawalReplayError("stale_withdrawn_source_selected")
            if "joined" in entry and entry["joined"] is not None:
                check_entry(entry["joined"])

        check_entry(meta.get("selected"))
        check_entry(meta.get("citation_map"))

    def _reconcile_pending_withdrawals_locked(self) -> None:
        if not self._pending_keys and not self._pending_withdrawal_replay:
            return
        if self.td is None:
            raise WithdrawalReplayError("pending_withdrawal_unreconciled")
        if not hasattr(self.td, "withdraw_source"):
            self._pending_withdrawal_replay = True
            raise WithdrawalReplayError("store backend does not support withdraw_source")
        try:
            for key, pentry in list(self._pending_keys.items()):
                res = self.td.withdraw_source(
                    producer_id=pentry["producer_id"],
                    event_id=pentry["event_id"],
                    layer=pentry.get("layer"),
                    corpus=pentry.get("corpus"),
                )
                expected_eps = set(pentry.get("episode_ids") or ())
                if expected_eps and isinstance(res, dict):
                    returned_eps = set(res.get("withdrawn_episodes") or ())
                    if all(isinstance(x, int) for x in expected_eps) and not expected_eps.issubset(returned_eps):
                        raise ValueError("pending_withdrawal_missing_expected_episode")
            self._promote_pending_keys_locked()
        except Exception as exc:
            self._pending_withdrawal_replay = True
            raise WithdrawalReplayError(exc) from exc

    def _reconcile_pending_on_restart_locked(
        self,
        view: PermittedHistory,
        *,
        request: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> PermittedHistory:
        if self._td_factory is None and not self.binary:
            self._pending_withdrawal_replay = True
            raise WithdrawalReplayError("pending_withdrawal_unreconciled")
        perm_msgs = list(view.allowed_messages)
        fps = [
            view.occurrences[view.compact_to_orig[c]].canonical_fingerprint
            for c in range(len(perm_msgs))
        ]
        try:
            if self.trigger == "exact":
                clean_payload = view.rebuild_payload(request or {}, override_messages=perm_msgs)
                identity = hashlib.sha256(
                    json.dumps(
                        [session_id, fps[: view.static_count + 1], clean_payload.get("tools"), view.owner_id],
                        sort_keys=True,
                    ).encode()
                ).hexdigest()[:24]
                self.reset_task(identity, "", session_id=session_id, defer_init=True, permitted_view=view)
            else:
                first_txt = msg_text(perm_msgs[0])
                if session_id:
                    identity = hashlib.sha256(f"{session_id}\0{fps[0]}".encode("utf-8")).hexdigest()[:16]
                else:
                    identity = hashlib.sha256(fps[0].encode("utf-8")).hexdigest()[:16]
                first_role = str(perm_msgs[0].get("role", "unknown"))
                first_raw_ts = perm_msgs[0].get("timestamp") or perm_msgs[0].get("created_at")
                self.reset_task(
                    identity,
                    first_txt,
                    session_id=session_id,
                    first_msg_role=first_role,
                    first_msg_ts=first_raw_ts if isinstance(first_raw_ts, str) else None,
                    defer_init=False,
                    permitted_view=view,
                )
                if self.working_state_slots:
                    self.working_state.ingest_message(perm_msgs[0])
            self._promote_pending_keys_locked()
            self._permit_rebuilt_pending = True
        except WithdrawalReplayError:
            self._pending_withdrawal_replay = True
            raise
        except Exception as exc:
            self._pending_withdrawal_replay = True
            raise WithdrawalReplayError(exc) from exc
        return PermittedHistory(
            owner_id=view.owner_id,
            epoch=self.checkpoint_epoch,
            projection_id=self.current_projection_id,
            allowed_messages=view.allowed_messages,
            occurrences=view.occurrences,
            orig_to_compact=view.orig_to_compact,
            compact_to_orig=view.compact_to_orig,
            withdrawn_ordinals=view.withdrawn_ordinals,
            validated_groups=view.validated_groups,
            permitted_prefix_digest=view.permitted_prefix_digest,
            static_count=view.static_count,
            had_omissions=view.had_omissions,
        )

    def _permit_history_locked(
        self,
        messages: Any,
        *,
        request: dict[str, Any] | None = None,
        allow_pending_for_staging: bool = False,
    ) -> PermittedHistory:
        if request is not None:
            if not isinstance(request, dict):
                raise ContextRefusal("invalid_conversation_envelope")
            for alt_key in ALTERNATE_HISTORY_FIELDS:
                if alt_key in request and request[alt_key] is not None:
                    raise ContextRefusal("unsupported_history_field")

        if not isinstance(messages, list) or len(messages) == 0:
            raise ContextRefusal("invalid_conversation_envelope")

        for m in messages:
            if not isinstance(m, dict):
                raise ContextRefusal("invalid_conversation_envelope")
            role = m.get("role")
            if not isinstance(role, str) or role not in SUPPORTED_ROLES:
                raise ContextRefusal("unsupported_history_role")
            if m.get("function_call"):
                raise ContextRefusal("unsupported_history_role")
            if "content" in m and m["content"] is not None and not isinstance(m["content"], (str, list)):
                raise ContextRefusal("invalid_conversation_envelope")
            if "tool_calls" in m and m["tool_calls"] is not None and not isinstance(m["tool_calls"], list):
                raise ContextRefusal("invalid_tool_call")
            if role in STATIC_ROLES and (m.get("tool_calls") or m.get("tool_call_id") is not None):
                raise ContextRefusal("invalid_tool_call")

        if not allow_pending_for_staging and (self._pending_keys or self._pending_withdrawal_replay):
            if self.td is not None:
                self._reconcile_pending_withdrawals_locked()
            elif self._td_factory is None and not self.binary:
                self._pending_withdrawal_replay = True
                raise WithdrawalReplayError("pending_withdrawal_unreconciled")

        first = 0
        while first < len(messages) and messages[first]["role"] in STATIC_ROLES:
            first += 1
        orig_groups = checked_groups(messages, first)

        raw_occurrences = [self._build_occurrence_locked(m, i) for i, m in enumerate(messages)]
        all_withdrawn_entries: dict[str, dict[str, Any]] = {**self._committed_keys, **self._pending_keys}
        withdrawn_ordinals: set[int] = set()

        withdrawn_by_client_id: dict[str, dict[str, Any]] = {}
        withdrawn_anon_entries: list[dict[str, Any]] = []
        for w_key, w_entry in all_withdrawn_entries.items():
            cid = w_entry.get("client_id")
            if cid is not None:
                withdrawn_by_client_id[str(cid)] = w_entry
            else:
                withdrawn_anon_entries.append(w_entry)

        for occ in raw_occurrences:
            if occ.client_id is not None:
                seen_cid = self._seen_client_identities.get((occ.producer, occ.client_id))
                if seen_cid is not None and seen_cid[0] == occ.revision and seen_cid[1] != occ.canonical_fingerprint:
                    raise ContextRefusal("conflicting_occurrence_identity")
                prev_ack = self._acked_occurrences.get(f"{occ.producer}\0{occ.event_id}")
                if prev_ack is not None:
                    if (
                        occ.revision == prev_ack.get("revision", 0)
                        and prev_ack.get("canonical_fp")
                        and occ.canonical_fingerprint != prev_ack["canonical_fp"]
                    ):
                        raise ContextRefusal("conflicting_occurrence_identity")
                w_match = withdrawn_by_client_id.get(occ.client_id) or all_withdrawn_entries.get(
                    f"{occ.producer}\0{occ.event_id}"
                )
                if w_match is not None:
                    if (
                        occ.revision == w_match.get("revision", 0)
                        and w_match.get("canonical_fp")
                        and occ.canonical_fingerprint != w_match["canonical_fp"]
                    ):
                        raise ContextRefusal("conflicting_occurrence_identity")
                    withdrawn_ordinals.add(occ.original_ordinal)

        if withdrawn_anon_entries:
            anon_with_ord = [e for e in withdrawn_anon_entries if isinstance(e.get("original_ordinal"), int)]
            anon_no_ord = [e for e in withdrawn_anon_entries if not isinstance(e.get("original_ordinal"), int)]
            if anon_with_ord:
                max_withdrawn_ord = max(e["original_ordinal"] for e in anon_with_ord)
                if len(raw_occurrences) <= max_withdrawn_ord:
                    raise ContextRefusal("ambiguous_occurrence_identity")
                for e in anon_with_ord:
                    orig_ord = e["original_ordinal"]
                    occ = raw_occurrences[orig_ord]
                    if occ.client_id is not None:
                        raise ContextRefusal("ambiguous_occurrence_identity")
                    if e.get("canonical_fp") is not None:
                        if occ.canonical_fingerprint != e["canonical_fp"]:
                            raise ContextRefusal("ambiguous_occurrence_identity")
                    else:
                        aliases = set(e.get("aliases") or ())
                        if occ.event_id != e.get("event_id") and not any(a in aliases for a in occ.legacy_rc6_aliases):
                            raise ContextRefusal("ambiguous_occurrence_identity")
                    withdrawn_ordinals.add(orig_ord)

                for i in range(min(max_withdrawn_ord + 1, len(self._accepted_prefix_entries))):
                    prev_entry = self._accepted_prefix_entries[i]
                    if prev_entry.get("client_id") is None and raw_occurrences[i].client_id is None:
                        if prev_entry.get("canonical_fp") and raw_occurrences[i].canonical_fingerprint != prev_entry["canonical_fp"]:
                            raise ContextRefusal("ambiguous_occurrence_identity")

            for e in anon_no_ord:
                aliases = set(e.get("aliases") or ())
                for occ in raw_occurrences:
                    if occ.event_id == e.get("event_id") or any(a in aliases for a in occ.legacy_rc6_aliases):
                        withdrawn_ordinals.add(occ.original_ordinal)

            for e in withdrawn_anon_entries:
                e_cfp = e.get("canonical_fp")
                e_sfp = e.get("structural_fp")
                if not e_cfp and not e_sfp:
                    continue
                e_plen = e.get("prefix_length_at_withdrawal")
                if not isinstance(e_plen, int) or e_plen < 0:
                    e_plen = self._accepted_prefix_length
                check_len = min(len(raw_occurrences), e_plen)
                for i in range(check_len):
                    if i in withdrawn_ordinals:
                        continue
                    occ = raw_occurrences[i]
                    if (
                        i < len(self._accepted_prefix_entries)
                        and not self._accepted_prefix_entries[i].get("withdrawn")
                        and self._accepted_prefix_entries[i].get("canonical_fp") == occ.canonical_fingerprint
                    ):
                        continue
                    if occ.client_id is None and (
                        (e_cfp and occ.canonical_fingerprint == e_cfp)
                        or (e_sfp and occ.structural_fingerprint == e_sfp)
                    ):
                        raise ContextRefusal("ambiguous_occurrence_identity")

        users = [i for i in range(first, len(messages)) if messages[i]["role"] == "user"]
        objective = users[-1] if users else None
        if objective is not None and objective in withdrawn_ordinals:
            raise ContextRefusal("withdrawn_required_objective")

        omitted_ordinals: set[int] = set()
        for i in range(first):
            if i in withdrawn_ordinals:
                omitted_ordinals.add(i)

        for grp in orig_groups:
            if any(idx in withdrawn_ordinals for idx in grp):
                if objective is None or max(grp) >= objective:
                    raise ContextRefusal("withdrawn_required_group")
                omitted_ordinals.update(grp)

        kept_indices = [i for i in range(len(messages)) if i not in omitted_ordinals]
        new_static_count = sum(1 for i in kept_indices if i < first)
        if not kept_indices or (first < len(messages) and new_static_count == len(kept_indices)):
            raise ContextRefusal("withdrawn_required_objective")

        allowed_messages = tuple(copy.deepcopy(messages[i]) for i in kept_indices)
        validated_groups_list = checked_groups(list(allowed_messages), new_static_count)
        orig_to_compact = {orig_i: comp_i for comp_i, orig_i in enumerate(kept_indices)}
        compact_to_orig = tuple(kept_indices)
        final_occurrences = tuple(
            Occurrence(
                owner=occ.owner,
                layer=occ.layer,
                corpus=occ.corpus,
                producer=occ.producer,
                event_id=occ.event_id,
                revision=occ.revision,
                original_ordinal=occ.original_ordinal,
                role=occ.role,
                client_id=occ.client_id,
                canonical_fingerprint=occ.canonical_fingerprint,
                structural_fingerprint=occ.structural_fingerprint,
                ack_part_ids=occ.ack_part_ids,
                legacy_rc6_aliases=occ.legacy_rc6_aliases,
                permitted=(occ.original_ordinal not in omitted_ordinals),
            )
            for occ in raw_occurrences
        )
        permitted_fps = [occ.canonical_fingerprint for occ in final_occurrences if occ.permitted]
        permitted_prefix_digest = _sha256_canonical(permitted_fps)
        view = PermittedHistory(
            owner_id=self.owner_id,
            epoch=self.checkpoint_epoch,
            projection_id=self.current_projection_id,
            allowed_messages=allowed_messages,
            occurrences=final_occurrences,
            orig_to_compact=orig_to_compact,
            compact_to_orig=compact_to_orig,
            withdrawn_ordinals=frozenset(withdrawn_ordinals),
            validated_groups=tuple(tuple(g) for g in validated_groups_list),
            permitted_prefix_digest=permitted_prefix_digest,
            static_count=new_static_count,
            had_omissions=bool(omitted_ordinals),
        )
        if not allow_pending_for_staging and self.td is None and (self._pending_keys or self._pending_withdrawal_replay):
            view = self._reconcile_pending_on_restart_locked(
                view,
                request=request,
                session_id=getattr(self, "_active_request_session_id", None),
            )
        return view

    def withdraw_source(
        self,
        *,
        source_ref: str | None = None,
        producer_id: str | None = None,
        event_id: str | None = None,
        reason: str | None = None,
        layer: str | None = "agent_memory",
        corpus: str | None = "task",
    ) -> dict[str, Any]:
        with self.lock:
            if self._withdrawal_state_path is None:
                raise WithdrawalPersistenceError("ephemeral_withdrawal_not_durable")
            eff_layer = (layer or "agent_memory").strip() if layer is not None else "agent_memory"
            eff_corpus = (corpus or "task").strip() if corpus is not None else "task"
            eff_producer = (producer_id or "context_proxy").strip() if producer_id is not None else "context_proxy"
            eff_sref = source_ref.strip() if isinstance(source_ref, str) and source_ref.strip() else None
            eff_eid = event_id.strip() if isinstance(event_id, str) and event_id.strip() else None
            if eff_sref is None and eff_eid is None:
                raise ContextRefusal("invalid_withdrawal_selector")

            target_keys: list[str] = []
            resolved_entries: dict[str, dict[str, Any]] = {}

            if eff_eid is not None:
                direct_key = f"{eff_producer}\0{eff_eid}"
                if direct_key in self._acked_occurrences:
                    target_keys.append(direct_key)
                    resolved_entries[direct_key] = dict(self._acked_occurrences[direct_key])
                elif direct_key in self._committed_keys:
                    target_keys.append(direct_key)
                    resolved_entries[direct_key] = dict(self._committed_keys[direct_key])
                elif direct_key in self._pending_keys:
                    target_keys.append(direct_key)
                    resolved_entries[direct_key] = dict(self._pending_keys[direct_key])
                else:
                    cid_matches = [
                        (k, v)
                        for k, v in {**self._acked_occurrences, **self._committed_keys, **self._pending_keys}.items()
                        if v.get("client_id") == eff_eid and v.get("producer_id", eff_producer) == eff_producer
                    ]
                    if len(cid_matches) == 1:
                        k, v = cid_matches[0]
                        target_keys.append(k)
                        resolved_entries[k] = dict(v)
                    elif len(cid_matches) > 1:
                        raise ContextRefusal("ambiguous_occurrence_identity")
                    else:
                        alias_targets = list(dict.fromkeys(self._identity_aliases.get(eff_eid, [])))
                        if len(alias_targets) > 1:
                            raise ContextRefusal("ambiguous_occurrence_identity")
                        if len(alias_targets) == 1:
                            tk = alias_targets[0]
                            src_map = (
                                self._acked_occurrences.get(tk)
                                or self._committed_keys.get(tk)
                                or self._pending_keys.get(tk)
                            )
                            if src_map is not None:
                                target_keys.append(tk)
                                resolved_entries[tk] = dict(src_map)

            if eff_sref is not None:
                for k, occ_info in self._acked_occurrences.items():
                    if occ_info.get("layer") != eff_layer or occ_info.get("corpus") != eff_corpus:
                        continue
                    occ_sref = occ_info.get("source_ref")
                    occ_src = occ_info.get("source", "shell")
                    if occ_sref == eff_sref or (occ_sref is None and occ_src == eff_sref):
                        if k not in resolved_entries:
                            target_keys.append(k)
                            resolved_entries[k] = dict(occ_info)

            if not target_keys:
                raise ContextRefusal("withdrawal_target_not_found")

            for tk in target_keys:
                entry = resolved_entries[tk]
                if entry.get("status") in ("uncertain", "failed"):
                    raise ContextRefusal("uncertain_occurrence_cannot_withdraw")
                if self.td is not None:
                    ck_list = entry.get("chunk_keys") or ()
                    if any(
                        ck in getattr(self.td, "_uncertain_chunk_keys", set())
                        or ck in getattr(self.td, "_failed_chunk_keys", set())
                        for ck in ck_list
                    ):
                        raise ContextRefusal("uncertain_occurrence_cannot_withdraw")

            if all(tk in self._committed_keys and tk not in self._pending_keys for tk in target_keys):
                return {
                    "ok": True,
                    "idempotent": True,
                    "withdrawn_episodes": [],
                    "epoch": self.checkpoint_epoch,
                }

            for tk in target_keys:
                if tk in self._committed_keys and tk not in self._pending_keys:
                    continue
                entry = resolved_entries[tk]
                self._pending_keys[tk] = {
                    "owner_id": self.owner_id,
                    "layer": entry.get("layer", eff_layer),
                    "corpus": entry.get("corpus", eff_corpus),
                    "producer_id": entry.get("producer_id", eff_producer),
                    "event_id": entry.get("event_id", eff_eid),
                    "kind": entry.get("kind", "client" if entry.get("client_id") else "legacy"),
                    "client_id": entry.get("client_id"),
                    "revision": entry.get("revision", 0),
                    "original_ordinal": entry.get("original_ordinal"),
                    "canonical_fp": entry.get("canonical_fp"),
                    "structural_fp": entry.get("structural_fp"),
                    "aliases": list(entry.get("aliases") or ()),
                    "parts": list(entry.get("parts") or [0]),
                    "episode_ids": list(entry.get("episode_ids") or ()),
                    "prefix_length_at_withdrawal": max(
                        self._accepted_prefix_length,
                        (entry.get("original_ordinal") + 1) if isinstance(entry.get("original_ordinal"), int) else 0,
                    ),
                }
            self._persist_checkpoint_locked()

            if self.td is None or not hasattr(self.td, "withdraw_source"):
                self._pending_withdrawal_replay = True
                raise WithdrawalReplayError("store backend does not support withdraw_source")

            is_legacy_store = not hasattr(self.td, "ingest_episodes_batch")
            all_withdrawn_eps: list[Any] = []
            last_report: dict[str, Any] = {"ok": True, "withdrawn_episodes": []}
            try:
                if is_legacy_store and eff_sref is not None:
                    rep = self.td.withdraw_source(
                        source_ref=eff_sref,
                        reason=reason,
                        layer=eff_layer,
                        corpus=eff_corpus,
                    )
                    if not isinstance(rep, dict):
                        raise ValueError("invalid withdrawal response")
                    all_withdrawn_eps.extend(rep.get("withdrawn_episodes") or ())
                    last_report = rep
                else:
                    for tk in target_keys:
                        pentry = self._pending_keys.get(tk)
                        if pentry is None:
                            continue
                        rep = self.td.withdraw_source(
                            producer_id=pentry["producer_id"],
                            event_id=pentry["event_id"],
                            reason=reason,
                            layer=pentry.get("layer"),
                            corpus=pentry.get("corpus"),
                        )
                        if not isinstance(rep, dict):
                            raise ValueError("invalid withdrawal response")
                        expected_eps = set(pentry.get("episode_ids") or ())
                        returned_eps = list(rep.get("withdrawn_episodes") or ())
                        if expected_eps and all(isinstance(x, int) for x in expected_eps):
                            if not expected_eps.issubset(set(returned_eps)):
                                raise ValueError("withdrawal receipt missing expected episode id")
                        all_withdrawn_eps.extend(returned_eps)
                        last_report = rep
            except Exception as exc:
                self._pending_withdrawal_replay = True
                raise WithdrawalReplayError(exc) from exc

            self.epoch_compiled_text = None
            self.epoch_bridge_msgs = None
            self.epoch_terms = set()
            self.epoch_tail_start = 0
            self.epoch_reader_policy_key = None
            self.current_projection_id = _new_projection_id()
            self._active_tickets.clear()
            self._clear_exact_item_token_cache_locked()

            newly_withdrawn_ords: set[int] = set()
            for tk in target_keys:
                pentry = self._pending_keys.get(tk)
                if pentry is not None and isinstance(pentry.get("original_ordinal"), int):
                    newly_withdrawn_ords.add(pentry["original_ordinal"])
            for ep_id in all_withdrawn_eps:
                if isinstance(ep_id, int) and not isinstance(ep_id, bool):
                    self._withdrawn_episode_ids.add(ep_id)

            expanded_withdrawn = set(self._withdrawn_positions) | set(newly_withdrawn_ords)
            for grp in self._last_validated_groups:
                if any(idx in expanded_withdrawn for idx in grp):
                    expanded_withdrawn.update(grp)
            self._withdrawn_positions.update(expanded_withdrawn)
            self._last_permitted_messages = tuple(
                (oi, msg)
                for oi, msg in self._last_permitted_messages
                if oi not in expanded_withdrawn
            )

            self.working_state.reset()
            if self.working_state_slots:
                for oi, msg in self._last_permitted_messages:
                    if oi not in expanded_withdrawn:
                        self.working_state.ingest_message(msg)
                ws_text = self.working_state.render()
                self.working_state.consume_dirty()
            else:
                ws_text = ""
            if hasattr(self.td, "set_memory_block"):
                self.td.set_memory_block("task", "working_state", ws_text)
            self._last_validated_groups = tuple(
                grp for grp in self._last_validated_groups
                if not any(idx in expanded_withdrawn for idx in grp)
            )
            if self._last_permitted_messages:
                self.accepted_prefix = [
                    _message_fingerprint(msg) for _, msg in self._last_permitted_messages
                ]
            self._promote_pending_keys_locked()
            self._recompute_ingest_cursor()
            out_rep = dict(last_report)
            out_rep["withdrawn_episodes"] = all_withdrawn_eps
            out_rep["epoch"] = self.checkpoint_epoch
            return out_rep

    def resolve_request_reader_state(
        self,
        payload: dict[str, Any] | None = None,
        *,
        tool_and_template_overhead: int = 0,
    ) -> ResolvedReaderState:
        return resolve_reader_state(
            reader_profile=self.reader_profile,
            reader_model=self.reader_model,
            payload=payload,
            thinking=self.thinking,
            disable_thinking=self.disable_thinking,
            min_score_ratio=self.min_score_ratio,
            physical_context=self.ctx_size,
            tool_and_template_overhead=tool_and_template_overhead,
            default_generation_allowance=max(1, self.gen_headroom_tokens()) if self.ctx_size > 0 else 0,
            shared_reasoning_allowance=self.shared_reasoning_allowance,
        )

    def reset_task(
        self,
        new_hash: str,
        first_msg_text: str,
        *,
        session_id: str | None = None,
        first_msg_role: str | None = None,
        first_msg_ts: str | None = None,
        defer_init: bool = False,
        permitted_view: PermittedHistory | None = None,
    ) -> float:
        if permitted_view is not None:
            first_orig_idx = permitted_view.compact_to_orig[0]
            first_occ = permitted_view.occurrences[first_orig_idx]
            if first_orig_idx in permitted_view.withdrawn_ordinals:
                raise WithdrawalReplayError("withdrawn_first_message")
        else:
            first_orig_idx = 0
            first_occ = None

        if self._td_factory is not None:
            staged_td = self._td_factory(new_hash)
        else:
            if not self.binary:
                raise RuntimeError("--binary is required in thaladex mode")
            staged_td = IsolatedThaladex(
                tag=new_hash,
                binary=self.binary,
                embed_endpoint=self.embed_endpoint,
                embed_model=self.embed_model,
                embed_api_key_env=self.embed_api_key_env,
                rerank_endpoint=self.rerank_endpoint,
                rerank_model=self.rerank_model,
                rerank_mode=self.rerank_mode,
                rerank_candidates=self.rerank_candidates,
                length_penalty_mode=self.length_penalty_mode,
                pack_format=self.pack_format,
                compile_cache_entries=self.compile_cache_entries,
                chunk_size=self.chunk_size,
                max_ingest_chars=self.max_ingest_chars,
                max_tool_archive_chars=self.max_tool_archive_chars,
                query_max_chars=self.query_max_chars,
                expand_neighbors=self.expand_neighbors,
                reader_profile=self.reader_profile,
                thinking=self.thinking,
                min_score_ratio=self.min_score_ratio,
            )
            staged_td.start()

        if isinstance(staged_td, IsolatedThaladex):
            staged_td.strict_receipts = bool(
                self._td_factory is None or self.trigger == "exact" or self._withdrawal_state_path is not None
            )
            staged_td.require_episode_ids = bool(
                self._withdrawal_state_path is not None or self._td_factory is None
            )
            staged_td._withdrawn_event_ids.update(self._withdrawn_event_ids)

        staged_acked: set[int] = set()
        staged_rejected: set[int] = set()
        staged_failed: set[int] = set()
        staged_uncertain: set[int] = set()
        staged_degraded: set[int] = set()
        staged_truncations: dict[int, dict[str, Any]] = {}
        staged_acked_occs: dict[str, dict[str, Any]] = {}
        staged_legacy_titles: dict[str, str] = {}
        init_ms = 0.0

        def stage_status(idx: int, status: str) -> None:
            if status in ("acked", "empty"):
                staged_acked.add(idx)
            elif status == "rejected":
                staged_rejected.add(idx)
            elif status == "uncertain":
                staged_uncertain.add(idx)
            elif status == "degraded":
                staged_degraded.add(idx)
            else:
                staged_failed.add(idx)

        try:
            if not defer_init:
                ep_title0 = "task-init" if first_orig_idx == 0 else f"msg-{first_orig_idx}-{first_msg_role or 'unknown'}"
                if hasattr(staged_td, "ingest_episodes_batch"):
                    if permitted_view is not None and (
                        self._withdrawal_state_path is not None
                        or (first_occ is not None and first_occ.client_id is not None)
                    ):
                        item0 = (ep_title0, first_msg_text, first_msg_role, first_msg_ts, first_orig_idx, first_occ.event_id)
                    else:
                        item0 = (ep_title0, first_msg_text, first_msg_role, first_msg_ts, first_orig_idx)
                    if permitted_view is not None and isinstance(staged_td, IsolatedThaladex):
                        init_ms = float(staged_td.ingest_episodes_batch([item0], permitted_view=permitted_view))
                    else:
                        init_ms = float(staged_td.ingest_episodes_batch([item0]))
                    rep = getattr(staged_td, "last_ingest_report", {}) or {}
                    for loss in rep.get("truncation_diagnostics", []):
                        entry = {
                            "item_index": first_orig_idx,
                            "truncated_chars": loss["truncated_chars"],
                            "omitted_range": loss["omitted_range"],
                        }
                        if loss.get("reason"):
                            entry["reason"] = loss["reason"]
                        staged_truncations[first_orig_idx] = entry
                    st0 = (rep.get("item_statuses") or {}).get(0, "failed")
                    stage_status(first_orig_idx, st0)
                    if st0 == "acked" and first_occ is not None:
                        ev_id0 = item0[5] if len(item0) >= 6 else compute_legacy_rc6_event_id(
                            ep_title0,
                            _infer_message_role(ep_title0, first_msg_text, explicit_role=first_msg_role),
                            _parse_source_timestamp(first_msg_ts)[0],
                            first_orig_idx,
                            first_msg_text,
                        )
                        td_b = getattr(staged_td, "_episode_bindings", {}) or {}
                        matched_eps = tuple(
                            b["episode_id"]
                            for b in td_b.values()
                            if b.get("event_id") == ev_id0 and isinstance(b.get("episode_id"), int)
                        )
                        matched_cks = tuple(ck for ck, b in td_b.items() if b.get("event_id") == ev_id0)
                        k0 = f"{first_occ.producer}\0{first_occ.event_id}"
                        staged_acked_occs[k0] = {
                            "owner_id": first_occ.owner,
                            "layer": first_occ.layer,
                            "corpus": first_occ.corpus,
                            "producer_id": first_occ.producer,
                            "event_id": first_occ.event_id,
                            "kind": "client" if first_occ.client_id is not None else "legacy",
                            "client_id": first_occ.client_id,
                            "revision": first_occ.revision,
                            "original_ordinal": first_occ.original_ordinal,
                            "role": first_occ.role,
                            "canonical_fp": first_occ.canonical_fingerprint,
                            "structural_fp": first_occ.structural_fingerprint,
                            "aliases": list(first_occ.legacy_rc6_aliases),
                            "source_ref": "shell",
                            "source": "shell",
                            "chunk_keys": list(matched_cks),
                            "episode_ids": list(matched_eps),
                            "ack_part_ids": [f"{i}:{ep}" for i, ep in enumerate(matched_eps)],
                            "parts": list(range(max(len(matched_cks), len(matched_eps), 1))),
                            "status": "acked",
                            "legacy_title": None,
                        }
                else:
                    try:
                        init_ms = float(staged_td.add_episode(ep_title0, first_msg_text))
                        stage_status(first_orig_idx, "acked")
                        if first_occ is not None:
                            k0 = f"{first_occ.producer}\0{first_occ.event_id}"
                            staged_acked_occs[k0] = {
                                "owner_id": first_occ.owner,
                                "layer": first_occ.layer,
                                "corpus": first_occ.corpus,
                                "producer_id": first_occ.producer,
                                "event_id": first_occ.event_id,
                                "kind": "client" if first_occ.client_id is not None else "legacy",
                                "client_id": first_occ.client_id,
                                "revision": first_occ.revision,
                                "original_ordinal": first_occ.original_ordinal,
                                "role": first_occ.role,
                                "canonical_fp": first_occ.canonical_fingerprint,
                                "structural_fp": first_occ.structural_fingerprint,
                                "aliases": list(first_occ.legacy_rc6_aliases),
                                "source_ref": "shell",
                                "source": "shell",
                                "chunk_keys": [],
                                "episode_ids": [],
                                "ack_part_ids": [],
                                "parts": [0],
                                "status": "acked",
                                "legacy_title": ep_title0,
                            }
                            staged_legacy_titles[ep_title0] = k0
                    except Exception as exc:
                        kind = IsolatedThaladex._classify_ingest_exception(exc)
                        stage_status(first_orig_idx, "uncertain" if kind == "uncertain" else "failed")

            if self._td_factory is not None and self._pending_keys:
                if not hasattr(staged_td, "withdraw_source"):
                    raise WithdrawalReplayError("store backend does not support withdraw_source")
                for pentry in self._pending_keys.values():
                    rep = staged_td.withdraw_source(
                        producer_id=pentry["producer_id"],
                        event_id=pentry["event_id"],
                        layer=pentry.get("layer"),
                        corpus=pentry.get("corpus"),
                    )
                    expected_eps = set(pentry.get("episode_ids") or ())
                    if expected_eps and isinstance(rep, dict):
                        returned_eps = set(rep.get("withdrawn_episodes") or ())
                        if all(isinstance(x, int) for x in expected_eps) and not expected_eps.issubset(returned_eps):
                            raise WithdrawalReplayError("pending_withdrawal_missing_expected_episode")
        except Exception:
            if staged_td is not None and staged_td is not self.td:
                try:
                    staged_td.close()
                except Exception:
                    pass
            raise

        old_td = self.td
        self.td = staged_td
        self.task_hash = new_hash
        self.session_id = session_id
        self.accepted_prefix = []
        self.acked_indices = staged_acked
        self.rejected_indices = staged_rejected
        self.failed_indices = staged_failed
        self.uncertain_indices = staged_uncertain
        self.degraded_indices = staged_degraded
        self.truncations = staged_truncations
        self._acked_occurrences.update(staged_acked_occs)
        for ak, ainfo in staged_acked_occs.items():
            for alias in ainfo.get("aliases") or ():
                targets = self._identity_aliases.setdefault(alias, [])
                if ak not in targets:
                    targets.append(ak)
        self._legacy_title_map.update(staged_legacy_titles)
        self._withdrawn_positions = set(permitted_view.withdrawn_ordinals) if permitted_view else set()
        for went in {**self._committed_keys, **self._pending_keys}.values():
            oo = went.get("original_ordinal")
            if isinstance(oo, int):
                self._withdrawn_positions.add(oo)
        self.ingested_count = 0
        self.bypassed_turns = 0
        self.epoch_compiled_text = None
        self.epoch_bridge_msgs = None
        self.epoch_terms = set()
        self.epoch_tail_start = 0
        self.epoch_reader_policy_key = None
        self.working_state.reset()
        self.current_projection_id = _new_projection_id()
        self._active_tickets.clear()
        self._clear_exact_item_token_cache_locked()
        self._recompute_ingest_cursor()
        if old_td is not None and old_td is not staged_td:
            try:
                old_td.close()
            except Exception:
                pass
        return init_ms

    def _select_tail(
        self,
        messages: list[dict[str, Any]],
        max_tail: int,
    ) -> list[dict[str, Any]]:
        """Select an assistant-aligned suffix leaving at least 1 earlier message after messages[0]."""
        n = len(messages)
        if n <= 3:
            return []
        effective_max = max_tail
        if (self.trigger == "pressure" or self.dynamic_tail) and n <= 1 + effective_max:
            # Allow early-turn compaction (e.g. m=5, 7, 9) by shrinking initial tail window
            # so at least 2 earlier messages after messages[0] can be archived into Thaladex.
            effective_max = max(2, n - 3)

        # Candidate start index in messages[2 .. n-2] (strictly > 1 so len(messages) > 1 + len(tail)).
        min_start = 2
        max_start = n - 2
        target_start = max(min_start, n - effective_max)

        # Preserve exact v2 alignment when possible: if target_start is not assistant, try target_start - 1
        # (extending tail by 1 if it still leaves >= 1 archived turn), else scan forward to next assistant.
        chosen_start: int | None = None
        if target_start <= max_start and messages[target_start].get("role") == "assistant":
            chosen_start = target_start
        elif target_start - 1 >= min_start and messages[target_start - 1].get("role") == "assistant":
            chosen_start = target_start - 1
        else:
            for idx in range(target_start + 1, max_start + 1):
                if messages[idx].get("role") == "assistant":
                    chosen_start = idx
                    break
            if chosen_start is None:
                for idx in range(target_start - 1, min_start - 1, -1):
                    if messages[idx].get("role") == "assistant":
                        chosen_start = idx
                        break

        if chosen_start is None:
            return []
        return [copy.deepcopy(m) for m in messages[chosen_start:]]

    def _apply_spillover_to_tail(self, tail: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        if not self.dynamic_tail or self.spillover_chars <= 0:
            return tail, 0
        spillovers = 0
        out: list[dict[str, Any]] = []
        for m in tail:
            role = m.get("role", "")
            content = m.get("content")
            if role in ("user", "tool") and isinstance(content, str) and len(content) > self.spillover_chars:
                nm = copy.deepcopy(m)
                nm["content"] = build_error_preserving_stub(content, self.spillover_chars)
                out.append(nm)
                spillovers += 1
            else:
                out.append(m)
        return out, spillovers

    def _shrink_tail_to_fit(
        self,
        first_msg: dict[str, Any],
        bridge_msgs: list[dict[str, Any]],
        tail: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Shrink active tail while strictly preserving assistant-first Jinja role alternation."""
        if not self.dynamic_tail:
            return tail
        headroom = self.gen_headroom_tokens()
        cur = list(tail)
        while len(cur) > 2:
            est = self.estimator.estimate_messages([first_msg] + bridge_msgs + cur)
            if est + headroom <= self.ctx_size:
                break
            # Find the earliest subsequent assistant-aligned suffix of length >= 2.
            next_assistant = None
            for idx in range(1, len(cur) - 1):
                if cur[idx].get("role") == "assistant":
                    next_assistant = idx
                    break
            if next_assistant is None:
                break
            cur = cur[next_assistant:]
        return cur

    def _build_bridge(self, compiled_text: str) -> list[dict[str, Any]]:
        bridge_a = {
            "role": "assistant",
            "content": '{"analysis":"Earlier turns archived in Thaladex workspace memory.","plan":"Continue from compiled workspace memory and recent turns.","commands":[]}',
        }
        bridge_u = {
            "role": "user",
            "content": f"## Relevant Earlier Workspace Memory (Thaladex Compiled)\n{compiled_text}\n\nProceed using this memory and the recent turns below.",
        }
        return [bridge_a, bridge_u]

    def _preflight_tool_archive_ceiling_locked(self, view: PermittedHistory) -> None:
        max_chars = int(self.max_tool_archive_chars)
        worst_required = 0
        for m in view.allowed_messages:
            if m.get("role") != "tool":
                continue
            wrapped_text = f"[tool {m.get('tool_call_id')}]\n{msg_text(m)}"
            req_chars = len(wrapped_text)
            if req_chars > max_chars and req_chars > worst_required:
                worst_required = req_chars
        if worst_required > max_chars:
            raise OversizedToolArchiveError(worst_required, max_chars)

    def _run_non_exact_permitted_locked(
        self,
        view: PermittedHistory,
        raw_messages: list[dict[str, Any]],
        session_id: str | None,
        *,
        request_payload: dict[str, Any] | None = None,
        reader_state: ResolvedReaderState | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        self._preflight_tool_archive_ceiling_locked(view)
        perm_msgs = list(view.allowed_messages)
        first_txt = msg_text(perm_msgs[0])
        msg_fps = [
            view.occurrences[view.compact_to_orig[c]].canonical_fingerprint
            for c in range(len(perm_msgs))
        ]
        if session_id:
            h = hashlib.sha256(f"{session_id}\0{msg_fps[0]}".encode("utf-8")).hexdigest()[:16]
        else:
            h = hashlib.sha256(msg_fps[0].encode("utf-8")).hexdigest()[:16]

        ingest_ms = 0.0
        compile_ms = 0.0
        comp_meta: dict[str, Any] = {}
        compacted = False
        invoked = False
        spillovers = 0
        epoch_reused = False
        freshness_supplement = False
        bypassed = False
        prefix_diverged = False
        task_rebuilt = bool(self._permit_rebuilt_pending)
        self._permit_rebuilt_pending = False
        transformed = view.had_omissions
        loss_disclosed = view.had_omissions
        transformation_reason: str | None = "withdrawal_exclusion" if view.had_omissions else None
        unacked_history_preserved = False
        ingest_blocked = False
        ingest_error: str | None = None
        timestamp_diagnostics: list[dict[str, Any]] = []
        truncation_diagnostics: list[dict[str, Any]] = []
        ingest_attempted_this_turn = 0
        effective_budget = self.compile_budget
        out_msgs: list[dict[str, Any]] = raw_messages if not view.had_omissions else list(perm_msgs)

        if reader_state is None:
            reader_state = self.resolve_request_reader_state(request_payload)
        current_policy_key = (
            reader_state.effective_thinking,
            reader_state.resolved_profile,
            reader_state.min_score_ratio,
            reader_state.final_model_alias,
        )
        est_full = self.estimator.estimate_messages(perm_msgs)
        headroom = (
            reader_state.total_generation_allowance
            if reader_state.total_generation_allowance > 0
            else self.gen_headroom_tokens()
        )

        if self.td is None:
            need_reset = True
        elif self.session_id != session_id or self.task_hash != h:
            need_reset = True
            prefix_diverged = True
        elif len(perm_msgs) < len(self.accepted_prefix):
            need_reset = True
            prefix_diverged = True
        elif any(msg_fps[i] != self.accepted_prefix[i] for i in range(len(self.accepted_prefix))):
            need_reset = True
            prefix_diverged = True
        else:
            need_reset = False

        if (
            not need_reset
            and not self.accepted_prefix
            and self.ingested_count > 0
            and not self.acked_indices
        ):
            for seeded_ci in range(min(self.ingested_count, len(perm_msgs))):
                self.acked_indices.add(view.compact_to_orig[seeded_ci])
            self.accepted_prefix = list(msg_fps[: min(self.ingested_count, len(perm_msgs))])

        if need_reset:
            first_role = str(perm_msgs[0].get("role", "unknown"))
            first_raw_ts = perm_msgs[0].get("timestamp") or perm_msgs[0].get("created_at")
            ingest_ms += self.reset_task(
                h,
                first_txt,
                session_id=session_id,
                first_msg_role=first_role,
                first_msg_ts=first_raw_ts if isinstance(first_raw_ts, str) else None,
                permitted_view=view,
            )
            task_rebuilt = True
            if hasattr(self.td, "last_ingest_report"):
                timestamp_diagnostics.extend(self.td.last_ingest_report.get("timestamp_diagnostics") or [])
            if self.working_state_slots:
                self.working_state.ingest_message(perm_msgs[0])

        pending_indices: list[int] = []
        pending_items: list[Any] = []
        settled_indices = (
            self.acked_indices
            | self.rejected_indices
            | self.uncertain_indices
            | self.degraded_indices
            | self._withdrawn_positions
        )
        for compact_idx in range(len(perm_msgs)):
            orig_idx = view.compact_to_orig[compact_idx]
            if orig_idx in settled_indices:
                continue
            m = perm_msgs[compact_idx]
            role = str(m.get("role", "unknown"))
            raw_ts = m.get("timestamp") if "timestamp" in m else m.get("created_at")
            if orig_idx == 0:
                ep_title = "task-init"
                ep_content = msg_text(m)
            else:
                ep_title = f"msg-{orig_idx}-{role}"
                ep_content = f"[{role}] {msg_text(m)}"
            occ = view.occurrences[orig_idx]
            pending_indices.append(orig_idx)
            if self._withdrawal_state_path is not None or occ.client_id is not None:
                pending_items.append((ep_title, ep_content, role, raw_ts, orig_idx, occ.event_id))
            else:
                pending_items.append((ep_title, ep_content, role, raw_ts, orig_idx))
            if self.working_state_slots:
                self.working_state.ingest_message(m)

        ingest_attempted_this_turn = len(pending_items)
        if pending_items:
            if hasattr(self.td, "ingest_episodes_batch"):
                if isinstance(self.td, IsolatedThaladex):
                    ingest_ms += float(self.td.ingest_episodes_batch(pending_items, permitted_view=view))
                else:
                    ingest_ms += float(self.td.ingest_episodes_batch(pending_items))
                rep = getattr(self.td, "last_ingest_report", {}) or {}
                item_statuses = rep.get("item_statuses") or {}
                self._remember_truncations(rep, pending_indices)
                timestamp_diagnostics.extend(
                    {**item, "item_index": pending_indices[item["item_index"]]}
                    for item in rep.get("timestamp_diagnostics", [])
                )
                td_bindings = getattr(self.td, "_episode_bindings", {}) or {}
                for local_i, orig_idx in enumerate(pending_indices):
                    st_name = item_statuses.get(local_i, "failed")
                    self._record_index_status(orig_idx, st_name)
                    if st_name == "acked":
                        occ = view.occurrences[orig_idx]
                        if self._withdrawal_state_path is not None or occ.client_id is not None:
                            ev_id = occ.event_id
                        else:
                            it = pending_items[local_i]
                            ev_id = compute_legacy_rc6_event_id(
                                it[0],
                                _infer_message_role(it[0], it[1], explicit_role=it[2]),
                                _parse_source_timestamp(it[3])[0],
                                orig_idx,
                                it[1],
                            )
                        matched_eps = tuple(
                            b["episode_id"]
                            for b in td_bindings.values()
                            if b.get("event_id") == ev_id and isinstance(b.get("episode_id"), int)
                        )
                        matched_cks = tuple(
                            ck for ck, b in td_bindings.items() if b.get("event_id") == ev_id
                        )
                        self._record_acked_occurrence_locked(
                            occ,
                            source_ref="shell",
                            source="shell",
                            chunk_keys=matched_cks,
                            episode_ids=matched_eps,
                            status="acked",
                        )
            else:
                for local_i, it in enumerate(pending_items):
                    ep_title, ep_content, _, raw_ts, orig_idx = it[:5]
                    _, ts_err = _parse_source_timestamp(raw_ts)
                    if ts_err is not None:
                        timestamp_diagnostics.append({"item_index": orig_idx, "error": ts_err})
                    try:
                        ingest_ms += float(self.td.add_episode(ep_title, ep_content))
                        self._record_index_status(orig_idx, "acked")
                        occ = view.occurrences[orig_idx]
                        self._record_acked_occurrence_locked(
                            occ,
                            source_ref="shell",
                            source="shell",
                            status="acked",
                            legacy_title=ep_title,
                        )
                    except Exception as exc:
                        kind = IsolatedThaladex._classify_ingest_exception(exc)
                        self._record_index_status(orig_idx, "uncertain" if kind == "uncertain" else "failed")

        self._recompute_ingest_cursor()

        if self.working_state_slots and (self.working_state.consume_dirty() or task_rebuilt):
            ws_text = self.working_state.render()
            ingest_ms += self.td.set_memory_block("task", "working_state", ws_text)

        if self._pending_keys:
            if (
                self._td_factory is None
                and not self.uncertain_indices
                and not self.failed_indices
                and not self.rejected_indices
            ):
                self._promote_pending_keys_locked()
            else:
                raise WithdrawalReplayError("pending_withdrawal_unreconciled")

        self._update_prefix_tracking_locked(view, msg_fps)

        if self.trigger == "pressure":
            pressure_limit = int(self.ctx_size * self.pressure_ratio)
            should_trigger = len(perm_msgs) > 3 and (
                est_full > pressure_limit or (est_full + headroom) > self.ctx_size
            )
        else:
            should_trigger = len(perm_msgs) > 1 + self.tail_msgs

        if self.transparent_bypass and (est_full + headroom) <= self.ctx_size:
            if self.trigger != "pressure" or est_full <= int(self.ctx_size * self.pressure_ratio):
                should_trigger = False
                bypassed = True
                self.bypassed_turns += 1

        if (
            not should_trigger
            and self.sticky_epoch != "off"
            and self.epoch_bridge_msgs is not None
            and self.epoch_reader_policy_key == current_policy_key
            and not bypassed
        ):
            should_trigger = len(perm_msgs) > 1 + self.tail_msgs

        truncation_diagnostics = list(self.truncations.values())
        if self.truncations or (
            (should_trigger or self.dynamic_tail)
            and (self.uncertain_indices or self.failed_indices or self.rejected_indices or self.degraded_indices)
        ):
            should_trigger = False
            if est_full + headroom <= self.ctx_size:
                unacked_history_preserved = True
            else:
                ingest_blocked = True
                ingest_error = "unacknowledged_history_cannot_be_discarded"

        if should_trigger:
            tail = self._select_tail(perm_msgs, self.tail_msgs)
            valid_boundary = (
                len(perm_msgs) > 1 + len(tail)
                and len(tail) >= 2
                and tail[0].get("role") == "assistant"
            )
            if valid_boundary:
                tail_start_idx = len(perm_msgs) - len(tail)
                unacked_archived = [
                    view.compact_to_orig[ci]
                    for ci in range(1, tail_start_idx)
                    if view.compact_to_orig[ci] not in self.acked_indices
                    and view.compact_to_orig[ci] not in self._withdrawn_positions
                ]
                if unacked_archived:
                    valid_boundary = False
                    if est_full + headroom <= self.ctx_size:
                        out_msgs = raw_messages if not view.had_omissions else list(perm_msgs)
                        unacked_history_preserved = True
                    else:
                        out_msgs = raw_messages if not view.had_omissions else list(perm_msgs)
                        ingest_blocked = True
                        ingest_error = "unacknowledged_history_cannot_be_discarded"
            if valid_boundary:
                tail, spillovers = self._apply_spillover_to_tail(tail)
                sys_tail_tokens = (
                    rendered_tokens(self.estimator, request_payload, [perm_msgs[0]] + tail)
                    if (
                        request_payload is not None
                        and self.estimator.mode == "tokenize"
                        and self.estimator.upstream_host
                        and self.estimator.upstream_port
                    )
                    else self.estimator.estimate_messages([perm_msgs[0]] + tail)
                )
                if self.adaptive_budget:
                    margin = 0 if self.shared_reasoning_allowance else 120
                    slack = self.ctx_size - headroom - sys_tail_tokens - margin
                    effective_budget = max(64, min(self.compile_budget, min(1600, max(64, slack))))

                last_user_txt = msg_text(perm_msgs[-1])
                query = f"{first_txt[-1200:]}\nLatest terminal state:\n{last_user_txt[-1000:]}"

                can_reuse_epoch = (
                    self.sticky_epoch != "off"
                    and self.epoch_bridge_msgs is not None
                    and self.epoch_compiled_text is not None
                    and self.epoch_reader_policy_key == current_policy_key
                )
                if can_reuse_epoch:
                    epoch_tail = [copy.deepcopy(m) for m in perm_msgs[self.epoch_tail_start :]]
                    if len(epoch_tail) >= 2:
                        epoch_tail, ep_spills = self._apply_spillover_to_tail(epoch_tail)
                        est_with_epoch = self.estimator.estimate_messages(
                            [perm_msgs[0]] + self.epoch_bridge_msgs + epoch_tail
                        )
                        if est_with_epoch + headroom <= self.ctx_size:
                            tail = epoch_tail
                            spillovers = ep_spills
                        else:
                            can_reuse_epoch = False
                    else:
                        can_reuse_epoch = False

                if can_reuse_epoch and self.epoch_bridge_msgs is not None:
                    bridge = self.epoch_bridge_msgs
                    epoch_reused = True
                    if self.sticky_epoch == "freshness_guarded":
                        novel_terms = extract_salient_terms(last_user_txt) - self.epoch_terms
                        needs_fresh = detect_error_signal(last_user_txt) or len(novel_terms) >= 2
                        available = effective_budget - self.estimator.estimate_text(
                            (self.epoch_compiled_text or "") + "\n\n[Supplemental Memory Refresh]\n"
                        )
                        if needs_fresh and available >= 64:
                            supp_budget = min(available, max(200, min(350, effective_budget // 3)))
                            excl = [msg_text(m) for m in tail] if self.exclude_tail else []
                            if self.epoch_compiled_text:
                                excl.append(self.epoch_compiled_text)
                            supp_text, supp_meta, supp_ms = _call_td_compile(
                                self.td,
                                query,
                                token_budget=supp_budget,
                                exclude_texts=excl or None,
                                include_core_blocks=self.working_state_slots,
                                max_core_block_tokens=DEFAULT_WORKING_STATE_MAX_TOKENS
                                if self.working_state_slots
                                else None,
                                reader_profile=self.reader_profile,
                                reader_model=reader_state.final_model_alias,
                                thinking=reader_state.effective_thinking,
                                min_score_ratio=reader_state.explicit_overrides.min_score_ratio,
                            )
                            compile_ms += supp_ms
                            self._verify_compiled_meta_clean_locked(supp_meta)
                            comp_meta = supp_meta
                            invoked = True
                            if supp_text and self.estimator.estimate_text(supp_text) <= available:
                                freshness_supplement = True
                                tail_copy = copy.deepcopy(tail)
                                last_m = tail_copy[-1]
                                cur_c = msg_text(last_m)
                                last_m["content"] = f"{cur_c}\n\n[Supplemental Memory Refresh]\n{supp_text}"
                                tail = tail_copy
                                self.epoch_terms.update(extract_salient_terms(supp_text))
                    tail = self._shrink_tail_to_fit(perm_msgs[0], bridge, tail)
                    cand_msgs = [perm_msgs[0]] + bridge + tail
                else:
                    excl_texts = [msg_text(m) for m in tail] if self.exclude_tail else None
                    compiled_text, comp_meta, compile_ms = _call_td_compile(
                        self.td,
                        query,
                        token_budget=effective_budget,
                        exclude_texts=excl_texts,
                        include_core_blocks=self.working_state_slots,
                        max_core_block_tokens=DEFAULT_WORKING_STATE_MAX_TOKENS
                        if self.working_state_slots
                        else None,
                        reader_profile=self.reader_profile,
                        reader_model=reader_state.final_model_alias,
                        thinking=reader_state.effective_thinking,
                        min_score_ratio=reader_state.explicit_overrides.min_score_ratio,
                    )
                    invoked = True
                    self._verify_compiled_meta_clean_locked(comp_meta)
                    if compiled_text and self.ctx_size > 0 and isinstance(comp_meta, dict) and comp_meta.get("selected"):
                        extra_margin = 0 if self.shared_reasoning_allowance else 96
                        base_reserved = headroom + sys_tail_tokens + extra_margin
                        fitted_text, fitted_cites, fitted_omitted = fit_whole_items_for_reader(
                            compiled_text,
                            comp_meta,
                            max_reader_tokens=min(self.ctx_size, effective_budget + base_reserved),
                            reserved_tokens=base_reserved,
                            estimator=self.estimator,
                        )
                        compiled_text = fitted_text
                        comp_meta = dict(comp_meta)
                        comp_meta["citation_map"] = fitted_cites
                        comp_meta["omitted_support"] = fitted_omitted
                    if compiled_text:
                        bridge = self._build_bridge(compiled_text)
                        tail = self._shrink_tail_to_fit(perm_msgs[0], bridge, tail)
                        cand_msgs = [perm_msgs[0]] + bridge + tail
                        if self.sticky_epoch != "off":
                            self.epoch_compiled_text = compiled_text
                            self.epoch_bridge_msgs = copy.deepcopy(bridge)
                            self.epoch_terms = extract_salient_terms(compiled_text)
                            self.epoch_tail_start = max(1, len(perm_msgs) - len(tail))
                            self.epoch_reader_policy_key = current_policy_key
                    else:
                        cand_msgs = perm_msgs

                if cand_msgs is not perm_msgs:
                    chars_orig = sum(len(msg_text(m)) for m in perm_msgs)
                    chars_cand = sum(len(msg_text(m)) for m in cand_msgs)
                    ratio = chars_orig / max(1, chars_cand)
                    est_cand = self.estimator.estimate_messages(cand_msgs)
                    if self.bloat_gate == "strict_115" and ratio < 1.15:
                        if est_full + headroom <= self.ctx_size:
                            out_msgs = raw_messages if not view.had_omissions else list(perm_msgs)
                        else:
                            out_msgs = [perm_msgs[0]] + tail
                            compacted = True
                    elif self.bloat_gate == "capacity_aware":
                        if est_cand + headroom <= self.ctx_size:
                            out_msgs = cand_msgs
                            compacted = True
                        else:
                            out_msgs = [perm_msgs[0]] + self._shrink_tail_to_fit(perm_msgs[0], [], tail)
                            compacted = True
                    else:
                        out_msgs = cand_msgs
                        compacted = True

        if (
            not compacted
            and not bypassed
            and not unacked_history_preserved
            and not ingest_blocked
            and self.dynamic_tail
            and self.spillover_chars > 0
            and len(perm_msgs) >= 2
        ):
            spilled_tail, early_spills = self._apply_spillover_to_tail(perm_msgs[1:])
            if early_spills > 0:
                out_msgs = [perm_msgs[0]] + spilled_tail
                spillovers += early_spills
                transformed = True
                loss_disclosed = True
                transformation_reason = "spillover_truncation"

        if compacted or out_msgs is not raw_messages:
            checked_groups(out_msgs, view.static_count)

        chars_in = sum(len(msg_text(m)) for m in perm_msgs)
        chars_out = sum(len(msg_text(m)) for m in out_msgs)
        corpus_est = int(comp_meta.get("corpus_tokens_est") or 0)
        comp_used = int(comp_meta.get("tokens_used") or 0)
        saved_est = max(0, corpus_est - comp_used) if invoked and corpus_est > 0 else 0
        bloat_turn = bool(compacted and chars_out > chars_in)

        info: dict[str, Any] = {
            "mode": self.mode,
            "binary": self.binary,
            "owner_id": view.owner_id,
            "withdrawal_epoch": self.checkpoint_epoch,
            "projection_id": view.projection_id,
            "task_hash": h,
            "msg_count_in": len(perm_msgs),
            "msg_count_out": len(out_msgs),
            "chars_in": chars_in,
            "chars_out": chars_out,
            "est_prompt_tokens": self.estimator.estimate_messages(out_msgs),
            "effective_compile_budget": effective_budget,
            "compression_ratio": round(chars_in / max(1, chars_out), 3),
            "compacted": compacted,
            "bloat_turn": bloat_turn,
            "spillovers": spillovers,
            "epoch_reused": epoch_reused,
            "freshness_supplement": freshness_supplement,
            "bypassed": bypassed,
            "bypassed_turns": self.bypassed_turns,
            "transformed": transformed or compacted or spillovers > 0,
            "loss_disclosed": loss_disclosed or spillovers > 0 or bool(truncation_diagnostics),
            "transformation_reason": transformation_reason,
            "prefix_diverged": prefix_diverged,
            "task_rebuilt": task_rebuilt,
            "session_id_present": session_id is not None,
            "ingest_cursor": self.ingested_count,
            "ingest_attempted": ingest_attempted_this_turn,
            "ingest_acked": len(self.acked_indices),
            "ingest_rejected": len(self.rejected_indices),
            "ingest_failed": len(self.failed_indices),
            "ingest_uncertain": len(self.uncertain_indices),
            "ingest_degraded": len(self.degraded_indices),
            "ingest_missing_facts": int(
                (getattr(self.td, "last_ingest_report", {}) or {}).get("missing_facts_count") or 0
            )
            if self.td is not None
            else 0,
            "ingest_incomplete": bool(
                self.failed_indices or self.rejected_indices or self.uncertain_indices or self.degraded_indices or truncation_diagnostics
            ),
            "unacked_history_preserved": unacked_history_preserved,
            "ingest_blocked": ingest_blocked,
            "ingest_error": ingest_error,
            "timestamp_diagnostics": timestamp_diagnostics,
            "truncation_diagnostics": truncation_diagnostics,
            "compile_failed": bool(comp_meta.get("error")),
            "thaladex_invoked": invoked,
            "thaladex_ingest_ms": round(ingest_ms, 2),
            "thaladex_compile_ms": round(compile_ms, 2),
            "corpus_tokens_est": corpus_est,
            "compiled_tokens_used": comp_used,
            "corpus_tokens_saved": saved_est,
            "tokens_saved_pct": comp_meta.get("tokens_saved_pct"),
            "ctx_size": self.ctx_size,
            "resolved_reader_state": reader_state.with_measured_overhead(est_full).to_dict(),
            "toggles": {
                "tail_msgs": self.tail_msgs,
                "compile_budget": self.compile_budget,
                "chunk_size": self.chunk_size,
                "expand_neighbors": self.expand_neighbors,
                "rerank_enabled": bool(self.rerank_endpoint and self.rerank_model and self.rerank_mode not in ("off", "rust_heuristic")),
                "rerank_mode": self.rerank_mode,
                "rerank_candidates": self.rerank_candidates,
                "length_penalty_mode": self.length_penalty_mode,
                "pack_format": self.pack_format,
                "compile_cache_entries": self.compile_cache_entries,
                "trigger": self.trigger,
                "pressure_ratio": self.pressure_ratio,
                "token_estimator": self.token_estimator_mode,
                "gen_headroom_ratio": self.gen_headroom_ratio,
                "dynamic_tail": self.dynamic_tail,
                "spillover_chars": self.spillover_chars,
                "exclude_tail": self.exclude_tail,
                "bloat_gate": self.bloat_gate,
                "adaptive_budget": self.adaptive_budget,
                "reader_profile": self.reader_profile,
                "transparent_bypass": self.transparent_bypass,
                "sticky_epoch": self.sticky_epoch,
                "working_state_slots": self.working_state_slots,
            },
        }
        return out_msgs, info

    def _refusal_info(self, exc: ContextRefusal, raw_messages: Any) -> dict[str, Any]:
        msg_list = raw_messages if isinstance(raw_messages, list) else []
        info: dict[str, Any] = {
            "mode": self.mode,
            "trigger": self.trigger,
            "binary": self.binary,
            "owner_id": self.owner_id,
            "withdrawal_epoch": self.checkpoint_epoch,
            "projection_id": self.current_projection_id,
            "bypassed": False,
            "compacted": False,
            "thaladex_invoked": False,
            "thaladex_ingest_ms": 0.0,
            "thaladex_compile_ms": 0.0,
            "spillovers": 0,
            "ingest_attempted": 0,
            "chars_in": 0,
            "chars_out": 0,
            "msg_count_in": len(msg_list),
            "msg_count_out": len(msg_list),
            "ctx_size": self.ctx_size,
            "selected_source_ids": [],
            "omitted_source_ids": [],
            "refusal": str(exc),
            "engagement": "refused",
            "delivery_origin": "refused",
        }
        if isinstance(exc, WithdrawalReplayError):
            info["withdrawal_replay_error"] = str(exc.cause)
        if isinstance(exc, OversizedToolArchiveError):
            info["required_chars"] = exc.required_chars
            info["configured_max_tool_archive_chars"] = exc.configured_max_tool_archive_chars
        return info

    def _reader_conflict_refusal_info(
        self,
        exc: ReaderStateConflictError,
        raw_messages: Any,
    ) -> dict[str, Any]:
        info = self._refusal_info(ContextRefusal(exc.code), raw_messages)
        info["refusal"] = exc.code
        info["refusal_message"] = exc.message
        info["refusal_details"] = dict(exc.details)
        info["engagement"] = "refused"
        info["delivery_origin"] = "refused"
        info["resolved_reader_state"] = None
        return info

    def process_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        session_id: str | None = None,
        request: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if self.mode != "thaladex":
            if request is not None:
                try:
                    self.resolve_request_reader_state(request)
                except ReaderStateConflictError as exc:
                    return messages, self._reader_conflict_refusal_info(exc, messages)
            size = sum(len(msg_text(m)) for m in messages) if isinstance(messages, list) else 0
            return messages, {
                "mode": self.mode,
                "compacted": False,
                "thaladex_invoked": False,
                "thaladex_ingest_ms": 0.0,
                "thaladex_compile_ms": 0.0,
                "bloat_turn": False,
                "spillovers": 0,
                "epoch_reused": False,
                "freshness_supplement": False,
                "bypassed": False,
                "bypassed_turns": self.bypassed_turns,
                "chars_in": size,
                "chars_out": size,
                "msg_count_in": len(messages) if isinstance(messages, list) else 0,
                "msg_count_out": len(messages) if isinstance(messages, list) else 0,
            }

        with self.lock:
            try:
                reader_state = self.resolve_request_reader_state(request)
            except ReaderStateConflictError as exc:
                return messages, self._reader_conflict_refusal_info(exc, messages)

            try:
                prev_sid = getattr(self, "_active_request_session_id", None)
                self._active_request_session_id = session_id
                try:
                    view = self._permit_history_locked(
                        messages,
                        request=request,
                    )
                finally:
                    self._active_request_session_id = prev_sid
            except ContextRefusal as exc:
                return messages, self._refusal_info(exc, messages)

            if self.trigger == "exact":
                perm_msgs = list(view.allowed_messages)
                size = sum(len(msg_text(m)) for m in perm_msgs)
                info = dict(
                    mode=self.mode,
                    trigger=self.trigger,
                    owner_id=view.owner_id,
                    withdrawal_epoch=self.checkpoint_epoch,
                    projection_id=view.projection_id,
                    bypassed=False,
                    compacted=False,
                    thaladex_invoked=False,
                    thaladex_ingest_ms=0.0,
                    thaladex_compile_ms=0.0,
                    spillovers=0,
                    ingest_attempted=0,
                    chars_in=size,
                    chars_out=size,
                    msg_count_in=len(perm_msgs),
                    msg_count_out=len(perm_msgs),
                    ctx_size=self.ctx_size,
                )
                payload = {**(request or {}), "messages": messages}
                _apply_thinking_to_payload(payload, reader_state)
                try:
                    return (
                        plan_exact(
                            self,
                            payload,
                            session_id,
                            info,
                            permitted_view=view,
                            reader_state=reader_state,
                        ),
                        info,
                    )
                except ContextRefusal as exc:
                    info.setdefault("selected_source_ids", [])
                    info.setdefault("omitted_source_ids", [])
                    info.update(refusal=str(exc), engagement="refused", delivery_origin="refused")
                    if isinstance(exc, WithdrawalReplayError):
                        info["withdrawal_replay_error"] = str(exc.cause)
                    if isinstance(exc, OversizedToolArchiveError):
                        info["required_chars"] = exc.required_chars
                        info["configured_max_tool_archive_chars"] = exc.configured_max_tool_archive_chars
                    return messages, info

            work_request = dict(request) if isinstance(request, dict) else None
            if work_request is not None:
                _apply_thinking_to_payload(work_request, reader_state)
            try:
                return self._run_non_exact_permitted_locked(
                    view,
                    messages,
                    session_id,
                    request_payload=work_request,
                    reader_state=reader_state,
                )
            except ContextRefusal as exc:
                return messages, self._refusal_info(exc, messages)

    def prepare_http_request(
        self,
        raw_body: bytes,
        payload: dict[str, Any],
        session_id: str | None,
    ) -> tuple[bytes | None, dict[str, Any], SendTicket | None]:
        with self.lock:
            raw_msgs = payload.get("messages")
            try:
                reader_state = self.resolve_request_reader_state(payload)
            except ReaderStateConflictError as exc:
                return None, self._reader_conflict_refusal_info(exc, raw_msgs), None

            try:
                prev_sid = getattr(self, "_active_request_session_id", None)
                self._active_request_session_id = session_id
                try:
                    view = self._permit_history_locked(
                        raw_msgs,
                        request=payload,
                    )
                finally:
                    self._active_request_session_id = prev_sid
            except ContextRefusal as exc:
                return None, self._refusal_info(exc, raw_msgs), None
            if self.trigger == "exact":
                perm_msgs = list(view.allowed_messages)
                size = sum(len(msg_text(m)) for m in perm_msgs)
                info = dict(
                    mode=self.mode,
                    trigger=self.trigger,
                    owner_id=view.owner_id,
                    withdrawal_epoch=self.checkpoint_epoch,
                    projection_id=view.projection_id,
                    bypassed=False,
                    compacted=False,
                    thaladex_invoked=False,
                    thaladex_ingest_ms=0.0,
                    thaladex_compile_ms=0.0,
                    spillovers=0,
                    ingest_attempted=0,
                    chars_in=size,
                    chars_out=size,
                    msg_count_in=len(perm_msgs),
                    msg_count_out=len(perm_msgs),
                    ctx_size=self.ctx_size,
                )
                work_payload = dict(payload)
                work_payload["messages"] = raw_msgs
                _apply_thinking_to_payload(work_payload, reader_state)
                try:
                    new_msgs = plan_exact(
                        self,
                        work_payload,
                        session_id,
                        info,
                        permitted_view=view,
                        reader_state=reader_state,
                    )
                except ContextRefusal as exc:
                    info.setdefault("selected_source_ids", [])
                    info.setdefault("omitted_source_ids", [])
                    info.update(refusal=str(exc), engagement="refused", delivery_origin="refused")
                    if isinstance(exc, WithdrawalReplayError):
                        info["withdrawal_replay_error"] = str(exc.cause)
                    if isinstance(exc, OversizedToolArchiveError):
                        info["required_chars"] = exc.required_chars
                        info["configured_max_tool_archive_chars"] = exc.configured_max_tool_archive_chars
                    return None, info, None
            else:
                work_payload = dict(payload)
                _apply_thinking_to_payload(work_payload, reader_state)
                try:
                    new_msgs, info = self._run_non_exact_permitted_locked(
                        view,
                        raw_msgs,
                        session_id,
                        request_payload=work_payload,
                        reader_state=reader_state,
                    )
                except ContextRefusal as exc:
                    return None, self._refusal_info(exc, raw_msgs), None
                if info.get("refusal") or info.get("ingest_blocked"):
                    return None, info, None

            mutated = view.had_omissions or (new_msgs is not raw_msgs)
            out_payload = view.rebuild_payload(payload, override_messages=list(new_msgs))

            if self.clamp_max_tokens and self.ctx_size > 0 and info.get("trigger") != "exact":
                budget = evaluate_reply_token_budget(new_msgs, self.ctx_size)
                if (
                    budget["below_min_reply"]
                    and info.get("compacted")
                    and len(new_msgs) >= 3
                    and "Thaladex Compiled" in str(new_msgs[2].get("content", ""))
                ):
                    new_msgs = [new_msgs[0]] + new_msgs[3:]
                    checked_groups(new_msgs, view.static_count)
                    out_payload["messages"] = new_msgs
                    mutated = True
                    info["memory_bridge_dropped_for_reply_space"] = True
                    budget = evaluate_reply_token_budget(new_msgs, self.ctx_size)
                info["reply_tokens_remaining"] = budget["remaining"]
                info["below_min_reply_tokens"] = budget["below_min_reply"]
                if budget["insufficient_space"]:
                    info["http_status"] = 400
                    info["failure_class"] = "context_overflow"
                    info["overflow_or_oom"] = True
                    info["insufficient_context_space_payload"] = {
                        "error": {
                            "message": "Insufficient context space for reply tokens",
                            "type": "insufficient_context_space",
                            "code": "insufficient_context_space",
                            "ctx_size": self.ctx_size,
                            "est_prompt_tokens": budget["est_prompt"],
                            "remaining_tokens": budget["remaining"],
                        }
                    }
                    return None, info, None
                if clamp_request_max_tokens(out_payload, new_msgs, self.ctx_size):
                    mutated = True

            if _apply_thinking_to_payload(out_payload, reader_state):
                mutated = True

            if out_payload.get("stream"):
                so = out_payload.get("stream_options")
                if not isinstance(so, dict):
                    so = {}
                if not so.get("include_usage"):
                    so["include_usage"] = True
                    out_payload["stream_options"] = so
                    mutated = True

            checked_groups(list(out_payload.get("messages") or []), view.static_count)

            if not mutated and view.bypass_byte_identical_eligible(payload):
                mod_body = raw_body
            else:
                mod_body = json.dumps(out_payload).encode("utf-8")

            ticket = SendTicket(
                ticket_id=secrets.token_hex(12),
                owner_id=self.owner_id,
                epoch=self.checkpoint_epoch,
                projection_id=self.current_projection_id,
                body_digest=hashlib.sha256(mod_body).hexdigest(),
            )
            self._active_tickets[ticket.ticket_id] = ticket
            info["owner_id"] = view.owner_id
            info["withdrawal_epoch"] = self.checkpoint_epoch
            info["projection_id"] = self.current_projection_id
            info["outgoing_body_sha256"] = ticket.body_digest
            return mod_body, info, ticket

    def shutdown(self) -> None:
        with self.lock:
            if self.td is not None:
                self.td.close()
                self.td = None
            self._active_tickets.clear()
            self._clear_exact_item_token_cache_locked()
            self._release_withdrawal_lock_locked()


MAX_HTTP_BODY_BYTES = 64 * 1024 * 1024


def _is_loopback_host(host_header: str) -> bool:
    raw = host_header.strip()
    if not raw or any(ch.isspace() for ch in raw):
        return False
    if raw.startswith("["):
        end = raw.find("]")
        if end < 0:
            return False
        host = raw[1:end].lower()
        rest = raw[end + 1 :]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                return False
            port = int(rest[1:])
            if not (1 <= port <= 65535):
                return False
        return host == "::1"
    if raw.count(":") > 1:
        return False
    if ":" in raw:
        host, port_s = raw.split(":", 1)
        if not port_s.isdigit():
            return False
        port = int(port_s)
        if not (1 <= port <= 65535):
            return False
    else:
        host = raw
    return host.lower() in ("127.0.0.1", "localhost")


def make_handler(state: ProxyState, up_host: str, up_port: int):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _forward(
            self,
            method: str,
            path: str,
            body: bytes | None,
            req_headers: dict[str, str],
            capture: bool = False,
            ticket: SendTicket | None = None,
        ) -> tuple[int, bool, bytes, float, float]:
            fwd_headers: dict[str, str] = {}
            for k, v in req_headers.items():
                lk = k.lower()
                if lk in ("host", "content-length", "connection", "transfer-encoding"):
                    continue
                if getattr(state, "auth_token", None) is not None and lk == "authorization":
                    continue
                fwd_headers[k] = v
            if body is not None:
                fwd_headers["Content-Length"] = str(len(body))

            conn: http.client.HTTPConnection | None = None
            t_req = time.perf_counter()
            first_byte_ms = 0.0
            status = 0
            is_sse = False
            captured = bytearray()
            try:
                if ticket is not None:
                    body_digest = hashlib.sha256(body).hexdigest() if body is not None else ""
                    state.lock.acquire()
                    try:
                        valid = (
                            ticket.ticket_id in state._active_tickets
                            and ticket.owner_id == state.owner_id
                            and ticket.epoch == state.checkpoint_epoch
                            and ticket.projection_id == state.current_projection_id
                            and body is not None
                            and body_digest == ticket.body_digest
                            and not state._pending_keys
                            and not state._pending_withdrawal_replay
                        )
                        if not valid:
                            return 503, False, b"PROJECTION_INVALIDATED_BY_WITHDRAWAL", 0.0, 0.0
                        state._active_tickets.pop(ticket.ticket_id, None)
                        conn = http.client.HTTPConnection(up_host, up_port, timeout=600)
                        conn.request(method, path, body=body, headers=fwd_headers)
                    finally:
                        state.lock.release()
                else:
                    conn = http.client.HTTPConnection(up_host, up_port, timeout=600)
                    conn.request(method, path, body=body, headers=fwd_headers)

                resp = conn.getresponse()
                status = resp.status
                is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
                self.send_response(resp.status, resp.reason)
                if is_sse:
                    for k, v in resp.getheaders():
                        if k.lower() in ("transfer-encoding", "connection", "content-length"):
                            continue
                        self.send_header(k, v)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        if first_byte_ms == 0.0:
                            first_byte_ms = (time.perf_counter() - t_req) * 1000.0
                        if capture:
                            captured.extend(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    first_byte_ms = (time.perf_counter() - t_req) * 1000.0
                    if capture:
                        captured.extend(data)
                    for k, v in resp.getheaders():
                        if k.lower() in ("transfer-encoding", "connection", "content-length"):
                            continue
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(data)
                    self.wfile.flush()
            finally:
                if conn is not None:
                    conn.close()
            total_ms = (time.perf_counter() - t_req) * 1000.0
            return status, is_sse, bytes(captured), first_byte_ms, total_ms

        def _send_json_error(self, status: int, reason_text: str, payload_obj: dict[str, Any]) -> None:
            err_body = json.dumps(payload_obj).encode("utf-8")
            self.send_response(status, reason_text)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(err_body)
            self.wfile.flush()

        def _validate_request_security(self) -> bool:
            hosts = self.headers.get_all("Host", [])
            if len(hosts) > 1 or any(not _is_loopback_host(host) for host in hosts):
                self._send_json_error(
                    403,
                    "Forbidden",
                    {"error": {"message": "Non-loopback Host header rejected", "code": "forbidden_host", "type": "forbidden"}},
                )
                return False
            if self.headers.get_all("Origin", []):
                self._send_json_error(
                    403,
                    "Forbidden",
                    {"error": {"message": "Cross-origin browser requests are not allowed", "code": "forbidden_origin", "type": "forbidden"}},
                )
                return False
            fetch_sites = self.headers.get_all("Sec-Fetch-Site", [])
            if any(value.strip().lower() not in ("", "none") for value in fetch_sites):
                self._send_json_error(
                    403,
                    "Forbidden",
                    {"error": {"message": "Browser fetch request rejected", "code": "forbidden_fetch_site", "type": "forbidden"}},
                )
                return False
            auth_tok = getattr(state, "auth_token", None)
            if auth_tok is not None:
                auth_headers = self.headers.get_all("Authorization", [])
                auth_hdr = auth_headers[0] if len(auth_headers) == 1 else ""
                if not auth_hdr.startswith("Bearer ") or not hmac.compare_digest(
                    auth_hdr[7:].strip(), auth_tok
                ):
                    self._send_json_error(
                        401,
                        "Unauthorized",
                        {"error": {"message": "Valid bearer token required", "code": "unauthorized", "type": "auth_error"}},
                    )
                    return False
            return True

        def _reject_method(self) -> None:
            if not self._validate_request_security():
                return
            self._send_json_error(
                405,
                "Method Not Allowed",
                {"error": {"message": "Method not allowed", "code": "method_not_allowed", "type": "invalid_request_error"}},
            )

        def do_OPTIONS(self) -> None:
            self._reject_method()

        def do_PUT(self) -> None:
            self._reject_method()

        def do_DELETE(self) -> None:
            self._reject_method()

        def do_GET(self) -> None:
            if not self._validate_request_security():
                return
            self._forward("GET", self.path, None, dict(self.headers), capture=False)

        def do_POST(self) -> None:
            if not self._validate_request_security():
                return
            if self.headers.get_all("Transfer-Encoding", []):
                self._send_json_error(
                    400,
                    "Bad Request",
                    {"error": {"message": "Transfer-Encoding is not supported", "code": "unsupported_transfer_encoding", "type": "invalid_request_error"}},
                )
                return
            content_lengths = self.headers.get_all("Content-Length", [])
            content_types = self.headers.get_all("Content-Type", [])
            if len(content_lengths) > 1 or len(content_types) > 1:
                self._send_json_error(400, "Bad Request", {"error": {"message": "Duplicate framing header", "code": "duplicate_header", "type": "invalid_request_error"}})
                return
            raw_clen = content_lengths[0] if content_lengths else None
            if raw_clen is None or raw_clen.strip() == "":
                clen = 0
            else:
                try:
                    clen = int(raw_clen.strip())
                except ValueError:
                    self._send_json_error(
                        400,
                        "Bad Request",
                        {"error": {"message": "Invalid Content-Length header", "code": "invalid_content_length", "type": "invalid_request_error"}},
                    )
                    return
            if clen < 0:
                self._send_json_error(
                    400,
                    "Bad Request",
                    {"error": {"message": "Negative Content-Length header", "code": "invalid_content_length", "type": "invalid_request_error"}},
                )
                return
            if clen > MAX_HTTP_BODY_BYTES:
                self._send_json_error(
                    413,
                    "Payload Too Large",
                    {"error": {"message": "Request body exceeds maximum allowed size", "code": "payload_too_large", "type": "invalid_request_error"}},
                )
                return
            raw_ct = self.headers.get("Content-Type")
            if clen > 0 or (raw_ct is not None and raw_ct.strip() != ""):
                ctype = (raw_ct or "").split(";", 1)[0].strip().lower()
                if not (ctype == "application/json" or ctype.endswith("+json")):
                    self._send_json_error(
                        415,
                        "Unsupported Media Type",
                        {"error": {"message": "Content-Type must be application/json", "code": "unsupported_media_type", "type": "invalid_request_error"}},
                    )
                    return
            raw_body = self.rfile.read(clen) if clen > 0 else b""
            path_norm = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"

            if path_norm == "/v1/chat/completions" and raw_body:
                try:
                    payload = json.loads(raw_body.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
                    if not isinstance(payload, dict):
                        raise ValueError("JSON body must be an object")
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    self._send_json_error(
                        400,
                        "Bad Request",
                        {"error": {"message": "Invalid JSON request body", "code": "invalid_json", "type": "invalid_request_error"}},
                    )
                    return
            else:
                payload = None

            if state.mode == "thaladex":
                if path_norm != "/v1/chat/completions":
                    self._send_json_error(
                        400,
                        "Bad Request",
                        {"error": {"message": "Unsupported inference route", "code": "unsupported_inference_route", "type": "invalid_request_error"}},
                    )
                    return
                t_e2e_start = time.perf_counter()
                if payload is None:
                    self._send_json_error(
                        400,
                        "Bad Request",
                        {"error": {"message": "Invalid JSON request body", "code": "invalid_json", "type": "invalid_request_error"}},
                    )
                    return

                req_session_id = _extract_session_id(payload, dict(self.headers))
                mod_body, info, ticket = state.prepare_http_request(raw_body, payload, req_session_id)
                if info.get("refusal"):
                    code = info["refusal"]
                    status = 503 if code in (
                        "withdrawal_replay_failed",
                        "projection_invalidated_by_withdrawal",
                        "ephemeral_withdrawal_not_durable",
                        "template_or_tokenizer_unavailable",
                        "unacknowledged_history_cannot_be_discarded",
                        "oversized_tool_output_exceeds_archive_ceiling",
                        "no_compiled_evidence",
                        "uncertain_occurrence_cannot_withdraw",
                    ) else 400
                    err_payload: dict[str, Any] = {
                        "message": info.get("refusal_message") or code,
                        "code": code,
                        "type": "context_refusal",
                    }
                    if "refusal_details" in info:
                        err_payload["details"] = info["refusal_details"]
                    if code == "oversized_tool_output_exceeds_archive_ceiling":
                        if "required_chars" in info:
                            err_payload["required_chars"] = info["required_chars"]
                        if "configured_max_tool_archive_chars" in info:
                            err_payload["configured_max_tool_archive_chars"] = info[
                                "configured_max_tool_archive_chars"
                            ]
                    self._send_json_error(
                        status,
                        "Service Unavailable" if status == 503 else "Bad Request",
                        {"error": err_payload},
                    )
                    state.append_log({**info, "http_status": status, "ts": time.time()})
                    return
                if info.get("ingest_blocked"):
                    self._send_json_error(
                        503,
                        "Service Unavailable",
                        {
                            "error": {
                                "message": "Unacknowledged conversation history cannot be safely discarded",
                                "type": "ingest_unacknowledged",
                                "code": info.get("ingest_error") or "unacknowledged_history_cannot_be_discarded",
                            }
                        },
                    )
                    info["http_status"] = 503
                    info["failure_class"] = "harness_incompatibility"
                    info["ts"] = time.time()
                    state.append_log(info)
                    return
                if info.get("insufficient_context_space_payload"):
                    self._send_json_error(400, "Bad Request", info["insufficient_context_space_payload"])
                    info["ts"] = time.time()
                    state.append_log(info)
                    return

                proxy_overhead_ms = (time.perf_counter() - t_e2e_start) * 1000.0
                status, is_sse, captured, fb_ms, total_ms = self._forward(
                    "POST", self.path, mod_body, dict(self.headers), capture=True, ticket=ticket
                )
                if status == 503 and captured == b"PROJECTION_INVALIDATED_BY_WITHDRAWAL":
                    code = "projection_invalidated_by_withdrawal"
                    self._send_json_error(
                        503,
                        "Service Unavailable",
                        {"error": {"message": code, "code": code, "type": "context_refusal"}},
                    )
                    info.update(refusal=code, http_status=503, engagement="refused", delivery_origin="refused", ts=time.time())
                    state.append_log(info)
                    return

                rm = extract_metrics_from_response(captured, is_sse)
                if status == 200 and rm["prompt_tokens"] > 0:
                    state.observe_upstream_usage(int(info.get("chars_out") or 0), int(rm["prompt_tokens"]))
                info.update(rm)
                info["http_status"] = status
                info["client_first_byte_ms"] = round(fb_ms, 1)
                gpu_prompt_ms = rm["prompt_ms"] if rm["prompt_ms"] > 0 else fb_ms
                info["gpu_prompt_ms"] = round(rm["prompt_ms"], 1)
                info["ttft_ms"] = round(gpu_prompt_ms, 1)
                info["proxy_overhead_ms"] = round(proxy_overhead_ms, 1)
                info["e2e_ttft_ms"] = round(proxy_overhead_ms + fb_ms, 1)
                info["upstream_ms"] = round(total_ms, 1)
                info["ctx_util_pct"] = round((rm["prompt_tokens"] / max(1, state.ctx_size)) * 100.0, 2)
                failure_class = classify_failure(
                    status, rm.get("finish_reason"), rm.get("error_text"), int(rm["prompt_tokens"]), state.ctx_size
                )
                info["failure_class"] = failure_class
                info["overflow_or_oom"] = failure_class in ("context_overflow", "gpu_oom")
                info["ts"] = time.time()
                state.append_log(info)
            elif path_norm == "/v1/chat/completions" and payload is not None:
                t_e2e_start = time.perf_counter()
                msgs = payload.get("messages", [])
                try:
                    passthru_rs = state.resolve_request_reader_state(payload)
                except ReaderStateConflictError as exc:
                    refusal_info = state._reader_conflict_refusal_info(exc, msgs)
                    err_payload = {
                        "message": refusal_info.get("refusal_message") or exc.code,
                        "code": exc.code,
                        "type": "context_refusal",
                        "details": refusal_info.get("refusal_details") or {},
                    }
                    self._send_json_error(400, "Bad Request", {"error": err_payload})
                    state.append_log({**refusal_info, "http_status": 400, "ts": time.time()})
                    return
                req_session_id = _extract_session_id(payload, dict(self.headers))
                new_msgs, info = state.process_messages(msgs, session_id=req_session_id, request=payload)
                proxy_overhead_ms = (time.perf_counter() - t_e2e_start) * 1000.0
                mutated = new_msgs is not msgs
                if mutated:
                    payload["messages"] = new_msgs
                if state.clamp_max_tokens and state.ctx_size > 0 and info.get("trigger") != "exact":
                    budget = evaluate_reply_token_budget(new_msgs, state.ctx_size)
                    info["reply_tokens_remaining"] = budget["remaining"]
                    info["below_min_reply_tokens"] = budget["below_min_reply"]
                    if budget["insufficient_space"]:
                        self._send_json_error(
                            400,
                            "Bad Request",
                            {
                                "error": {
                                    "message": "Insufficient context space for reply tokens",
                                    "type": "insufficient_context_space",
                                    "code": "insufficient_context_space",
                                    "ctx_size": state.ctx_size,
                                    "est_prompt_tokens": budget["est_prompt"],
                                    "remaining_tokens": budget["remaining"],
                                }
                            },
                        )
                        info["http_status"] = 400
                        info["failure_class"] = "context_overflow"
                        info["overflow_or_oom"] = True
                        info["ts"] = time.time()
                        state.append_log(info)
                        return
                    if clamp_request_max_tokens(payload, new_msgs, state.ctx_size):
                        mutated = True
                if _apply_thinking_to_payload(payload, passthru_rs):
                    mutated = True
                mod_body = json.dumps(payload).encode("utf-8") if mutated else raw_body
                status, is_sse, captured, fb_ms, total_ms = self._forward(
                    "POST", self.path, mod_body, dict(self.headers), capture=True
                )
                rm = extract_metrics_from_response(captured, is_sse)
                if status == 200 and rm["prompt_tokens"] > 0:
                    state.observe_upstream_usage(int(info.get("chars_out") or 0), int(rm["prompt_tokens"]))
                info.update(rm)
                info["http_status"] = status
                info["client_first_byte_ms"] = round(fb_ms, 1)
                gpu_prompt_ms = rm["prompt_ms"] if rm["prompt_ms"] > 0 else fb_ms
                info["gpu_prompt_ms"] = round(rm["prompt_ms"], 1)
                info["ttft_ms"] = round(gpu_prompt_ms, 1)
                info["proxy_overhead_ms"] = round(proxy_overhead_ms, 1)
                info["e2e_ttft_ms"] = round(proxy_overhead_ms + fb_ms, 1)
                info["upstream_ms"] = round(total_ms, 1)
                info["ctx_util_pct"] = round((rm["prompt_tokens"] / max(1, state.ctx_size)) * 100.0, 2)
                failure_class = classify_failure(
                    status, rm.get("finish_reason"), rm.get("error_text"), int(rm["prompt_tokens"]), state.ctx_size
                )
                info["failure_class"] = failure_class
                info["overflow_or_oom"] = failure_class in ("context_overflow", "gpu_oom")
                info["ts"] = time.time()
                state.append_log(info)
            else:
                self._forward("POST", self.path, raw_body, dict(self.headers), capture=False)

    return Handler


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Thaladex v0.5 transparent OpenAI proxy (v3) with configurable binary, telemetry, and isolated Wave 2 ablation toggles."
    )
    ap.add_argument("--mode", choices=["thaladex", "passthrough"], default="thaladex")
    ap.add_argument(
        "--binary",
        default=None,
        help="Path to thaladex-memory binary (required when --mode thaladex; no hardcoded system binary).",
    )
    ap.add_argument("--listen-port", type=int, default=18083)
    ap.add_argument("--upstream-port", type=int, default=18082)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--log-path", required=True)

    # Core v2 defaults
    ap.add_argument("--tail-msgs", type=int, default=DEFAULT_TAIL_MSGS)
    ap.add_argument("--compile-budget", type=int, default=DEFAULT_COMPILE_BUDGET)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--max-ingest-chars", type=int, default=DEFAULT_MAX_INGEST_CHARS)
    ap.add_argument("--max-tool-archive-chars", type=int, default=None)
    ap.add_argument("--query-max-chars", type=int, default=DEFAULT_QUERY_MAX_CHARS)
    ap.add_argument("--embed-endpoint", default=DEFAULT_EMBED_ENDPOINT)
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--embed-api-key-env", default=None, help="Env var name holding bearer token for --embed-endpoint.")
    ap.add_argument("--rerank-endpoint", default=DEFAULT_RERANK_ENDPOINT)
    ap.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    ap.add_argument("--no-rerank", action="store_true", help="Disable Stage-2 reranking (default: enabled, matching v2).")
    ap.add_argument("--no-expand-neighbors", action="store_true", help="Disable neighbor expansion (default: enabled, matching v2).")

    # Wave 2 per-ablation toggles (all default to exact v2 behavior)
    ap.add_argument("--trigger", choices=["turn", "pressure", "exact"], default="turn", help="Use exact with a llama.cpp /apply-template and /tokenize server.")
    ap.add_argument("--pressure-ratio", type=float, default=DEFAULT_PRESSURE_RATIO, help="A1a prompt pressure trigger ratio.")
    ap.add_argument("--token-estimator", choices=["heuristic", "tokenize", "ema"], default="heuristic", help="A1b prompt token estimator.")
    ap.add_argument("--gen-headroom-ratio", type=float, default=DEFAULT_GEN_HEADROOM_RATIO, help="A1b generation headroom ratio.")
    ap.add_argument("--dynamic-tail", action="store_true", help="A1c shrink active tail dynamically and spill oversized tool outputs.")
    ap.add_argument("--spillover-chars", type=int, default=DEFAULT_SPILLOVER_CHARS, help="A1c spillover char threshold for tail tool/user outputs.")
    ap.add_argument(
        "--exclude-tail",
        "--exclude-active-tail",
        dest="exclude_tail",
        action="store_true",
        help="A2a pass active-tail texts to Thaladex CompileRequest.exclude_texts.",
    )
    ap.add_argument("--bloat-gate", choices=["none", "strict_115", "capacity_aware"], default="none", help="A2b anti-bloat gate mode.")
    ap.add_argument("--adaptive-budget", action="store_true", help="A2c scale compile token budget to available slack (300..1600).")
    ap.add_argument("--reader-profile", choices=["standard", "small", "thinking", "auto"], default="standard", help="A2c Thaladex reader profile.")
    ap.add_argument("--reader-model", default=None, help="Explicit reader model alias for auto profile resolution.")
    ap.add_argument("--thinking", choices=["on", "off", "unknown"], default=None, help="Explicit three-valued thinking state (on | off | unknown).")
    ap.add_argument("--min-score-ratio", type=float, default=None, help="Explicit compiler min_score_ratio override (e.g. 0.0).")
    ap.add_argument("--transparent-bypass", action="store_true", help="A2c skip compaction when full chat + headroom fits ctx_size.")
    ap.add_argument("--clamp-max-tokens", action="store_true", help="Clamp max_tokens/max_completion_tokens to fit ctx_size for strict OpenAI servers.")
    ap.add_argument("--sticky-epoch", choices=["off", "pure", "freshness_guarded"], default="off", help="A3a/A3b frozen prefix epoch mode.")
    ap.add_argument("--working-state-slots", action="store_true", help="A4 pin deterministic 0-LLM working-state memory_blocks (<=500 tok).")
    ap.add_argument("--compile-cache-entries", type=int, default=0, help="A5a Thaladex store_gen compile LRU cache entries (0=disabled).")
    ap.add_argument("--rerank-mode", choices=["off", "rust_heuristic", "external", "combined"], default=None, help="A5b/A7a Stage-2 rerank mode.")
    ap.add_argument("--rerank-candidates", type=int, default=None, help="A5b Stage-2 rerank candidate cap.")
    ap.add_argument("--length-penalty-mode", choices=["current_v04", "legacy_v032", "intent_gated"], default=None, help="A6 length penalty mode.")
    ap.add_argument("--pack-format", choices=["compact", "markdown"], default=None, help="A6 context pack format.")
    ap.add_argument("--withdrawal-state", default=None, help="Path to durable owner withdrawal checkpoint file outside td.tmp.")
    ap.add_argument("--init-withdrawal-state", action="store_true", help="Exclusively initialize a new checkpoint file at --withdrawal-state.")
    ap.add_argument("--withdrawal-owner", default=None, help="Expected opaque withdrawal owner_id to validate on load or bind on init.")
    ap.add_argument("--expected-withdrawal-epoch", type=int, default=None, help="Independently retained epoch for anti-rollback restore validation.")
    ap.add_argument("--expected-withdrawal-digest", default=None, help="Independently retained canonical checkpoint SHA-256 digest.")
    ap.add_argument("--auth-token", default=os.environ.get("THALADEX_PROXY_AUTH_TOKEN") or None, help="Optional bearer token required on incoming proxy HTTP requests.")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.mode == "thaladex":
        if not args.binary:
            ap.error("--binary is required when --mode thaladex")
        if not Path(args.binary).is_file():
            ap.error(f"--binary path does not exist: {args.binary}")
    if args.init_withdrawal_state and not args.withdrawal_state:
        ap.error("--init-withdrawal-state requires --withdrawal-state")

    log_path = Path(args.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rerank_mode = "off" if args.no_rerank and args.rerank_mode is None else args.rerank_mode
    state = ProxyState(
        mode=args.mode,
        ctx_size=args.ctx_size,
        disable_thinking=args.disable_thinking,
        clamp_max_tokens=args.clamp_max_tokens,
        log_path=log_path,
        binary=args.binary,
        tail_msgs=args.tail_msgs,
        compile_budget=args.compile_budget,
        chunk_size=args.chunk_size,
        max_ingest_chars=args.max_ingest_chars,
        max_tool_archive_chars=args.max_tool_archive_chars,
        query_max_chars=args.query_max_chars,
        embed_endpoint=args.embed_endpoint,
        embed_model=args.embed_model,
        embed_api_key_env=args.embed_api_key_env,
        rerank_endpoint=None if args.no_rerank else args.rerank_endpoint,
        rerank_model=None if args.no_rerank else args.rerank_model,
        rerank_mode=rerank_mode,
        rerank_candidates=args.rerank_candidates,
        length_penalty_mode=args.length_penalty_mode,
        pack_format=args.pack_format,
        compile_cache_entries=args.compile_cache_entries,
        expand_neighbors=not args.no_expand_neighbors,
        trigger=args.trigger,
        pressure_ratio=args.pressure_ratio,
        token_estimator=args.token_estimator,
        gen_headroom_ratio=args.gen_headroom_ratio,
        dynamic_tail=args.dynamic_tail,
        spillover_chars=args.spillover_chars,
        exclude_tail=args.exclude_tail,
        bloat_gate=args.bloat_gate,
        adaptive_budget=args.adaptive_budget,
        reader_profile=args.reader_profile,
        reader_model=args.reader_model,
        thinking=args.thinking,
        min_score_ratio=args.min_score_ratio,
        transparent_bypass=args.transparent_bypass,
        sticky_epoch=args.sticky_epoch,
        working_state_slots=args.working_state_slots,
        upstream_host="127.0.0.1",
        upstream_port=args.upstream_port,
        withdrawal_state_path=args.withdrawal_state,
        init_withdrawal_state=args.init_withdrawal_state,
        withdrawal_owner=args.withdrawal_owner,
        expected_withdrawal_epoch=args.expected_withdrawal_epoch,
        expected_withdrawal_digest=args.expected_withdrawal_digest,
        auth_token=args.auth_token,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.listen_port), make_handler(state, "127.0.0.1", args.upstream_port))
    server.daemon_threads = True

    def handle_sig(signum: int, frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)
    print(
        f"PROXY_V3_LISTENING mode={args.mode} binary={args.binary} "
        f"127.0.0.1:{args.listen_port} -> 127.0.0.1:{args.upstream_port} ctx={args.ctx_size} "
        f"trigger={args.trigger} est={args.token_estimator} epoch={args.sticky_epoch}",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        state.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
