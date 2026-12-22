"""Shared three-valued reader execution state resolution for Thaladex context-proxy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import re
from typing import Any

DEFAULT_READER_PROFILE = "standard"
DEFAULT_MIN_SCORE_RATIO = 0.0
THINKING_MIN_SCORE_RATIO = 0.28
SMALL_MIN_SCORE_RATIO = 0.25

VALID_EFFECTIVE_THINKING = ("on", "off", "unknown")
VALID_READER_PROFILES = ("standard", "thinking", "small", "auto")
_SMALL_SIZE_TOKENS = frozenset({"3b", "4b", "7b", "8b", "9b", "12b", "14b"})
_NEGATION_TOKENS = frozenset({"non", "no", "without", "disable", "disabled"})
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class ReaderStateConflictError(ValueError):
    """Fail-closed error raised on contradictory or invalid reader controls."""

    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = str(code)
        self.message = str(message)
        self.details = dict(details) if details is not None else {}
        super().__init__(self.message)


def alias_implies_thinking(model: str) -> bool:
    """Return True only for unambiguous positive thinking model aliases.

    Rejects negated forms such as `non-thinking`, `non_thinking`, `nothink`,
    `no-think`, and `instruct-no-think`.
    """
    lower = (model or "").strip().lower()
    if not lower:
        return False
    tokens = _TOKEN_RE.findall(lower)
    for idx, tok in enumerate(tokens):
        is_thinking_tok = tok.startswith("think") or tok in ("qwq", "r1", "o1", "o3")
        if not is_thinking_tok:
            continue
        if idx > 0 and tokens[idx - 1] in _NEGATION_TOKENS:
            continue
        return True
    return False


def alias_implies_small(model: str) -> bool:
    lower = (model or "").strip().lower()
    if not lower:
        return False
    tokens = _TOKEN_RE.findall(lower)
    return any(tok in _SMALL_SIZE_TOKENS for tok in tokens)


@dataclass(frozen=True)
class ExplicitOverrides:
    reader_profile: str | None = None
    thinking: str | None = None
    min_score_ratio: float | None = None
    max_tokens: int | None = None
    shared_reasoning_allowance: bool = False


@dataclass(frozen=True)
class ResolvedReaderState:
    final_model_alias: str
    effective_thinking: str
    resolved_profile: str
    min_score_ratio: float
    physical_context: int
    total_generation_allowance: int
    tool_and_template_overhead: int
    available_memory_budget: int
    explicit_overrides: ExplicitOverrides
    wire_model: str = ""
    reader_model_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def is_impossible_fit(self, min_viable_memory_budget: int = 64) -> bool:
        if self.physical_context <= 0:
            return False
        return (
            self.physical_context
            < self.total_generation_allowance
            + self.tool_and_template_overhead
            + min_viable_memory_budget
        )

    def with_measured_overhead(
        self,
        tool_and_template_overhead: int,
        *,
        default_generation_allowance: int | None = None,
    ) -> ResolvedReaderState:
        """Attach measured prompt/tool overhead without reinterpreting policy flags."""
        overhead = max(0, int(tool_and_template_overhead))
        if default_generation_allowance is not None and self.total_generation_allowance <= 0:
            total_gen = max(0, int(default_generation_allowance))
        else:
            total_gen = self.total_generation_allowance
        avail_mem = (
            max(0, self.physical_context - total_gen - overhead)
            if self.physical_context > 0
            else 0
        )
        return replace(
            self,
            total_generation_allowance=total_gen,
            tool_and_template_overhead=overhead,
            available_memory_budget=avail_mem,
        )


def _extract_payload_max_tokens(payload: dict[str, Any] | None) -> int | None:
    if not isinstance(payload, dict):
        return None
    vals: list[int] = []
    for key in ("max_tokens", "max_completion_tokens"):
        val = payload.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            vals.append(val)
    return max(vals) if vals else None


def _validate_min_score_ratio(raw: Any, source: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ReaderStateConflictError(
            "invalid_reader_control",
            f"invalid {source} min_score_ratio {raw!r}: expected finite number in [0.0, 1.0]",
            {"source": source, "min_score_ratio": repr(raw)},
        )
    val = float(raw)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ReaderStateConflictError(
            "invalid_reader_control",
            f"invalid {source} min_score_ratio {raw!r}: expected finite number in [0.0, 1.0]",
            {"source": source, "min_score_ratio": val if math.isfinite(val) else repr(raw)},
        )
    return val


def resolve_reader_state(
    *,
    reader_profile: str | None = None,
    reader_model: str | None = None,
    payload: dict[str, Any] | None = None,
    thinking: str | None = None,
    disable_thinking: bool = False,
    min_score_ratio: float | None = None,
    physical_context: int = 0,
    tool_and_template_overhead: int = 0,
    default_generation_allowance: int = 0,
    shared_reasoning_allowance: bool = True,
) -> ResolvedReaderState:
    """Resolve reader execution state ONCE per request for compilation and delivery."""
    if reader_model is None:
        reader_model_hint = ""
    elif isinstance(reader_model, str):
        reader_model_hint = reader_model.strip()
    else:
        raise ReaderStateConflictError(
            "invalid_reader_control",
            f"invalid reader_model {reader_model!r}: expected string or None",
            {"reader_model": repr(reader_model)},
        )

    wire_model = ""
    if isinstance(payload, dict):
        raw_req_model = payload.get("model")
        if isinstance(raw_req_model, str):
            wire_model = raw_req_model.strip()
    final_model_alias = wire_model

    if reader_profile is not None and not isinstance(reader_profile, str):
        raise ReaderStateConflictError(
            "invalid_reader_control",
            f"invalid reader_profile {reader_profile!r}: expected one of {VALID_READER_PROFILES}",
            {"reader_profile": repr(reader_profile)},
        )
    raw_profile = (reader_profile or "").strip().lower()
    explicit_profile = raw_profile if raw_profile else None
    profile_selector = raw_profile or DEFAULT_READER_PROFILE
    if profile_selector not in VALID_READER_PROFILES:
        raise ReaderStateConflictError(
            "invalid_reader_control",
            f"invalid reader_profile {profile_selector!r}: expected one of {VALID_READER_PROFILES}",
            {"reader_profile": profile_selector},
        )

    if thinking is not None:
        if isinstance(thinking, bool) or not isinstance(thinking, str):
            raise ReaderStateConflictError(
                "invalid_reader_control",
                f"invalid thinking {thinking!r}: expected one of {VALID_EFFECTIVE_THINKING}",
                {"thinking": repr(thinking)},
            )
        norm_thinking = thinking.strip().lower()
        if norm_thinking not in VALID_EFFECTIVE_THINKING:
            raise ReaderStateConflictError(
                "invalid_reader_control",
                f"invalid thinking {thinking!r}: expected one of {VALID_EFFECTIVE_THINKING}",
                {"thinking": norm_thinking},
            )
    else:
        norm_thinking = None

    if norm_thinking == "on" and disable_thinking:
        raise ReaderStateConflictError(
            "conflicting_thinking_setting",
            "Proxy thinking=on conflicts with legacy disable_thinking=True",
            {"proxy_thinking": norm_thinking, "disable_thinking": True},
        )

    if norm_thinking == "on":
        proxy_explicit: str | None = "on"
    elif norm_thinking == "off" or disable_thinking:
        proxy_explicit = "off"
    else:
        proxy_explicit = None

    req_ctk_thinking: str | None = None
    req_top_thinking: str | None = None
    req_top_unknown = False
    if isinstance(payload, dict):
        if "chat_template_kwargs" in payload and payload["chat_template_kwargs"] is not None:
            ctk = payload["chat_template_kwargs"]
            if not isinstance(ctk, dict):
                raise ReaderStateConflictError(
                    "invalid_reader_control",
                    "payload.chat_template_kwargs must be an object or null",
                    {"chat_template_kwargs_type": type(ctk).__name__},
                )
            if "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
                et = ctk["enable_thinking"]
                if not isinstance(et, bool):
                    raise ReaderStateConflictError(
                        "invalid_reader_control",
                        "payload.chat_template_kwargs.enable_thinking must be a boolean or null",
                        {"enable_thinking": repr(et)},
                    )
                req_ctk_thinking = "on" if et else "off"

        if "thinking" in payload and payload["thinking"] is not None:
            raw_req_t = payload["thinking"]
            if isinstance(raw_req_t, bool):
                req_top_thinking = "on" if raw_req_t else "off"
            elif isinstance(raw_req_t, str):
                norm_req_t = raw_req_t.strip().lower()
                if norm_req_t in ("on", "off"):
                    req_top_thinking = norm_req_t
                elif norm_req_t == "unknown":
                    req_top_unknown = True
                else:
                    raise ReaderStateConflictError(
                        "invalid_reader_control",
                        f"invalid request thinking {raw_req_t!r}: expected on, off, unknown, or boolean",
                        {"request_thinking": raw_req_t},
                    )
            else:
                raise ReaderStateConflictError(
                    "invalid_reader_control",
                    f"invalid request thinking {raw_req_t!r}: expected on, off, unknown, or boolean",
                    {"request_thinking_type": type(raw_req_t).__name__},
                )

        if (
            req_ctk_thinking in ("on", "off")
            and req_top_thinking in ("on", "off")
            and req_ctk_thinking != req_top_thinking
        ):
            raise ReaderStateConflictError(
                "conflicting_thinking_setting",
                "Request chat_template_kwargs.enable_thinking conflicts with request thinking",
                {
                    "chat_template_kwargs_enable_thinking": req_ctk_thinking,
                    "request_thinking": req_top_thinking,
                },
            )

    req_explicit = req_ctk_thinking or req_top_thinking

    if (
        proxy_explicit in ("on", "off")
        and req_explicit in ("on", "off")
        and proxy_explicit != req_explicit
    ):
        raise ReaderStateConflictError(
            "conflicting_thinking_setting",
            f"Proxy thinking={proxy_explicit!r} conflicts with request thinking={req_explicit!r}",
            {
                "proxy_thinking": proxy_explicit,
                "proxy_raw_thinking": norm_thinking,
                "disable_thinking": bool(disable_thinking),
                "request_thinking": req_explicit,
                "request_ctk_enable_thinking": req_ctk_thinking,
                "request_top_thinking": req_top_thinking,
            },
        )

    proxy_msr: float | None = None
    if min_score_ratio is not None:
        proxy_msr = _validate_min_score_ratio(min_score_ratio, "proxy")

    req_msr: float | None = None
    if isinstance(payload, dict) and "min_score_ratio" in payload and payload["min_score_ratio"] is not None:
        req_msr = _validate_min_score_ratio(payload["min_score_ratio"], "request")

    if proxy_msr is not None and req_msr is not None and abs(proxy_msr - req_msr) > 1e-12:
        raise ReaderStateConflictError(
            "invalid_reader_control",
            f"Proxy min_score_ratio={proxy_msr!r} conflicts with request min_score_ratio={req_msr!r}",
            {"proxy_min_score_ratio": proxy_msr, "request_min_score_ratio": req_msr},
        )

    explicit_msr = proxy_msr if proxy_msr is not None else req_msr

    explicit_thinking_override = proxy_explicit if proxy_explicit is not None else req_explicit

    if explicit_thinking_override in ("on", "off"):
        effective_thinking = explicit_thinking_override
    elif norm_thinking == "unknown" or req_top_unknown:
        effective_thinking = "unknown"
    elif alias_implies_thinking(wire_model):
        effective_thinking = "on"
    else:
        effective_thinking = "unknown"

    if profile_selector in ("standard", "thinking", "small"):
        resolved_profile = profile_selector
    else:
        if effective_thinking == "on":
            resolved_profile = "thinking"
        elif alias_implies_small(wire_model):
            resolved_profile = "small"
        else:
            resolved_profile = "standard"

    if resolved_profile == "thinking":
        default_ratio = THINKING_MIN_SCORE_RATIO
    elif resolved_profile == "small":
        default_ratio = SMALL_MIN_SCORE_RATIO
    else:
        default_ratio = DEFAULT_MIN_SCORE_RATIO

    resolved_msr = explicit_msr if explicit_msr is not None else default_ratio

    explicit_max_tokens = _extract_payload_max_tokens(payload)
    total_gen_allowance = (
        explicit_max_tokens
        if explicit_max_tokens is not None
        else max(0, int(default_generation_allowance))
    )
    phys = max(0, int(physical_context))
    overhead = max(0, int(tool_and_template_overhead))
    avail_mem = max(0, phys - total_gen_allowance - overhead) if phys > 0 else 0

    return ResolvedReaderState(
        final_model_alias=final_model_alias,
        effective_thinking=effective_thinking,
        resolved_profile=resolved_profile,
        min_score_ratio=resolved_msr,
        physical_context=phys,
        total_generation_allowance=total_gen_allowance,
        tool_and_template_overhead=overhead,
        available_memory_budget=avail_mem,
        explicit_overrides=ExplicitOverrides(
            reader_profile=explicit_profile,
            thinking=explicit_thinking_override,
            min_score_ratio=explicit_msr,
            max_tokens=explicit_max_tokens,
            shared_reasoning_allowance=bool(shared_reasoning_allowance),
        ),
        wire_model=wire_model,
        reader_model_hint=reader_model_hint,
    )
