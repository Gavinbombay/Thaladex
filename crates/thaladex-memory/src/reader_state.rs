use crate::compiler::{
    DEFAULT_EPISODE_DECAY, DEFAULT_MIN_SCORE_RATIO, DEFAULT_READER_PROFILE, MAX_READER_MODEL_CHARS,
    PackFormat, ReaderProfile, SMALL_MIN_SCORE_RATIO, THINKING_MIN_SCORE_RATIO,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Strictly three-valued thinking execution state.
/// `Unknown` is distinct from `Off` and must never be coerced to `Off`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EffectiveThinking {
    On,
    Off,
    #[default]
    Unknown,
}

impl EffectiveThinking {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Unknown => "unknown",
        }
    }
}

/// Explicit caller/operator overrides captured once before compilation or delivery.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExplicitOverrides {
    pub reader_profile: Option<String>,
    pub thinking: Option<EffectiveThinking>,
    pub min_score_ratio: Option<f64>,
    pub max_tokens: Option<usize>,
    pub shared_reasoning_allowance: bool,
}

/// Single-pass resolved reader execution state shared across compilation and delivery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedReaderState {
    pub final_model_alias: String,
    pub effective_thinking: EffectiveThinking,
    pub resolved_profile: ReaderProfile,
    pub min_score_ratio: f64,
    pub episode_decay: f64,
    pub pack_format: PackFormat,
    pub physical_context: usize,
    pub total_generation_allowance: usize,
    pub tool_and_template_overhead: usize,
    pub available_memory_budget: usize,
    pub explicit_overrides: ExplicitOverrides,
}

impl ResolvedReaderState {
    pub fn is_impossible_fit(&self, min_viable_memory_budget: usize) -> bool {
        self.physical_context
            < self
                .total_generation_allowance
                .saturating_add(self.tool_and_template_overhead)
                .saturating_add(min_viable_memory_budget)
    }
}

/// Tokenize a model alias on non-alphanumeric boundaries and detect an unambiguous
/// positive thinking cue without substring false positives (`non-thinking`,
/// `non_thinking`, `nothink`, `no-think`, `instruct-no-think`).
pub fn alias_implies_thinking(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();

    for (idx, tok) in tokens.iter().enumerate() {
        let is_thinking_token =
            tok.starts_with("think") || matches!(*tok, "qwq" | "r1" | "o1" | "o3");
        if !is_thinking_token {
            continue;
        }
        let negated = idx > 0
            && matches!(
                tokens[idx - 1],
                "non" | "no" | "without" | "disable" | "disabled"
            );
        if !negated {
            return true;
        }
    }
    false
}

/// Detect small-model size tokens (`3b`, `4b`, `7b`, `8b`, `9b`, `12b`, `14b`).
pub fn alias_implies_small(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .any(|t| matches!(t, "3b" | "4b" | "7b" | "8b" | "9b" | "12b" | "14b"))
}

/// Classify a model alias into a `ReaderProfile` without substring false positives.
pub fn classify_reader_model_tokens(model: &str) -> ReaderProfile {
    if alias_implies_thinking(model) {
        return ReaderProfile::Thinking;
    }
    if alias_implies_small(model) {
        return ReaderProfile::Small;
    }
    ReaderProfile::Standard
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_reader_state(
    reader_profile: Option<&str>,
    reader_model: Option<&str>,
    thinking: Option<EffectiveThinking>,
    min_score_ratio: Option<f64>,
    episode_decay: Option<f64>,
    pack_format: Option<PackFormat>,
    max_tokens: Option<usize>,
    physical_context: usize,
    tool_and_template_overhead: usize,
    shared_reasoning_allowance: bool,
) -> Result<ResolvedReaderState> {
    if let Some(model) = reader_model
        && model.chars().count() > MAX_READER_MODEL_CHARS
    {
        anyhow::bail!(
            "reader_model exceeds maximum length of {MAX_READER_MODEL_CHARS} characters"
        );
    }

    let final_model_alias = reader_model.map(str::trim).unwrap_or("").to_string();
    let explicit_profile_raw = reader_profile
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());
    let raw_profile = explicit_profile_raw
        .as_deref()
        .unwrap_or(DEFAULT_READER_PROFILE);

    match raw_profile {
        "standard" | "thinking" | "small" | "auto" => {}
        other => anyhow::bail!(
            "invalid reader_profile {other}: expected one of small, standard, thinking, auto"
        ),
    }

    let explicit_thinking = match thinking {
        Some(EffectiveThinking::On) => Some(EffectiveThinking::On),
        Some(EffectiveThinking::Off) => Some(EffectiveThinking::Off),
        Some(EffectiveThinking::Unknown) | None => None,
    };

    let effective_thinking = match thinking {
        Some(EffectiveThinking::On) => EffectiveThinking::On,
        Some(EffectiveThinking::Off) => EffectiveThinking::Off,
        Some(EffectiveThinking::Unknown) => EffectiveThinking::Unknown,
        None => {
            if alias_implies_thinking(&final_model_alias) {
                EffectiveThinking::On
            } else {
                EffectiveThinking::Unknown
            }
        }
    };

    let resolved_profile = match raw_profile {
        "standard" => ReaderProfile::Standard,
        "thinking" => ReaderProfile::Thinking,
        "small" => ReaderProfile::Small,
        "auto" => {
            if effective_thinking == EffectiveThinking::On {
                ReaderProfile::Thinking
            } else if alias_implies_small(&final_model_alias) {
                ReaderProfile::Small
            } else {
                ReaderProfile::Standard
            }
        }
        _ => unreachable!(),
    };

    let default_min_score_ratio = match resolved_profile {
        ReaderProfile::Standard => DEFAULT_MIN_SCORE_RATIO,
        ReaderProfile::Thinking => THINKING_MIN_SCORE_RATIO,
        ReaderProfile::Small => SMALL_MIN_SCORE_RATIO,
    };

    if let Some(r) = min_score_ratio {
        anyhow::ensure!(
            r.is_finite() && (0.0..=1.0).contains(&r),
            "min_score_ratio must be finite and within [0.0, 1.0]"
        );
    }
    let resolved_min_score_ratio = min_score_ratio.unwrap_or(default_min_score_ratio);
    let resolved_episode_decay = episode_decay.unwrap_or(DEFAULT_EPISODE_DECAY);
    let resolved_pack_format = pack_format.unwrap_or_default();
    let total_generation_allowance = max_tokens.unwrap_or(0);
    let available_memory_budget = physical_context
        .saturating_sub(total_generation_allowance)
        .saturating_sub(tool_and_template_overhead);

    Ok(ResolvedReaderState {
        final_model_alias,
        effective_thinking,
        resolved_profile,
        min_score_ratio: resolved_min_score_ratio,
        episode_decay: resolved_episode_decay,
        pack_format: resolved_pack_format,
        physical_context,
        total_generation_allowance,
        tool_and_template_overhead,
        available_memory_budget,
        explicit_overrides: ExplicitOverrides {
            reader_profile: explicit_profile_raw,
            thinking: explicit_thinking,
            min_score_ratio,
            max_tokens,
            shared_reasoning_allowance,
        },
    })
}
