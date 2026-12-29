use crate::config::Config;
use crate::memory::canonical_utc_rfc3339;
use chrono::{Datelike, Duration, NaiveDate, TimeZone, Utc, Weekday};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::Read;
use std::sync::OnceLock;

const MAX_CHAT_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
const MAX_EXTRACTED_FACTS: usize = 32;
const MAX_EXTRACTED_ALIASES: usize = 16;
const MAX_SEMANTIC_CONTRADICTIONS: usize = 100;
const MAX_REFLECTIONS: usize = 20;

static COGNITIVE_CLIENT: OnceLock<Option<reqwest::blocking::Client>> = OnceLock::new();

fn shared_client() -> Option<&'static reqwest::blocking::Client> {
    COGNITIVE_CLIENT
        .get_or_init(|| {
            reqwest::blocking::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .ok()
        })
        .as_ref()
}

#[derive(Debug, Clone, Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Clone, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Debug, Clone, Deserialize)]
struct ChatMessage {
    content: Option<String>,
}

fn default_extracted_confidence() -> f64 {
    0.85
}

fn default_reflection_confidence() -> f64 {
    0.85
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedFact {
    pub statement: String,
    #[serde(default)]
    pub subject: Option<String>,
    #[serde(default)]
    pub predicate: Option<String>,
    #[serde(default)]
    pub object: Option<String>,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub layer: Option<String>,
    #[serde(default = "default_extracted_confidence")]
    pub confidence: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum ExtractedFactsPayload {
    Wrapped { facts: Vec<ExtractedFact> },
    List(Vec<ExtractedFact>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticContradiction {
    pub older_fact_id: i64,
    pub newer_fact_id: i64,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectionFact {
    pub statement: String,
    #[serde(default)]
    pub layer: Option<String>,
    #[serde(default)]
    pub source_fact_ids: Vec<i64>,
    #[serde(default = "default_reflection_confidence")]
    pub confidence: f64,
    #[serde(default)]
    pub subject: Option<String>,
    #[serde(default)]
    pub predicate: Option<String>,
    #[serde(default)]
    pub object: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SleepReflection {
    #[serde(default)]
    pub contradictions: Vec<SemanticContradiction>,
    #[serde(default)]
    pub reflections: Vec<ReflectionFact>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalHint {
    pub as_of: String,
    pub matched_phrase: String,
    pub relation: String,
}

fn strip_code_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(after_open) = trimmed.strip_prefix("```") {
        let after_lang = match after_open.find('\n') {
            Some(idx) => &after_open[idx + 1..],
            None => after_open,
        };
        if let Some(body) = after_lang.strip_suffix("```") {
            return body.trim();
        }
    }
    trimmed
}

fn call_chat_completion(
    config: &Config,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
    json_mode: bool,
) -> Option<String> {
    let endpoint = config
        .llm_endpoint
        .as_deref()
        .filter(|s| !s.trim().is_empty())?;
    if config.validate_chat_endpoint(endpoint).is_err() {
        return None;
    }
    let result = call_chat_completion_inner(
        config,
        endpoint,
        system_prompt,
        user_prompt,
        max_tokens,
        json_mode,
    );
    crate::embedding::record_sidecar_health(
        &config.state_root,
        crate::embedding::SidecarKind::Llm,
        result.is_some(),
    );
    result
}

fn call_chat_completion_inner(
    config: &Config,
    endpoint: &str,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
    json_mode: bool,
) -> Option<String> {
    let _permit = crate::embedding::try_query_permit(&config.state_root).ok()?;
    let client = shared_client()?;
    let model = config
        .llm_model
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("gpt-4o-mini");

    let mut payload = json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ]
    });
    if json_mode
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("response_format".to_string(), json!({ "type": "json_object" }));
    }

    let mut req = client
        .post(endpoint)
        .timeout(std::time::Duration::from_millis(config.timeout_ms))
        .json(&payload);

    let api_key_env = config
        .llm_api_key_env
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            config
                .api_key_env
                .as_deref()
                .filter(|s| !s.trim().is_empty())
        });
    if let Some(key) = api_key_env.and_then(|env_name| std::env::var(env_name).ok()) {
        req = req.bearer_auth(key);
    }

    let resp = req.send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    if resp
        .content_length()
        .is_some_and(|n| n > MAX_CHAT_RESPONSE_BYTES as u64)
    {
        return None;
    }
    let mut bytes = Vec::new();
    if resp
        .take((MAX_CHAT_RESPONSE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .is_err()
        || bytes.len() > MAX_CHAT_RESPONSE_BYTES
    {
        return None;
    }
    let parsed: ChatResponse = serde_json::from_slice(&bytes).ok()?;
    let content = parsed
        .choices
        .into_iter()
        .next()?
        .message
        .content?
        .trim()
        .to_string();
    if content.is_empty() {
        None
    } else {
        Some(content)
    }
}

/// Optional LLM OpenIE fact extraction from an episode.
/// Always fails open (returns None) when unconfigured, SSRF-blocked, busy, offline,
/// non-2xx, oversized, or returning malformed JSON.
pub fn extract_facts_from_episode(
    config: &Config,
    title: &str,
    content: &str,
) -> Option<Vec<ExtractedFact>> {
    let system_prompt = "You are a precise OpenIE fact extractor for a bi-temporal memory store. \
Resolve coreferences (replace pronouns with explicit entity names) and return ONLY strict JSON \
with schema: {\"facts\":[{\"statement\":string,\"subject\":string|null,\"predicate\":string|null,\
\"object\":string|null,\"aliases\":[string],\"layer\":\"episodic\"|\"semantic\"|\"procedural\"|null,\
\"confidence\":number}]}. Omit secrets or credentials.";
    let bounded_title: String = title.chars().take(256).collect();
    let bounded_content: String = content.chars().take(12_000).collect();
    let user_prompt = format!("Title: {bounded_title}\n\nContent:\n{bounded_content}");

    let raw = call_chat_completion(config, system_prompt, &user_prompt, 1024, true)?;
    let cleaned = strip_code_fences(&raw);
    let parsed: ExtractedFactsPayload = serde_json::from_str(cleaned).ok()?;
    let raw_facts = match parsed {
        ExtractedFactsPayload::Wrapped { facts } => facts,
        ExtractedFactsPayload::List(facts) => facts,
    };

    let mut out = Vec::new();
    for mut fact in raw_facts.into_iter().take(MAX_EXTRACTED_FACTS) {
        fact.statement = fact.statement.trim().chars().take(4096).collect();
        if fact.statement.is_empty() {
            continue;
        }
        fact.subject = fact
            .subject
            .map(|s| s.trim().chars().take(256).collect::<String>())
            .filter(|s| !s.is_empty());
        fact.predicate = fact
            .predicate
            .map(|s| s.trim().chars().take(128).collect::<String>())
            .filter(|s| !s.is_empty());
        fact.object = fact
            .object
            .map(|s| s.trim().chars().take(1024).collect::<String>())
            .filter(|s| !s.is_empty());
        fact.aliases = fact
            .aliases
            .into_iter()
            .map(|a| a.trim().chars().take(256).collect::<String>())
            .filter(|a| !a.is_empty())
            .take(MAX_EXTRACTED_ALIASES)
            .collect();
        fact.layer = fact
            .layer
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty());
        fact.confidence = if fact.confidence.is_finite() {
            fact.confidence.clamp(0.0, 1.0)
        } else {
            default_extracted_confidence()
        };
        out.push(fact);
    }
    Some(out)
}

/// Optional Anthropic-style 1-sentence situational context summary for a chunk or episode.
/// Always fails open (returns None) when unconfigured or unreachable.
pub fn summarize_chunk_context(config: &Config, title: &str, content: &str) -> Option<String> {
    let system_prompt = "Write one concise sentence (under 35 words) giving the situational \
context of this excerpt for search indexing. Return only the plain sentence with no preamble.";
    let bounded_title: String = title.chars().take(256).collect();
    let bounded_content: String = content.chars().take(6_000).collect();
    let user_prompt = format!("Title: {bounded_title}\n\nExcerpt:\n{bounded_content}");

    let raw = call_chat_completion(config, system_prompt, &user_prompt, 128, false)?;
    let summary: String = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(512)
        .collect();
    if summary.is_empty() {
        None
    } else {
        Some(summary)
    }
}

/// Optional LLM sleep-time consolidation helper: detects paraphrased semantic contradictions
/// across differing predicates and synthesizes cited semantic/procedural reflection facts.
/// Always fails open (returns None) when unconfigured, offline, busy, or malformed.
pub fn detect_semantic_contradictions_and_reflections(
    config: &Config,
    facts_json: &str,
) -> Option<SleepReflection> {
    let system_prompt = "You are a sleep-time memory consolidation engine. Given a JSON array of \
active facts (each with id, statement, layer, corpus, valid_from), detect paraphrased \
contradictions between an older fact and a newer fact within the same layer and corpus, and \
optionally synthesize concise semantic or procedural reflection facts citing source_fact_ids. \
Return ONLY strict JSON with schema: {\"contradictions\":[{\"older_fact_id\":int,\
\"newer_fact_id\":int,\"reason\":string}],\"reflections\":[{\"statement\":string,\
\"layer\":\"semantic\"|\"procedural\",\"source_fact_ids\":[int],\"confidence\":number,\
\"subject\":string|null,\"predicate\":string|null,\"object\":string|null}]}.";
    let bounded_facts: String = facts_json.chars().take(24_000).collect();

    let raw = call_chat_completion(config, system_prompt, &bounded_facts, 1536, true)?;
    let cleaned = strip_code_fences(&raw);
    let parsed: SleepReflection = serde_json::from_str(cleaned).ok()?;

    let contradictions = parsed
        .contradictions
        .into_iter()
        .filter(|c| c.older_fact_id > 0 && c.newer_fact_id > 0 && c.older_fact_id != c.newer_fact_id)
        .take(MAX_SEMANTIC_CONTRADICTIONS)
        .map(|mut c| {
            c.reason = c.reason.trim().chars().take(240).collect();
            c
        })
        .collect();

    let reflections = parsed
        .reflections
        .into_iter()
        .filter_map(|mut r| {
            r.statement = r.statement.trim().chars().take(4096).collect();
            if r.statement.is_empty() {
                return None;
            }
            r.layer = r
                .layer
                .map(|l| l.trim().to_string())
                .filter(|l| matches!(l.as_str(), "semantic" | "procedural"));
            r.source_fact_ids.retain(|id| *id > 0);
            r.source_fact_ids.truncate(32);
            r.confidence = if r.confidence.is_finite() {
                r.confidence.clamp(0.0, 1.0)
            } else {
                default_reflection_confidence()
            };
            r.subject = r
                .subject
                .map(|s| s.trim().chars().take(256).collect::<String>())
                .filter(|s| !s.is_empty());
            r.predicate = r
                .predicate
                .map(|s| s.trim().chars().take(128).collect::<String>())
                .filter(|s| !s.is_empty());
            r.object = r
                .object
                .map(|s| s.trim().chars().take(1024).collect::<String>())
                .filter(|s| !s.is_empty());
            Some(r)
        })
        .take(MAX_REFLECTIONS)
        .collect();

    Some(SleepReflection {
        contradictions,
        reflections,
    })
}

fn clean_token(raw: &str) -> &str {
    raw.trim_matches(|c: char| {
        matches!(
            c,
            '.' | ',' | ';' | ':' | '!' | '?' | '\'' | '"' | '(' | ')' | '[' | ']' | '{' | '}'
        )
    })
}

fn parse_month_name(tok: &str) -> Option<u32> {
    match tok.to_ascii_lowercase().as_str() {
        "january" | "jan" => Some(1),
        "february" | "feb" => Some(2),
        "march" | "mar" => Some(3),
        "april" | "apr" => Some(4),
        "may" => Some(5),
        "june" | "jun" => Some(6),
        "july" | "jul" => Some(7),
        "august" | "aug" => Some(8),
        "september" | "sep" | "sept" => Some(9),
        "october" | "oct" => Some(10),
        "november" | "nov" => Some(11),
        "december" | "dec" => Some(12),
        _ => None,
    }
}

fn parse_year(tok: &str) -> Option<i32> {
    if tok.len() != 4 || !tok.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let y: i32 = tok.parse().ok()?;
    (1970..=2100).contains(&y).then_some(y)
}

fn parse_iso_date(tok: &str) -> Option<NaiveDate> {
    let date_part = tok.split('T').next().unwrap_or(tok);
    let mut parts = date_part.split('-');
    let y_str = parts.next()?;
    let m_str = parts.next()?;
    let d_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let y = parse_year(y_str)?;
    if m_str.len() != 2 || d_str.len() != 2 {
        return None;
    }
    let m: u32 = m_str.parse().ok()?;
    let d: u32 = d_str.parse().ok()?;
    NaiveDate::from_ymd_opt(y, m, d)
}

fn last_day_of_month(year: i32, month: u32) -> Option<NaiveDate> {
    let (next_y, next_m) = if month == 12 {
        (year + 1, 1)
    } else {
        (year, month + 1)
    };
    NaiveDate::from_ymd_opt(next_y, next_m, 1)?.pred_opt()
}

fn format_end_of_day(date: NaiveDate) -> Option<String> {
    let dt = Utc.from_utc_datetime(&date.and_hms_opt(23, 59, 59)?);
    Some(canonical_utc_rfc3339(dt))
}

fn format_start_of_day(date: NaiveDate) -> Option<String> {
    let dt = Utc.from_utc_datetime(&date.and_hms_opt(0, 0, 0)?);
    Some(canonical_utc_rfc3339(dt))
}

/// Deterministic natural-language temporal query parser (zero LLM).
/// Detects:
/// - "as of YYYY-MM-DD"
/// - "in <Month> <YYYY>"
/// - "during <Month> <YYYY>"
/// - "before <Month> <YYYY>" / "before YYYY-MM-DD"
/// - "after <Month> <YYYY>" / "after YYYY-MM-DD"
///
/// Returns canonical UTC RFC 3339 `as_of` hint.
pub fn parse_temporal_hint(query: &str) -> Option<TemporalHint> {
    let tokens: Vec<&str> = query
        .split_whitespace()
        .map(clean_token)
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.len() < 2 {
        return None;
    }

    for i in 0..tokens.len() {
        let lower = tokens[i].to_ascii_lowercase();

        // "as of YYYY-MM-DD" or "as of <Month> <YYYY>"
        if lower == "as"
            && i + 2 < tokens.len()
            && tokens[i + 1].eq_ignore_ascii_case("of")
        {
            if let Some(date) = parse_iso_date(tokens[i + 2]) {
                let as_of = format_end_of_day(date)?;
                return Some(TemporalHint {
                    as_of,
                    matched_phrase: format!("as of {}", tokens[i + 2]),
                    relation: "as_of".to_string(),
                });
            }
            if i + 3 < tokens.len()
                && let (Some(month), Some(year)) =
                    (parse_month_name(tokens[i + 2]), parse_year(tokens[i + 3]))
            {
                let end = last_day_of_month(year, month)?;
                let as_of = format_end_of_day(end)?;
                return Some(TemporalHint {
                    as_of,
                    matched_phrase: format!("as of {} {}", tokens[i + 2], tokens[i + 3]),
                    relation: "as_of".to_string(),
                });
            }
        }

        // "in|during|before|after <Month> <YYYY>" or "before|after YYYY-MM-DD"
        if matches!(lower.as_str(), "in" | "during" | "before" | "after") {
            if matches!(lower.as_str(), "before" | "after")
                && i + 1 < tokens.len()
                && let Some(date) = parse_iso_date(tokens[i + 1])
            {
                let as_of = if lower == "before" {
                    format_end_of_day(date.pred_opt()?)?
                } else {
                    format_start_of_day(date.succ_opt()?)?
                };
                return Some(TemporalHint {
                    as_of,
                    matched_phrase: format!("{} {}", tokens[i], tokens[i + 1]),
                    relation: lower,
                });
            }

            if i + 2 < tokens.len()
                && let (Some(month), Some(year)) =
                    (parse_month_name(tokens[i + 1]), parse_year(tokens[i + 2]))
            {
                let as_of = match lower.as_str() {
                    "in" | "during" => {
                        let end = last_day_of_month(year, month)?;
                        format_end_of_day(end)?
                    }
                    "before" => {
                        let first = NaiveDate::from_ymd_opt(year, month, 1)?;
                        format_end_of_day(first.pred_opt()?)?
                    }
                    "after" => {
                        let (next_y, next_m) = if month == 12 {
                            (year + 1, 1)
                        } else {
                            (year, month + 1)
                        };
                        let next_first = NaiveDate::from_ymd_opt(next_y, next_m, 1)?;
                        format_start_of_day(next_first)?
                    }
                    _ => return None,
                };
                return Some(TemporalHint {
                    as_of,
                    matched_phrase: format!("{} {} {}", tokens[i], tokens[i + 1], tokens[i + 2]),
                    relation: lower,
                });
            }
        }
    }

    None
}


/// A deterministic calendar date resolved from a relative temporal phrase
/// anchored against a fact's `valid_from` timestamp (zero LLM calls).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedRelativeDate {
    pub phrase: String,
    pub iso_date: String,
    pub readable: String,
    /// Concrete calendar date used as the resolution anchor, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_date: Option<String>,
}

fn month_full_name(month: u32) -> &'static str {
    match month {
        1 => "January",
        2 => "February",
        3 => "March",
        4 => "April",
        5 => "May",
        6 => "June",
        7 => "July",
        8 => "August",
        9 => "September",
        10 => "October",
        11 => "November",
        12 => "December",
        _ => "",
    }
}

fn format_readable_date(d: NaiveDate) -> String {
    format!("{} {}, {}", month_full_name(d.month()), d.day(), d.year())
}

/// Saturday starting the most recent completed Saturday-Sunday weekend strictly before `anchor`.
fn most_recent_completed_weekend_start(anchor: NaiveDate) -> NaiveDate {
    let wd = anchor.weekday().num_days_from_monday() as i64;
    let days_since_sat = match wd {
        5 => 7, // Saturday -> previous weekend
        6 => 8, // Sunday -> previous weekend
        d => d + 2, // Mon..Fri -> most recent completed Sat-Sun
    };
    anchor - Duration::days(days_since_sat)
}

/// Human-readable Saturday-Sunday range starting at `sat`.
fn format_weekend_readable(sat: NaiveDate) -> String {
    let sun = sat + Duration::days(1);
    if sat.year() != sun.year() {
        format!(
            "weekend of {} to {}",
            format_readable_date(sat),
            format_readable_date(sun)
        )
    } else if sat.month() != sun.month() {
        format!(
            "weekend of {} {} to {} {}, {}",
            month_full_name(sat.month()),
            sat.day(),
            month_full_name(sun.month()),
            sun.day(),
            sun.year()
        )
    } else {
        format!(
            "weekend of {} {}-{}, {}",
            month_full_name(sat.month()),
            sat.day(),
            sun.day(),
            sat.year()
        )
    }
}

fn parse_weekday_name(tok: &str) -> Option<Weekday> {
    match tok {
        "monday" | "mon" => Some(Weekday::Mon),
        "tuesday" | "tue" | "tues" => Some(Weekday::Tue),
        "wednesday" | "wed" => Some(Weekday::Wed),
        "thursday" | "thu" | "thur" | "thurs" => Some(Weekday::Thu),
        "friday" | "fri" => Some(Weekday::Fri),
        "saturday" | "sat" => Some(Weekday::Sat),
        "sunday" | "sun" => Some(Weekday::Sun),
        _ => None,
    }
}

fn parse_small_count(tok: &str) -> Option<i64> {
    if let Ok(n) = tok.parse::<i64>() {
        return (1..=365).contains(&n).then_some(n);
    }
    match tok {
        "a" | "an" | "one" => Some(1),
        "two" | "couple" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        _ => None,
    }
}

fn shift_year_month(year: i32, month: u32, delta_months: i32) -> Option<(i32, u32)> {
    let total = year.checked_mul(12)?.checked_add((month as i32) - 1)?.checked_add(delta_months)?;
    let new_year = total.div_euclid(12);
    let new_month = (total.rem_euclid(12) + 1) as u32;
    (1900..=2100).contains(&new_year).then_some((new_year, new_month))
}

fn is_past_relative_suffix(tok: Option<&str>) -> bool {
    matches!(tok, Some("ago" | "earlier"))
}

/// Subtract `n` calendar units from `anchor` (days, weeks, months, years, weekends).
fn resolve_n_units_before_anchor(
    anchor: NaiveDate,
    n: i64,
    unit: &str,
) -> Option<(String, String)> {
    match unit {
        "day" | "days" => {
            let d = anchor - Duration::days(n);
            Some((
                d.format("%Y-%m-%d").to_string(),
                format_readable_date(d),
            ))
        }
        "weekend" | "weekends" => {
            let sat =
                most_recent_completed_weekend_start(anchor) - Duration::days((n - 1) * 7);
            Some((
                sat.format("%Y-%m-%d").to_string(),
                format_weekend_readable(sat),
            ))
        }
        "week" | "weeks" => {
            let d = anchor - Duration::days(n * 7);
            Some((
                d.format("%Y-%m-%d").to_string(),
                format_readable_date(d),
            ))
        }
        "month" | "months" => shift_year_month(anchor.year(), anchor.month(), -(n as i32)).map(
            |(y, m)| {
                (
                    format!("{y:04}-{m:02}"),
                    format!("{} {y}", month_full_name(m)),
                )
            },
        ),
        "year" | "years" => {
            let y = anchor.year() - (n as i32);
            (1900..=2100).contains(&y).then_some((format!("{y:04}"), format!("{y}")))
        }
        _ => None,
    }
}

fn parse_anchor_naive_date(anchor_rfc3339: &str) -> Option<NaiveDate> {
    let s = anchor_rfc3339.trim();
    if s.len() < 10 {
        return None;
    }
    parse_iso_date(&s[..10])
}

fn parse_day_of_month(tok: &str) -> Option<u32> {
    let lower = tok.to_ascii_lowercase();
    let digits = lower
        .strip_suffix("st")
        .or_else(|| lower.strip_suffix("nd"))
        .or_else(|| lower.strip_suffix("rd"))
        .or_else(|| lower.strip_suffix("th"))
        .unwrap_or(lower.as_str());
    if digits.is_empty() || digits.len() > 2 || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let d: u32 = digits.parse().ok()?;
    (1..=31).contains(&d).then_some(d)
}

fn parse_slash_ymd(tok: &str) -> Option<NaiveDate> {
    let mut parts = tok.split('/');
    let y_str = parts.next()?;
    let m_str = parts.next()?;
    let d_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let y = parse_year(y_str)?;
    if !(1..=2).contains(&m_str.len()) || !(1..=2).contains(&d_str.len()) {
        return None;
    }
    let m: u32 = m_str.parse().ok()?;
    let d: u32 = d_str.parse().ok()?;
    NaiveDate::from_ymd_opt(y, m, d)
}

/// Extract the first explicit inline calendar date from a fact statement when
/// `valid_from` was omitted at ingest time. Supports ISO (`2023-05-08`),
/// slash YMD (`2023/05/08`), Day-Month-Year (`8 May, 2023`), and Month-Day-Year
/// (`May 8, 2023`). Never falls back to wall-clock `Utc::now()`.
pub fn extract_inline_date(statement: &str) -> Option<NaiveDate> {
    let tokens: Vec<&str> = statement
        .split_whitespace()
        .map(clean_token)
        .filter(|t| !t.is_empty())
        .collect();
    for i in 0..tokens.len() {
        let t0 = tokens[i];
        if let Some(d) = parse_iso_date(t0).or_else(|| parse_slash_ymd(t0)) {
            return Some(d);
        }
        if i + 2 < tokens.len() {
            let t1 = tokens[i + 1];
            let t2 = tokens[i + 2];
            // Day Month Year: "8 May, 2023" / "8th May 2023"
            if let (Some(day), Some(month), Some(year)) = (
                parse_day_of_month(t0),
                parse_month_name(t1),
                parse_year(t2),
            ) && let Some(d) = NaiveDate::from_ymd_opt(year, month, day)
            {
                return Some(d);
            }
            // Month Day Year: "May 8, 2023" / "May 8th, 2023"
            if let (Some(month), Some(day), Some(year)) = (
                parse_month_name(t0),
                parse_day_of_month(t1),
                parse_year(t2),
            ) && let Some(d) = NaiveDate::from_ymd_opt(year, month, day)
            {
                return Some(d);
            }
        }
    }
    None
}

/// Return `Some(valid_from)` only when `valid_from` was explicitly set by the
/// caller (distinct from wall-clock `ingested_at`). When `valid_from == ingested_at`,
/// returns `None` so downstream relative-date resolution uses only an inline date
/// inside the statement and never stamps synthetic wall-clock `Utc::now()` dates.
pub fn explicit_valid_from<'a>(valid_from: &'a str, ingested_at: &str) -> Option<&'a str> {
    if valid_from.is_empty() || valid_from == ingested_at {
        None
    } else {
        Some(valid_from)
    }
}

/// Episode `event_time` may anchor relative dates only when explicitly tagged as world-event time.
pub fn episode_event_time_anchor(
    event_time: Option<&str>,
    source_time_basis: Option<&str>,
) -> Option<String> {
    let basis = source_time_basis.map(|s| s.trim().to_ascii_lowercase());
    if !matches!(
        basis.as_deref(),
        Some("event") | Some("explicit") | Some("message") | Some("world")
    ) {
        return None;
    }
    event_time
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
}

/// World-event anchor for relative date resolution: explicit fact `valid_from`, else episode `event_time`.
pub fn fact_relative_date_anchor_rfc3339(
    valid_from: &str,
    ingested_at: &str,
    event_time: Option<&str>,
    source_time_basis: Option<&str>,
) -> Option<String> {
    explicit_valid_from(valid_from, ingested_at)
        .map(|s| s.to_string())
        .or_else(|| episode_event_time_anchor(event_time, source_time_basis))
}

fn date_at_token(tokens: &[String], i: usize) -> Option<NaiveDate> {
    let t0 = tokens[i].as_str();
    if let Some(d) = parse_iso_date(t0).or_else(|| parse_slash_ymd(t0)) {
        return Some(d);
    }
    if i + 2 < tokens.len() {
        let t1 = tokens[i + 1].as_str();
        let t2 = tokens[i + 2].as_str();
        if let (Some(day), Some(month), Some(year)) = (
            parse_day_of_month(t0),
            parse_month_name(t1),
            parse_year(t2),
        ) && let Some(d) = NaiveDate::from_ymd_opt(year, month, day)
        {
            return Some(d);
        }
        if let (Some(month), Some(day), Some(year)) = (
            parse_month_name(t0),
            parse_day_of_month(t1),
            parse_year(t2),
        ) && let Some(d) = NaiveDate::from_ymd_opt(year, month, day)
        {
            return Some(d);
        }
    }
    None
}

/// Last explicit inline calendar date seen at or before each token index (multi-turn safe).
fn running_inline_anchors_for_tokens(tokens: &[String]) -> Vec<Option<NaiveDate>> {
    let mut current = None;
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    while i < tokens.len() {
        if let Some(d) = date_at_token(tokens, i) {
            current = Some(d);
        }
        out.push(current);
        i += 1;
    }
    out
}

fn anchor_for_token(
    running_inline: &[Option<NaiveDate>],
    fallback_anchor: Option<NaiveDate>,
    token_idx: usize,
) -> Option<NaiveDate> {
    running_inline
        .get(token_idx)
        .copied()
        .flatten()
        .or(fallback_anchor)
}

fn push_unique_date(
    out: &mut Vec<ResolvedRelativeDate>,
    phrase: String,
    iso_date: String,
    readable: String,
) {
    if out.len() >= 8 {
        return;
    }
    if !out.iter().any(|x| x.iso_date == iso_date && x.phrase == phrase) {
        out.push(ResolvedRelativeDate {
            phrase,
            iso_date,
            readable,
            anchor_date: None,
        });
    }
}

/// Resolve deterministic relative date expressions inside `statement` against
/// an optional explicit `anchor_rfc3339`. When `anchor_rfc3339` is `None`,
/// extracts any explicit inline calendar date from `statement`; if neither
/// exists, returns empty rather than using synthetic wall-clock `Utc::now()`.
pub fn resolve_relative_dates_opt(
    statement: &str,
    anchor_rfc3339: Option<&str>,
) -> Vec<ResolvedRelativeDate> {
    let tokens: Vec<String> = statement
        .split_whitespace()
        .map(|w| clean_token(w).to_ascii_lowercase())
        .filter(|w| !w.is_empty())
        .collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    let running = running_inline_anchors_for_tokens(&tokens);
    let fallback = anchor_rfc3339.and_then(parse_anchor_naive_date);
    if fallback.is_none() && running.iter().all(|a| a.is_none()) {
        return Vec::new();
    }
    resolve_relative_dates_segmented(&tokens, &running, fallback)
}

/// Resolve relative dates using fact interval plus optional episode bi-temporal metadata.
pub fn resolve_relative_dates_for_fact(
    statement: &str,
    valid_from: &str,
    ingested_at: &str,
    event_time: Option<&str>,
    source_time_basis: Option<&str>,
) -> Vec<ResolvedRelativeDate> {
    let anchor = fact_relative_date_anchor_rfc3339(
        valid_from,
        ingested_at,
        event_time,
        source_time_basis,
    );
    resolve_relative_dates_opt(statement, anchor.as_deref())
}

/// Resolve deterministic relative date expressions inside `statement` against
/// `anchor_rfc3339` (the fact's `valid_from` session timestamp). Pure Rust,
/// zero LLM calls, safe on arbitrary user text.
pub fn resolve_relative_dates(statement: &str, anchor_rfc3339: &str) -> Vec<ResolvedRelativeDate> {
    resolve_relative_dates_opt(statement, Some(anchor_rfc3339))
}

fn merge_resolved_dates(into: &mut Vec<ResolvedRelativeDate>, more: Vec<ResolvedRelativeDate>) {
    for r in more {
        if into.len() >= 8 {
            return;
        }
        if !into.iter().any(|x| {
            x.iso_date == r.iso_date && x.phrase == r.phrase && x.anchor_date == r.anchor_date
        }) {
            into.push(r);
        }
    }
}

fn resolve_relative_dates_segmented(
    tokens: &[String],
    running_inline: &[Option<NaiveDate>],
    fallback_anchor: Option<NaiveDate>,
) -> Vec<ResolvedRelativeDate> {
    let mut out: Vec<ResolvedRelativeDate> = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        let anchor = anchor_for_token(running_inline, fallback_anchor, i);
        let mut j = i + 1;
        while j < tokens.len() {
            let next_anchor = anchor_for_token(running_inline, fallback_anchor, j);
            if next_anchor != anchor {
                break;
            }
            j += 1;
        }
        if let Some(a) = anchor {
            let segment = tokens[i..j].join(" ");
            merge_resolved_dates(&mut out, resolve_relative_dates_from_naive(&segment, a));
        }
        i = j;
    }
    out
}

fn resolve_relative_dates_from_naive(statement: &str, anchor: NaiveDate) -> Vec<ResolvedRelativeDate> {
    let tokens: Vec<String> = statement
        .split_whitespace()
        .map(|w| clean_token(w).to_ascii_lowercase())
        .filter(|w| !w.is_empty())
        .collect();
    if tokens.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<ResolvedRelativeDate> = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        let t0 = tokens[i].as_str();
        let t1 = tokens.get(i + 1).map(String::as_str);
        let t2 = tokens.get(i + 2).map(String::as_str);
        let t3 = tokens.get(i + 3).map(String::as_str);
        let t4 = tokens.get(i + 4).map(String::as_str);

        // "day before yesterday"
        if t0 == "day" && t1 == Some("before") && t2 == Some("yesterday") {
            let d = anchor - Duration::days(2);
            push_unique_date(
                &mut out,
                "day before yesterday".into(),
                d.format("%Y-%m-%d").to_string(),
                format_readable_date(d),
            );
            i += 3;
            continue;
        }
        // "day after tomorrow"
        if t0 == "day" && t1 == Some("after") && t2 == Some("tomorrow") {
            let d = anchor + Duration::days(2);
            push_unique_date(
                &mut out,
                "day after tomorrow".into(),
                d.format("%Y-%m-%d").to_string(),
                format_readable_date(d),
            );
            i += 3;
            continue;
        }
        // "yesterday"
        if t0 == "yesterday" {
            let d = anchor - Duration::days(1);
            push_unique_date(
                &mut out,
                "yesterday".into(),
                d.format("%Y-%m-%d").to_string(),
                format_readable_date(d),
            );
            i += 1;
            continue;
        }
        // "tomorrow"
        if t0 == "tomorrow" {
            let d = anchor + Duration::days(1);
            push_unique_date(
                &mut out,
                "tomorrow".into(),
                d.format("%Y-%m-%d").to_string(),
                format_readable_date(d),
            );
            i += 1;
            continue;
        }
        // "today" / "tonight" / "this morning|afternoon|evening"
        if t0 == "today" || t0 == "tonight" {
            push_unique_date(
                &mut out,
                t0.into(),
                anchor.format("%Y-%m-%d").to_string(),
                format_readable_date(anchor),
            );
            i += 1;
            continue;
        }
        if t0 == "this" && matches!(t1, Some("morning" | "afternoon" | "evening")) {
            let phrase = format!("this {}", t1.unwrap_or(""));
            push_unique_date(
                &mut out,
                phrase,
                anchor.format("%Y-%m-%d").to_string(),
                format_readable_date(anchor),
            );
            i += 2;
            continue;
        }
        // "this past <weekday|weekend>"
        if t0 == "this" && t1 == Some("past") {
            if let Some(wd) = t2.and_then(parse_weekday_name) {
                let cur = anchor.weekday().num_days_from_monday() as i64;
                let tgt = wd.num_days_from_monday() as i64;
                let mut back = (cur - tgt).rem_euclid(7);
                if back == 0 {
                    back = 7;
                }
                let d = anchor - Duration::days(back);
                push_unique_date(
                    &mut out,
                    format!("this past {}", t2.unwrap_or("")),
                    d.format("%Y-%m-%d").to_string(),
                    format_readable_date(d),
                );
                i += 3;
                continue;
            }
            if t2 == Some("weekend") {
                let sat = most_recent_completed_weekend_start(anchor);
                push_unique_date(
                    &mut out,
                    "this past weekend".into(),
                    sat.format("%Y-%m-%d").to_string(),
                    format_weekend_readable(sat),
                );
                i += 3;
                continue;
            }
        }
        // "last <unit|weekday>" / "past <weekday>"
        if t0 == "last" || t0 == "past" {
            if let Some(wd) = t1.and_then(parse_weekday_name) {
                let cur = anchor.weekday().num_days_from_monday() as i64;
                let tgt = wd.num_days_from_monday() as i64;
                let mut back = (cur - tgt).rem_euclid(7);
                if back == 0 {
                    back = 7;
                }
                let d = anchor - Duration::days(back);
                push_unique_date(
                    &mut out,
                    format!("{t0} {}", t1.unwrap_or("")),
                    d.format("%Y-%m-%d").to_string(),
                    format_readable_date(d),
                );
                i += 2;
                continue;
            }
            if (t0 == "last" || t0 == "past") && t1 == Some("weekend") {
                let sat = most_recent_completed_weekend_start(anchor);
                push_unique_date(
                    &mut out,
                    format!("{t0} weekend"),
                    sat.format("%Y-%m-%d").to_string(),
                    format_weekend_readable(sat),
                );
                i += 2;
                continue;
            }
            if t0 == "last" {
                match t1 {
                    Some("week") => {
                        let d = anchor - Duration::days(7);
                        push_unique_date(
                            &mut out,
                            "last week".into(),
                            d.format("%Y-%m-%d").to_string(),
                            format!("week of {}", format_readable_date(d)),
                        );
                        i += 2;
                        continue;
                    }
                    Some("month") => {
                        if let Some((y, m)) = shift_year_month(anchor.year(), anchor.month(), -1) {
                            push_unique_date(
                                &mut out,
                                "last month".into(),
                                format!("{y:04}-{m:02}"),
                                format!("{} {y}", month_full_name(m)),
                            );
                        }
                        i += 2;
                        continue;
                    }
                    Some("year") => {
                        let y = anchor.year() - 1;
                        if (1900..=2100).contains(&y) {
                            push_unique_date(
                                &mut out,
                                "last year".into(),
                                format!("{y:04}"),
                                format!("{y}"),
                            );
                        }
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            }
        }
        // "next <unit|weekday>"
        if t0 == "next" {
            if let Some(wd) = t1.and_then(parse_weekday_name) {
                let cur = anchor.weekday().num_days_from_monday() as i64;
                let tgt = wd.num_days_from_monday() as i64;
                let mut fwd = (tgt - cur).rem_euclid(7);
                if fwd == 0 {
                    fwd = 7;
                }
                let d = anchor + Duration::days(fwd);
                push_unique_date(
                    &mut out,
                    format!("next {}", t1.unwrap_or("")),
                    d.format("%Y-%m-%d").to_string(),
                    format_readable_date(d),
                );
                i += 2;
                continue;
            }
            match t1 {
                Some("week") => {
                    let d = anchor + Duration::days(7);
                    push_unique_date(
                        &mut out,
                        "next week".into(),
                        d.format("%Y-%m-%d").to_string(),
                        format!("week of {}", format_readable_date(d)),
                    );
                    i += 2;
                    continue;
                }
                Some("month") => {
                    if let Some((y, m)) = shift_year_month(anchor.year(), anchor.month(), 1) {
                        push_unique_date(
                            &mut out,
                            "next month".into(),
                            format!("{y:04}-{m:02}"),
                            format!("{} {y}", month_full_name(m)),
                        );
                    }
                    i += 2;
                    continue;
                }
                Some("year") => {
                    let y = anchor.year() + 1;
                    if (1900..=2100).contains(&y) {
                        push_unique_date(
                            &mut out,
                            "next year".into(),
                            format!("{y:04}"),
                            format!("{y}"),
                        );
                    }
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        // "couple of <unit> ago|earlier" / "a couple of <unit> ago|earlier"
        if t0 == "couple"
            && t1 == Some("of")
            && is_past_relative_suffix(t3)
            && let Some(unit) = t2
            && let Some(suffix) = t3
            && let Some((iso, readable)) = resolve_n_units_before_anchor(anchor, 2, unit)
        {
            let phrase = format!("couple of {unit} {suffix}");
            push_unique_date(&mut out, phrase, iso, readable);
            i += 4;
            continue;
        }
        if t0 == "a"
            && t1 == Some("couple")
            && t2 == Some("of")
            && is_past_relative_suffix(t4)
            && let Some(unit) = t3
            && let Some(suffix) = t4
            && let Some((iso, readable)) = resolve_n_units_before_anchor(anchor, 2, unit)
        {
            let phrase = format!("a couple of {unit} {suffix}");
            push_unique_date(&mut out, phrase, iso, readable);
            i += 5;
            continue;
        }
        // "<N> <day|week|month|year>(s) ago|earlier"
        if let Some(n) = parse_small_count(t0)
            && is_past_relative_suffix(t2)
            && let Some(unit) = t1
            && let Some(suffix) = t2
            && let Some((iso, readable)) = resolve_n_units_before_anchor(anchor, n, unit)
        {
            let phrase = format!("{t0} {unit} {suffix}");
            push_unique_date(&mut out, phrase, iso, readable);
            i += 3;
            continue;
        }
        // "in <N> <day|week|month|year>(s)"
        if t0 == "in"
            && let Some(n) = t1.and_then(parse_small_count)
        {
            match t2 {
                Some("day" | "days") => {
                    let d = anchor + Duration::days(n);
                    push_unique_date(
                        &mut out,
                        format!("in {} {}", t1.unwrap_or(""), t2.unwrap_or("")),
                        d.format("%Y-%m-%d").to_string(),
                        format_readable_date(d),
                    );
                    i += 3;
                    continue;
                }
                Some("week" | "weeks") => {
                    let d = anchor + Duration::days(n * 7);
                    push_unique_date(
                        &mut out,
                        format!("in {} {}", t1.unwrap_or(""), t2.unwrap_or("")),
                        d.format("%Y-%m-%d").to_string(),
                        format_readable_date(d),
                    );
                    i += 3;
                    continue;
                }
                Some("month" | "months") => {
                    if let Some((y, m)) = shift_year_month(anchor.year(), anchor.month(), n as i32) {
                        push_unique_date(
                            &mut out,
                            format!("in {} {}", t1.unwrap_or(""), t2.unwrap_or("")),
                            format!("{y:04}-{m:02}"),
                            format!("{} {y}", month_full_name(m)),
                        );
                    }
                    i += 3;
                    continue;
                }
                Some("year" | "years") => {
                    let y = anchor.year() + (n as i32);
                    if (1900..=2100).contains(&y) {
                        push_unique_date(
                            &mut out,
                            format!("in {} {}", t1.unwrap_or(""), t2.unwrap_or("")),
                            format!("{y:04}"),
                            format!("{y}"),
                        );
                    }
                    i += 3;
                    continue;
                }
                _ => {}
            }
        }
        i += 1;
    }
    let anchor_iso = anchor.format("%Y-%m-%d").to_string();
    for r in &mut out {
        r.anchor_date = Some(anchor_iso.clone());
    }
    out
}

fn format_compact_date_part(r: &ResolvedRelativeDate) -> String {
    if r.readable == r.iso_date {
        format!("{}={}", r.phrase, r.iso_date)
    } else {
        format!("{}={} ({})", r.phrase, r.readable, r.iso_date)
    }
}

fn distinct_resolved_anchors(resolved: &[ResolvedRelativeDate]) -> Vec<String> {
    let mut anchors: Vec<String> = resolved
        .iter()
        .filter_map(|r| r.anchor_date.clone())
        .collect();
    anchors.sort();
    anchors.dedup();
    anchors
}

/// Format already-resolved relative dates as a compact annotation while
/// preserving human-readable date and range prose alongside ISO values.
///
/// One shared anchor: `[dates @YYYY-MM-DD: phrase=readable (ISO), ...]`.
/// No anchor: `[dates: phrase=readable (ISO), ...]`.
/// Distinct anchors stay on their own phrases so the anchor date, phrase,
/// readable span, and resolved ISO value all remain recoverable.
pub fn format_resolved_dates(resolved: &[ResolvedRelativeDate]) -> Option<String> {
    if resolved.is_empty() {
        return None;
    }
    let anchors = distinct_resolved_anchors(resolved);
    let uniform = match anchors.as_slice() {
        [only] => resolved
            .iter()
            .all(|r| r.anchor_date.as_deref() == Some(only.as_str())),
        _ => false,
    };
    if anchors.is_empty() {
        let body = resolved
            .iter()
            .map(format_compact_date_part)
            .collect::<Vec<_>>()
            .join(", ");
        return Some(format!("[dates: {body}]"));
    }
    if uniform {
        let body = resolved
            .iter()
            .map(format_compact_date_part)
            .collect::<Vec<_>>()
            .join(", ");
        return Some(format!("[dates @{}: {body}]", anchors[0]));
    }
    let detailed = resolved
        .iter()
        .map(|r| match r.anchor_date.as_deref() {
            Some(anchor) => format!("@{anchor}: {}", format_compact_date_part(r)),
            None => format_compact_date_part(r),
        })
        .collect::<Vec<_>>()
        .join(", ");
    if detailed.starts_with('@') {
        Some(format!("[dates {detailed}]"))
    } else {
        Some(format!("[dates: {detailed}]"))
    }
}

/// Compact human-readable date annotation appended at read/compile time when a
/// fact contains relative date expressions, leaving stored statements verbatim.
/// When `anchor_rfc3339` is `None`, falls back strictly to an explicit inline
/// date in `statement` and never stamps wall-clock `Utc::now()`.
pub fn format_resolved_date_note_opt(
    statement: &str,
    anchor_rfc3339: Option<&str>,
) -> Option<String> {
    let resolved = resolve_relative_dates_opt(statement, anchor_rfc3339);
    format_resolved_dates(&resolved)
}

/// Compact human-readable date annotation appended at read/compile time when a
/// fact contains relative date expressions, leaving stored statements verbatim.
pub fn format_resolved_date_note(statement: &str, anchor_rfc3339: &str) -> Option<String> {
    format_resolved_date_note_opt(statement, Some(anchor_rfc3339))
}

/// Resolved date note for a stored fact plus optional episode bi-temporal fields.
pub fn format_resolved_date_note_for_fact(
    statement: &str,
    valid_from: &str,
    ingested_at: &str,
    event_time: Option<&str>,
    source_time_basis: Option<&str>,
) -> Option<String> {
    let resolved = resolve_relative_dates_for_fact(
        statement,
        valid_from,
        ingested_at,
        event_time,
        source_time_basis,
    );
    format_resolved_dates(&resolved)
}

/// FTS enrichment for ingest using fact and episode temporal anchors.
pub fn fts_date_enrichment_for_fact(
    statement: &str,
    valid_from: &str,
    ingested_at: &str,
    event_time: Option<&str>,
    source_time_basis: Option<&str>,
) -> String {
    let anchor = fact_relative_date_anchor_rfc3339(
        valid_from,
        ingested_at,
        event_time,
        source_time_basis,
    );
    fts_date_enrichment_opt(statement, anchor.as_deref())
}

/// Text indexed into `facts_fts`: original verbatim statement plus any
/// resolved calendar dates so lexical search for "May 7 2023" matches a turn
/// that originally said "yesterday" on May 8, 2023. When `anchor_rfc3339` is
/// `None`, falls back strictly to an inline historical date inside `statement`.
pub fn fts_date_enrichment_opt(statement: &str, anchor_rfc3339: Option<&str>) -> String {
    let resolved = resolve_relative_dates_opt(statement, anchor_rfc3339);
    if resolved.is_empty() {
        return statement.to_string();
    }
    let mut enriched = String::with_capacity(statement.len() + 64);
    enriched.push_str(statement);
    for r in resolved {
        enriched.push(' ');
        enriched.push_str(&r.iso_date);
        if r.readable.starts_with("weekend of ")
            && let Some(sat) = parse_iso_date(&r.iso_date)
        {
            let sun = sat + Duration::days(1);
            enriched.push(' ');
            enriched.push_str(&sun.format("%Y-%m-%d").to_string());
        }
        if r.readable != r.iso_date {
            enriched.push(' ');
            enriched.push_str(&r.readable);
        }
    }
    enriched
}

/// Text indexed into `facts_fts` using an explicit RFC3339 anchor timestamp.
pub fn fts_date_enrichment(statement: &str, anchor_rfc3339: &str) -> String {
    fts_date_enrichment_opt(statement, Some(anchor_rfc3339))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    #[test]
    fn temporal_hint_parser_handles_all_supported_patterns() {
        let h1 = parse_temporal_hint("What was Warp power limit as of 2025-06-15?").unwrap();
        assert_eq!(h1.relation, "as_of");
        assert_eq!(h1.as_of, "2025-06-15T23:59:59.000000000Z");

        let h2 = parse_temporal_hint("Cluster status in March 2025").unwrap();
        assert_eq!(h2.relation, "in");
        assert_eq!(h2.as_of, "2025-03-31T23:59:59.000000000Z");

        let h3 = parse_temporal_hint("Deployments during Feb 2024.").unwrap();
        assert_eq!(h3.relation, "during");
        assert_eq!(h3.as_of, "2024-02-29T23:59:59.000000000Z");

        let h4 = parse_temporal_hint("Policy before June 2025").unwrap();
        assert_eq!(h4.relation, "before");
        assert_eq!(h4.as_of, "2025-05-31T23:59:59.000000000Z");

        let h5 = parse_temporal_hint("Changes after Dec 2025!").unwrap();
        assert_eq!(h5.relation, "after");
        assert_eq!(h5.as_of, "2026-01-01T00:00:00.000000000Z");

        assert!(parse_temporal_hint("Warp power limit current setting").is_none());
        assert!(parse_temporal_hint("as of 2025-02-31").is_none());
    }

    #[test]
    fn llm_sidecar_fails_open_when_unconfigured_or_ssrf_blocked() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config {
            state_root: dir.path().to_path_buf(),
            ..Config::default()
        };
        assert!(extract_facts_from_episode(&cfg, "Title", "Body").is_none());
        assert!(summarize_chunk_context(&cfg, "Title", "Body").is_none());
        assert!(detect_semantic_contradictions_and_reflections(&cfg, "[]").is_none());

        cfg.llm_endpoint = Some("http://169.254.169.254/v1/chat/completions".into());
        assert!(extract_facts_from_episode(&cfg, "Title", "Body").is_none());
        assert!(summarize_chunk_context(&cfg, "Title", "Body").is_none());
        assert!(detect_semantic_contradictions_and_reflections(&cfg, "[]").is_none());
    }

    #[test]
    fn llm_sidecar_extracts_facts_summarizes_and_reflects_via_loopback_mock() {
        let dir = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let handle = std::thread::spawn(move || {
            for call_idx in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        content_len = rest.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; content_len];
                reader.read_exact(&mut body).unwrap();

                let content = match call_idx {
                    0 => json!({
                        "facts": [{
                            "statement": "Echo runs RTX 3060 with 130W cap.",
                            "subject": "Echo",
                            "predicate": "power_cap",
                            "object": "130W",
                            "aliases": ["echo-gpu"],
                            "layer": "semantic",
                            "confidence": 0.94
                        }]
                    })
                    .to_string(),
                    1 => "This note documents the GPU power cap on the Echo node.".to_string(),
                    _ => json!({
                        "contradictions": [{
                            "older_fact_id": 1,
                            "newer_fact_id": 2,
                            "reason": "Thermal ceiling changed from 78C to 82C"
                        }],
                        "reflections": [{
                            "statement": "GPU thermal policy prioritizes blower longevity over peak boost.",
                            "layer": "procedural",
                            "source_fact_ids": [2],
                            "confidence": 0.91
                        }]
                    })
                    .to_string(),
                };
                let resp_body = json!({
                    "choices": [{"message": {"content": content}}]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                stream.write_all(resp.as_bytes()).unwrap();
            }
        });

        let cfg = Config {
            state_root: dir.path().to_path_buf(),
            llm_endpoint: Some(format!("http://{addr}/v1/chat/completions")),
            llm_model: Some("local-qwen".into()),
            ..Config::default()
        };

        let facts = extract_facts_from_episode(&cfg, "GPU Notes", "Echo has a 130W cap.")
            .expect("OpenIE extraction should succeed");
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].subject.as_deref(), Some("Echo"));
        assert_eq!(facts[0].aliases, vec!["echo-gpu"]);

        let summary = summarize_chunk_context(&cfg, "GPU Notes", "Echo has a 130W cap.")
            .expect("Context summary should succeed");
        assert!(summary.contains("Echo"));

        let refl = detect_semantic_contradictions_and_reflections(&cfg, "[{\"id\":1},{\"id\":2}]")
            .expect("Sleep reflection should succeed");
        assert_eq!(refl.contradictions.len(), 1);
        assert_eq!(refl.contradictions[0].older_fact_id, 1);
        assert_eq!(refl.contradictions[0].newer_fact_id, 2);
        assert_eq!(refl.reflections.len(), 1);
        assert_eq!(refl.reflections[0].layer.as_deref(), Some("procedural"));

        handle.join().unwrap();
    }

    #[test]
    fn resolve_relative_dates_handles_days_weeks_months_years_and_weekdays() {
        // Anchor: Monday, May 8, 2023
        let anchor = "2023-05-08T13:56:00Z";
        let r1 = resolve_relative_dates("I went to the support group yesterday and painted the day before yesterday.", anchor);
        assert_eq!(r1.len(), 2);
        assert_eq!(r1[0].phrase, "yesterday");
        assert_eq!(r1[0].iso_date, "2023-05-07");
        assert_eq!(r1[0].readable, "May 7, 2023");
        assert_eq!(r1[1].phrase, "day before yesterday");
        assert_eq!(r1[1].iso_date, "2023-05-06");

        let r2 = resolve_relative_dates("We met last Friday, moved 3 days ago, and visited last month and last year.", anchor);
        assert!(r2.iter().any(|x| x.phrase == "last friday" && x.iso_date == "2023-05-05"));
        assert!(r2.iter().any(|x| x.phrase == "3 days ago" && x.iso_date == "2023-05-05"));
        assert!(r2.iter().any(|x| x.phrase == "last month" && x.iso_date == "2023-04" && x.readable == "April 2023"));
        assert!(r2.iter().any(|x| x.phrase == "last year" && x.iso_date == "2022"));

        // Leap year & month boundary check: March 1, 2024 - 1 day = Feb 29, 2024
        let r3 = resolve_relative_dates("Finished yesterday and starting tomorrow, plus in 2 weeks.", "2024-03-01T09:00:00Z");
        assert!(r3.iter().any(|x| x.phrase == "yesterday" && x.iso_date == "2024-02-29"));
        assert!(r3.iter().any(|x| x.phrase == "tomorrow" && x.iso_date == "2024-03-02"));
        assert!(r3.iter().any(|x| x.phrase == "in 2 weeks" && x.iso_date == "2024-03-15"));

        let enriched = fts_date_enrichment("I ran a 5K yesterday.", anchor);
        assert!(enriched.contains("2023-05-07"));
        assert!(enriched.contains("May 7, 2023"));
        let note = format_resolved_date_note("I ran a 5K yesterday.", anchor).unwrap();
        assert!(note.contains("@2023-05-08"), "anchor missing: {note}");
        assert!(
            note.contains("yesterday=May 7, 2023 (2023-05-07)"),
            "readable/iso missing: {note}"
        );
    }

    #[test]
    fn omitted_valid_from_uses_inline_date_and_never_wall_clock() {
        // Explicit inline formats: Day Month Year, Month Day Year, ISO, slash YMD.
        assert_eq!(
            extract_inline_date("[1:56 pm on 8 May, 2023] Caroline: I went yesterday."),
            NaiveDate::from_ymd_opt(2023, 5, 8)
        );
        assert_eq!(
            extract_inline_date("On May 8, 2023 we met and talked about last Friday."),
            NaiveDate::from_ymd_opt(2023, 5, 8)
        );
        assert_eq!(
            extract_inline_date("Log [2023-05-08]: finished the prototype yesterday."),
            NaiveDate::from_ymd_opt(2023, 5, 8)
        );
        assert_eq!(
            extract_inline_date("2023/05/20 (Sat) 02:21 User: bought shoes yesterday."),
            NaiveDate::from_ymd_opt(2023, 5, 20)
        );
        assert_eq!(
            extract_inline_date("I went to the support group yesterday without any date."),
            None
        );

        let with_inline = format_resolved_date_note_opt(
            "[1:56 pm on 8 May, 2023] Caroline: I went to a support group yesterday.",
            None,
        )
        .expect("inline date should anchor yesterday");
        assert!(
            with_inline.contains("@2023-05-08")
                && with_inline.contains("yesterday=May 7, 2023 (2023-05-07)"),
            "unexpected note: {with_inline}"
        );

        let fts_inline = fts_date_enrichment_opt(
            "[1:56 pm on 8 May, 2023] Caroline: I went to a support group yesterday.",
            None,
        );
        assert!(fts_inline.contains("2023-05-07"));

        // Without valid_from or inline date, NEVER stamp wall-clock dates.
        assert!(
            resolve_relative_dates_opt("Caroline: I went to a support group yesterday.", None)
                .is_empty()
        );
        assert_eq!(
            format_resolved_date_note_opt("Caroline: I went to a support group yesterday.", None),
            None
        );
        let raw = "Caroline: I went to a support group yesterday.";
        assert_eq!(fts_date_enrichment_opt(raw, None), raw);
        assert_eq!(
            explicit_valid_from("2026-12-11T12:00:00.123456789Z", "2026-12-11T12:00:00.123456789Z"),
            None
        );
        assert_eq!(
            explicit_valid_from("2023-05-08T00:00:00Z", "2026-12-11T12:00:00.123456789Z"),
            Some("2023-05-08T00:00:00Z")
        );
    }

    #[test]
    fn multi_turn_inline_dates_anchor_relative_phrases_independently() {
        let stmt = "[Chunk 1/2] 2023-01-15 User: recap yesterday.\n2023-02-20 User: schedule next Friday.";
        let resolved = resolve_relative_dates_opt(stmt, None);
        assert!(
            resolved
                .iter()
                .any(|r| r.phrase == "yesterday" && r.iso_date == "2023-01-14"),
            "yesterday should anchor to 2023-01-15, got {:?}",
            resolved
        );
        assert!(
            resolved
                .iter()
                .any(|r| r.phrase == "next friday" && r.iso_date == "2023-02-24"),
            "next friday should anchor to 2023-02-20 (Monday), got {:?}",
            resolved
        );
    }

    #[test]
    fn episode_event_time_anchors_when_valid_from_is_ingestion_only() {
        let ingested = "2026-01-15T12:00:00Z";
        let resolved = resolve_relative_dates_for_fact(
            "Notes from yesterday rehearsal.",
            ingested,
            ingested,
            Some("2024-05-10T10:00:00Z"),
            Some("event"),
        );
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].iso_date, "2024-05-09");
    }
}
