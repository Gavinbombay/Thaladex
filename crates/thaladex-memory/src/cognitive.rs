use crate::config::Config;
use crate::memory::canonical_utc_rfc3339;
use chrono::{NaiveDate, TimeZone, Utc};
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
}
