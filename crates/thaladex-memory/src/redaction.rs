use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactionBlocked {
    pub rule: &'static str,
}

impl fmt::Display for RedactionBlocked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "REDACTION_BLOCKED: content matched secret rule '{}'",
            self.rule
        )
    }
}

impl std::error::Error for RedactionBlocked {}

/// Pre-write secret redaction guard. Rejects text containing high-confidence
/// secret patterns before persistence or indexing. Never echoes matched values.
pub fn check_secrets(text: &str) -> Result<(), RedactionBlocked> {
    if text.contains("-----BEGIN ") && text.contains("PRIVATE KEY-----") {
        return Err(RedactionBlocked {
            rule: "pem_private_key",
        });
    }

    let prefixes: [(&str, &'static str, usize); 15] = [
        ("sk-", "openai_or_stripe_key", 20),
        ("sk_live_", "stripe_live_key", 16),
        ("rk_live_", "stripe_restricted_key", 16),
        ("sk_test_", "stripe_test_key", 16),
        ("rk_test_", "stripe_restricted_test_key", 16),
        ("ghp_", "github_pat", 20),
        ("gho_", "github_oauth", 20),
        ("github_pat_", "github_fine_grained_pat", 20),
        ("AKIA", "aws_access_key_id", 16),
        ("xoxb-", "slack_bot_token", 16),
        ("xoxp-", "slack_user_token", 16),
        ("AIza", "google_api_key", 24),
        ("thx_", "memory_api_token", 16),
        ("hf_", "huggingface_token", 20),
        ("pypi-", "pypi_token", 20),
    ];

    for token in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | ',' | ';' | ')' | '(' | '[' | ']' | '{' | '}' | '=' | ':' | '?'
                    | '&' | '/' | '\\' | '|' | '@' | '`' | '.' | '!' | '<' | '>' | '#' | '*'
            )
    }) {
        let trimmed = token.trim_matches(|c: char| {
            matches!(
                c,
                '.' | '!' | '?' | ',' | ';' | ':' | '=' | '<' | '>' | '#' | '*' | '(' | ')'
                    | '[' | ']' | '{' | '}' | '"' | '\'' | '`'
            )
        });
        for (pfx, rule, min_len) in prefixes {
            if let Some(rest) = trimmed.strip_prefix(pfx)
                && rest.len() >= min_len
                && rest
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            {
                return Err(RedactionBlocked { rule });
            }
        }
    }

    // Check all Bearer <token> header patterns in the text.
    let lower = text.to_ascii_lowercase();
    for (idx, _) in lower.match_indices("bearer ") {
        let after = text[idx + 7..].trim_start();
        let tok = after
            .split(|c: char| {
                c.is_whitespace()
                    || matches!(
                        c,
                        '"' | '\'' | ',' | ';' | ')' | '(' | '[' | ']' | '{' | '}' | '<' | '>'
                            | '*' | '!' | '?' | '#'
                    )
            })
            .next()
            .unwrap_or("")
            .trim_end_matches('.');
        if tok.len() >= 24
            && tok
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '=' | '+' | '/'))
        {
            return Err(RedactionBlocked {
                rule: "bearer_token",
            });
        }
    }

    // Check generic secret assignment lines (e.g. api_key = "<long-secret>", JSON, or trailing comments).
    const SECRET_KEY_NAMES: [&str; 5] = [
        "api_key",
        "secret_key",
        "access_token",
        "private_token",
        "client_secret",
    ];
    const BOUNDED_SECRET_KEY_NAMES: [&str; 9] = [
        "password",
        "passwd",
        "api_secret",
        "auth_token",
        "refresh_token",
        "bearer_token",
        "aws_secret_access_key",
        "signing_secret",
        "webhook_secret",
    ];
    {
        let l = text.to_ascii_lowercase();
        for (key, check_left_boundary) in SECRET_KEY_NAMES
            .iter()
            .copied()
            .map(|k| (k, false))
            .chain(BOUNDED_SECRET_KEY_NAMES.iter().copied().map(|k| (k, true)))
        {
            for (key_idx, _) in l.match_indices(key) {
                if check_left_boundary && key_idx > 0 {
                    let prev = text.as_bytes()[key_idx - 1];
                    if prev.is_ascii_alphanumeric() || prev == b'-' {
                        continue;
                    }
                }
                let after_key = &text[key_idx + key.len()..];
                let trimmed_after = after_key.trim_start_matches(|c: char| {
                    c.is_whitespace() || matches!(c, '"' | '\'' | '`')
                });
                let Some(rest_after_op) = trimmed_after
                    .strip_prefix('=')
                    .or_else(|| trimmed_after.strip_prefix(':'))
                else {
                    continue;
                };
                let after_ws = rest_after_op.trim_start();
                let rhs = if let Some(quoted) = after_ws.strip_prefix('"') {
                    quoted.split('"').next().unwrap_or("")
                } else if let Some(quoted) = after_ws.strip_prefix('\'') {
                    quoted.split('\'').next().unwrap_or("")
                } else {
                    after_ws
                        .split(|c: char| {
                            c.is_whitespace() || matches!(c, ',' | ';' | '}' | ']' | ')' | '#')
                        })
                        .next()
                        .unwrap_or("")
                };
                let rhs = rhs.trim_end_matches(['.', '!', '?']);
                if rhs.len() >= 20
                    && !rhs.chars().any(char::is_whitespace)
                    && !rhs.starts_with("${")
                    && !rhs.starts_with('<')
                {
                    return Err(RedactionBlocked {
                        rule: "generic_secret_assignment",
                    });
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allows_normal_memory_text() {
        assert!(check_secrets("Deployed dual-GPU inference router on local loopback.").is_ok());
        assert!(check_secrets("Set api_key = ${MY_ENV_VAR} in config.").is_ok());
        assert!(check_secrets("The bearer token policy requires monthly rotation.").is_ok());
    }

    #[test]
    fn blocks_pem_and_token_patterns() {
        let pem = format!("{}RSA PRIVATE KEY-----\nabc", "-----BEGIN ");
        assert_eq!(check_secrets(&pem).unwrap_err().rule, "pem_private_key");

        let fake_openai = format!("{}{}", "sk-", "1234567890abcdefghijklmnop");
        assert_eq!(
            check_secrets(&format!("my key is {fake_openai}")).unwrap_err().rule,
            "openai_or_stripe_key"
        );

        let fake_gh = format!("{}{}", "ghp_", "1234567890abcdefghijklmnop");
        assert_eq!(
            check_secrets(&fake_gh).unwrap_err().rule,
            "github_pat"
        );

        let fake_bearer = format!("Authorization: Bearer {}", "aBcDeFgHiJkLmNoPqRsTuVwXyZ012345");
        assert_eq!(
            check_secrets(&fake_bearer).unwrap_err().rule,
            "bearer_token"
        );
    }

    #[test]
    fn blocks_sentence_punctuation_and_markdown_wrapped_secrets() {
        let fake_sk = format!("Key is {}{}.", "sk-", "1234567890abcdefghijklmnop");
        assert_eq!(
            check_secrets(&fake_sk).unwrap_err().rule,
            "openai_or_stripe_key"
        );

        let fake_gh = format!("**{}{}**", "ghp_", "1234567890abcdefghijklmnop");
        assert_eq!(check_secrets(&fake_gh).unwrap_err().rule, "github_pat");

        let fake_hf = format!("<{}{}>", "hf_", "1234567890abcdefghijklmnop");
        assert_eq!(
            check_secrets(&fake_hf).unwrap_err().rule,
            "huggingface_token"
        );
    }

    #[test]
    fn blocks_second_bearer_occurrence_after_prose_mention() {
        let prose_then_bearer = format!(
            "Send the bearer header like Authorization: Bearer {}.",
            "aBcDeFgHiJkLmNoPqRsTuVwXyZ012345"
        );
        assert_eq!(
            check_secrets(&prose_then_bearer).unwrap_err().rule,
            "bearer_token"
        );
    }

    #[test]
    fn blocks_json_and_commented_generic_secret_assignments() {
        let field = format!("{}{}", "api_", "key");
        let val = format!("{}{}", "supersecretvalue", "1234567890");
        let json_payload = format!(
            "{{\"env\": \"prod\", \"{field}\": \"{val}\", \"region\": \"us\"}}"
        );
        assert_eq!(
            check_secrets(&json_payload).unwrap_err().rule,
            "generic_secret_assignment"
        );

        let commented = format!("{field} = {val} # prod");
        assert_eq!(
            check_secrets(&commented).unwrap_err().rule,
            "generic_secret_assignment"
        );

        let multiline = format!("{field}:\n  {val}");
        assert_eq!(
            check_secrets(&multiline).unwrap_err().rule,
            "generic_secret_assignment"
        );

        let b64_bearer = format!("Authorization: Bearer {}{}", "AbCdEf+1234/5678", "+9012/3456==");
        assert_eq!(
            check_secrets(&b64_bearer).unwrap_err().rule,
            "bearer_token"
        );
    }
}
