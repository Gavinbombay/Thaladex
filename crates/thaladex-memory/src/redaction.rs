use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactionBlocked {
    pub rule: &'static str,
}

impl fmt::Display for RedactionBlocked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "REDACTION_BLOCKED: content matched secret rule '{}'", self.rule)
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

    let prefixes: [(&str, &'static str, usize); 11] = [
        ("sk-", "openai_or_stripe_key", 20),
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

    for token in text.split(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';' | ')' | '(' | '[' | ']' | '{' | '}' | '=' | ':' | '?' | '&' | '/' | '\\' | '|' | '@' | '`')) {
        let trimmed = token.trim_matches(|c: char| matches!(c, ':' | '='));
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

    // Check Bearer <token> header patterns
    let lower = text.to_ascii_lowercase();
    if let Some(idx) = lower.find("bearer ") {
        let after = text[idx + 7..].trim_start();
        let tok = after
            .split(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';'))
            .next()
            .unwrap_or("");
        if tok.len() >= 24
            && tok
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '='))
        {
            return Err(RedactionBlocked {
                rule: "bearer_token",
            });
        }
    }

    // Check generic secret assignment lines (e.g. api_key = "<long-secret>")
    for line in text.lines() {
        let l = line.to_ascii_lowercase();
        let has_key_name = ["api_key", "secret_key", "access_token", "private_token", "client_secret"]
            .iter()
            .any(|k| l.contains(k));
        if has_key_name
            && let Some(pos) = line.find(['=', ':'])
        {
            let rhs = line[pos + 1..]
                .trim()
                .trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ';'));
            if rhs.len() >= 20
                && !rhs.contains(' ')
                && !rhs.starts_with("${")
                && !rhs.starts_with("<")
            {
                return Err(RedactionBlocked {
                    rule: "generic_secret_assignment",
                });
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
    }

    #[test]
    fn blocks_pem_and_token_patterns() {
        let pem = format!("{}RSA PRIVATE KEY-----\nabc", "-----BEGIN ");
        assert_eq!(check_secrets(&pem).unwrap_err().rule, "pem_private_key");

        let gh = format!("{}{}", "ghp_", "a1b2c3d4e5f6g7h8i9j0k1l2");
        assert_eq!(check_secrets(&gh).unwrap_err().rule, "github_pat");

        let br = format!("Authorization: {} {}", "Bearer", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9_abcdef");
        assert_eq!(check_secrets(&br).unwrap_err().rule, "bearer_token");

        let in_url = format!("https://api.example.com/v1?token={}{}", "sk-", "1234567890abcdefghijklmno");
        assert_eq!(check_secrets(&in_url).unwrap_err().rule, "openai_or_stripe_key");

        let in_path = format!("/var/keys/{}{}", "hf_", "0123456789abcdef0123456789abcdef");
        assert_eq!(check_secrets(&in_path).unwrap_err().rule, "huggingface_token");
    }
}
