//! Minimal structured stderr logging helper for daemon diagnostics.
//!
//! Emits single-line UTC ISO-8601 records to `stderr` so CLI `stdout` (JSON
//! responses and MCP JSON-RPC stdio frames) remains completely clean.

use chrono::{SecondsFormat, Utc};
use std::fmt;

/// Log severity level for daemon stderr records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Info,
    Warn,
    Error,
}

impl Level {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        }
    }
}

/// Format a single structured log line, neutralizing embedded CR/LF characters
/// so untrusted inputs cannot forge additional log lines.
pub fn format_line(timestamp: &str, level: Level, component: &str, message: &str) -> String {
    let clean_component = component.replace(['\r', '\n'], " ");
    let clean_msg = message.replace(['\r', '\n'], " ");
    format!(
        "{timestamp} [{}] [{clean_component}] {clean_msg}",
        level.as_str()
    )
}

/// Write a timestamped structured log line to `stderr`.
pub fn write(level: Level, component: &str, args: fmt::Arguments<'_>) {
    let ts = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
    let msg = format!("{args}");
    eprintln!("{}", format_line(&ts, level, component, &msg));
}

pub fn info(component: &str, args: fmt::Arguments<'_>) {
    write(Level::Info, component, args);
}

pub fn warn(component: &str, args: fmt::Arguments<'_>) {
    write(Level::Warn, component, args);
}

pub fn error(component: &str, args: fmt::Arguments<'_>) {
    write(Level::Error, component, args);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_iso8601_utc_level_component_and_sanitizes_newlines() {
        let line = format_line(
            "2026-12-01T13:55:00.123Z",
            Level::Warn,
            "daemon",
            "refresh failed\nforged line\rsecond",
        );
        assert_eq!(
            line,
            "2026-12-01T13:55:00.123Z [WARN] [daemon] refresh failed forged line second"
        );
        assert!(!line.contains('\n'));
        assert!(!line.contains('\r'));
    }

    #[test]
    fn level_labels_match_contract() {
        assert_eq!(Level::Info.as_str(), "INFO");
        assert_eq!(Level::Warn.as_str(), "WARN");
        assert_eq!(Level::Error.as_str(), "ERROR");
    }
}
