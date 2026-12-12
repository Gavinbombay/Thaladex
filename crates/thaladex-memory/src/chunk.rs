use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Frontmatter {
    pub status: Option<String>,
    pub priority: Option<serde_json::Value>,
    pub salience: Option<f64>,
    pub supersedes: serde_json::Value,
    pub superseded_by: serde_json::Value,
    pub conflicts_with: serde_json::Value,
    pub tags: serde_json::Value,
    pub updated: Option<String>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    #[default]
    Vault,
    Code,
}
impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vault => "vault",
            Self::Code => "code",
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Chunk {
    #[serde(default)]
    pub kind: Kind,
    pub path: String,
    pub text: String,
    pub heading_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub digest: String,
    pub vector: Option<Vec<f32>>,
}
pub fn targets(value: &serde_json::Value) -> Vec<String> {
    match value {
        serde_json::Value::String(s) => vec![s.clone()],
        serde_json::Value::Array(a) => a
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect(),
        _ => vec![],
    }
}
fn strip_yaml_comment(raw: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let bytes = raw.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b'#' if i == 0 || bytes[i - 1].is_ascii_whitespace() => return raw[..i].trim_end(),
                _ => {}
            }
        }
    }
    raw.trim_end()
}

fn parse_yaml_scalar(raw: &str) -> anyhow::Result<serde_json::Value> {
    let s = raw.trim();
    if s.is_empty() || matches!(s, "null" | "Null" | "NULL" | "~") {
        return Ok(serde_json::Value::Null);
    }
    if let Some(inner) = s.strip_prefix('\'') {
        let Some(body) = inner.strip_suffix('\'') else {
            anyhow::bail!("unterminated single-quoted scalar");
        };
        return Ok(serde_json::Value::String(body.replace("''", "'")));
    }
    if let Some(inner) = s.strip_prefix('"') {
        let Some(body) = inner.strip_suffix('"') else {
            anyhow::bail!("unterminated double-quoted scalar");
        };
        let mut out = String::with_capacity(body.len());
        let mut chars = body.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => anyhow::bail!("trailing backslash in double-quoted scalar"),
                }
            } else {
                out.push(ch);
            }
        }
        return Ok(serde_json::Value::String(out));
    }
    if s.contains(": ") || s.ends_with(':') || s.starts_with('[') || s.starts_with('{') {
        anyhow::bail!("invalid unquoted YAML scalar: {s}");
    }
    if matches!(s, "true" | "True" | "TRUE") {
        return Ok(serde_json::Value::Bool(true));
    }
    if matches!(s, "false" | "False" | "FALSE") {
        return Ok(serde_json::Value::Bool(false));
    }
    if let Ok(i) = s.parse::<i64>() {
        return Ok(serde_json::Value::Number(i.into()));
    }
    if let Ok(f) = s.parse::<f64>()
        && f.is_finite()
        && let Some(num) = serde_json::Number::from_f64(f)
    {
        return Ok(serde_json::Value::Number(num));
    }
    Ok(serde_json::Value::String(s.to_owned()))
}

fn parse_yaml_flow_seq(raw: &str) -> anyhow::Result<serde_json::Value> {
    let trimmed = raw.trim();
    let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        anyhow::bail!("unterminated YAML flow sequence");
    };
    if inner.trim().is_empty() {
        return Ok(serde_json::Value::Array(Vec::new()));
    }
    let mut items = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in inner.chars() {
        if in_double {
            current.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            current.push(ch);
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '\'' => {
                    in_single = true;
                    current.push(ch);
                }
                '"' => {
                    in_double = true;
                    current.push(ch);
                }
                '[' | ']' | '{' | '}' => {
                    anyhow::bail!("nested or unbalanced brackets in frontmatter flow sequence");
                }
                ',' => {
                    items.push(parse_yaml_scalar(&current)?);
                    current.clear();
                }
                _ => current.push(ch),
            }
        }
    }
    if in_single || in_double {
        anyhow::bail!("unterminated quote in frontmatter flow sequence");
    }
    if !current.trim().is_empty() {
        items.push(parse_yaml_scalar(&current)?);
    }
    Ok(serde_json::Value::Array(items))
}

fn value_as_opt_string(v: serde_json::Value, field: &str) -> anyhow::Result<Option<String>> {
    match v {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::String(s) => Ok(Some(s)),
        serde_json::Value::Number(n) => Ok(Some(n.to_string())),
        serde_json::Value::Bool(b) => Ok(Some(b.to_string())),
        _ => anyhow::bail!("frontmatter field {field} must be a scalar"),
    }
}

fn parse_frontmatter_lines(lines: &[&str]) -> anyhow::Result<Frontmatter> {
    let mut meta = Frontmatter::default();
    let mut active_list_key: Option<String> = None;
    let mut active_list_items: Vec<serde_json::Value> = Vec::new();

    let flush_list = |meta: &mut Frontmatter,
                      key_slot: &mut Option<String>,
                      items: &mut Vec<serde_json::Value>| {
        if let Some(key) = key_slot.take() {
            let val = if items.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::Value::Array(std::mem::take(items))
            };
            match key.as_str() {
                "supersedes" => meta.supersedes = val,
                "superseded_by" => meta.superseded_by = val,
                "conflicts_with" => meta.conflicts_with = val,
                "tags" => meta.tags = val,
                _ => {}
            }
        }
    };

    for &raw_line in lines {
        let cleaned = strip_yaml_comment(raw_line.trim_end_matches('\r'));
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(item_raw) = trimmed.strip_prefix('-')
            && (item_raw.is_empty() || item_raw.starts_with(' ') || item_raw.starts_with('\t'))
        {
            if active_list_key.is_none() {
                anyhow::bail!("unexpected YAML sequence item without key");
            }
            active_list_items.push(parse_yaml_scalar(item_raw)?);
            continue;
        }

        flush_list(&mut meta, &mut active_list_key, &mut active_list_items);

        let Some((raw_key, raw_val)) = cleaned.split_once(':') else {
            anyhow::bail!("expected key: value pair in frontmatter");
        };
        let key = raw_key.trim();
        if key.is_empty() || key.contains(char::is_whitespace) {
            anyhow::bail!("invalid frontmatter key: {key}");
        }
        let val_str = raw_val.trim();
        if val_str.is_empty() {
            active_list_key = Some(key.to_owned());
            continue;
        }
        let parsed = if val_str.starts_with('[') {
            parse_yaml_flow_seq(val_str)?
        } else {
            parse_yaml_scalar(val_str)?
        };
        match key {
            "status" => meta.status = value_as_opt_string(parsed, "status")?,
            "priority" => {
                meta.priority = if parsed.is_null() {
                    None
                } else {
                    Some(parsed)
                };
            }
            "salience" => {
                meta.salience = match parsed {
                    serde_json::Value::Null => None,
                    serde_json::Value::Number(n) => {
                        let f = n
                            .as_f64()
                            .ok_or_else(|| anyhow::anyhow!("non-finite salience"))?;
                        anyhow::ensure!(f.is_finite(), "non-finite salience");
                        Some(f)
                    }
                    _ => anyhow::bail!("frontmatter salience must be numeric"),
                };
            }
            "supersedes" => meta.supersedes = parsed,
            "superseded_by" => meta.superseded_by = parsed,
            "conflicts_with" => meta.conflicts_with = parsed,
            "tags" => meta.tags = parsed,
            "updated" => meta.updated = value_as_opt_string(parsed, "updated")?,
            _ => {}
        }
    }
    flush_list(&mut meta, &mut active_list_key, &mut active_list_items);
    Ok(meta)
}

pub fn frontmatter(text: &str) -> anyhow::Result<(Frontmatter, usize)> {
    let lines: Vec<_> = text.lines().collect();
    if lines.first() != Some(&"---") {
        return Ok((Frontmatter::default(), 0));
    }
    let Some(end) = lines.iter().skip(1).position(|l| *l == "---") else {
        return Ok((Frontmatter::default(), 0));
    };
    let end = end + 1;
    let metadata = parse_frontmatter_lines(&lines[1..end]).unwrap_or_else(|error| {
        crate::log::warn(
            "chunk",
            format_args!("invalid YAML frontmatter; using default metadata: {error}"),
        );
        Frontmatter::default()
    });
    Ok((metadata, end + 1))
}
/// Word budgets are explicit estimates, not a model-specific tokenizer. Long lines
/// split at word boundaries while retaining exact source line coordinates.
fn is_markdown_table_delimiter(line: &str) -> bool {
    let trimmed = line.trim();
    if !trimmed.contains('|') || !trimmed.contains('-') {
        return false;
    }
    let inner = trimmed.trim_matches('|');
    let mut cols = 0usize;
    for cell in inner.split('|') {
        let c = cell.trim();
        if c.is_empty() || !c.chars().all(|ch| matches!(ch, '-' | ':')) || !c.contains('-') {
            return false;
        }
        cols += 1;
    }
    cols >= 1
}

fn is_markdown_table_row(line: &str) -> bool {
    let trimmed = line.trim();
    !trimmed.is_empty() && trimmed.contains('|')
}

/// Detect line-level table headers (markdown pipe tables and TSV tables) outside code fences.
/// Returns a map from 1-based line number to the active table header block string to repeat
/// on continuation chunks that begin on a table data row.
fn detect_table_row_headers(lines: &[&str], skip: usize) -> std::collections::HashMap<usize, String> {
    let mut row_headers = std::collections::HashMap::new();
    let mut fenced = false;
    let mut i = skip;
    while i < lines.len() {
        let line = lines[i];
        if line.trim_start().starts_with("```") || line.trim_start().starts_with("~~~") {
            fenced = !fenced;
            i += 1;
            continue;
        }
        if fenced {
            i += 1;
            continue;
        }
        // 1. Markdown pipe table: header row + delimiter row + 1+ data rows.
        if i + 1 < lines.len()
            && is_markdown_table_row(line)
            && is_markdown_table_delimiter(lines[i + 1])
        {
            let header_block = format!("{}\n{}", line.trim_end(), lines[i + 1].trim_end());
            let mut j = i + 2;
            while j < lines.len() && is_markdown_table_row(lines[j]) {
                row_headers.insert(j + 1, header_block.clone());
                j += 1;
            }
            i = j;
            continue;
        }
        // 2. TSV tab-delimited table: header row with >= 2 tabs followed by >= 2 matching rows.
        let tab_cols = line.matches('\t').count();
        if tab_cols >= 2 && !line.trim().is_empty() {
            let mut j = i + 1;
            while j < lines.len() && !lines[j].trim().is_empty() && lines[j].matches('\t').count() == tab_cols {
                j += 1;
            }
            if j >= i + 3 {
                let header_line = line.trim_end().to_owned();
                for k in (i + 1)..j {
                    row_headers.insert(k + 1, header_line.clone());
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    row_headers
}

pub fn split(path: &str, text: &str, budget: usize, overlap: usize) -> anyhow::Result<Vec<Chunk>> {
    anyhow::ensure!(budget > 0 && overlap < budget, "invalid chunk budget");
    let (_, skip) = frontmatter(text)?;
    let raw_lines: Vec<&str> = text.split_inclusive('\n').collect();
    let trimmed_lines: Vec<&str> = raw_lines
        .iter()
        .map(|l| l.trim_end_matches(['\r', '\n']))
        .collect();
    let table_headers = detect_table_row_headers(&trimmed_lines, skip);

    let mut chunks = Vec::new();
    let mut headings: Vec<(usize, String)> = Vec::new();
    let mut section: Vec<(usize, usize, usize)> = Vec::new();
    let mut fenced = false;
    let flush = |section: &mut Vec<(usize, usize, usize)>,
                 headings: &[(usize, String)],
                 chunks: &mut Vec<Chunk>| {
        let mut start = 0;
        while start < section.len() {
            let mut end = (start + budget).min(section.len());
            // Avoid splitting mid-row inside a detected table when snapping back to the
            // start of the split row still advances at least one complete row.
            if end < section.len()
                && table_headers.contains_key(&section[end - 1].0)
                && section[end - 1].0 == section[end].0
            {
                let split_line = section[end - 1].0;
                let mut row_start = end - 1;
                while row_start > start && section[row_start - 1].0 == split_line {
                    row_start -= 1;
                }
                if row_start > start {
                    end = row_start;
                }
            }
            let raw_excerpt = &text[section[start].1..section[end - 1].2];
            let start_line = section[start].0;
            let excerpt = if start > 0
                && let Some(hdr) = table_headers.get(&start_line)
                && !raw_excerpt.starts_with(hdr.as_str())
            {
                format!("{hdr}\n{raw_excerpt}")
            } else {
                raw_excerpt.to_owned()
            };
            let heading_path = headings
                .iter()
                .map(|(_, s)| s.as_str())
                .collect::<Vec<_>>()
                .join(" > ");
            let digest = format!(
                "{:x}",
                Sha256::digest(format!("{heading_path}\n{excerpt}").as_bytes())
            );
            chunks.push(Chunk {
                kind: Kind::Vault,
                path: path.into(),
                text: excerpt,
                heading_path,
                start_line,
                end_line: section[end - 1].0,
                digest,
                vector: None,
            });
            if end == section.len() {
                break;
            }
            let mut next_start = end.saturating_sub(overlap);
            // Snap overlap start to the beginning of a complete table row if it landed mid-row.
            if table_headers.contains_key(&section[next_start].0)
                && next_start > 0
                && section[next_start - 1].0 == section[next_start].0
            {
                let line_no = section[next_start].0;
                while next_start < end && section[next_start].0 == line_no {
                    next_start += 1;
                }
            }
            if next_start <= start {
                next_start = end;
            }
            start = next_start;
        }
        section.clear();
    };
    let mut offset = 0;
    for (i, raw_line) in raw_lines.iter().enumerate() {
        let line = trimmed_lines[i];
        let line_offset = offset;
        offset += raw_line.len();
        if i < skip {
            continue;
        }
        if line.trim_start().starts_with("```") || line.trim_start().starts_with("~~~") {
            fenced = !fenced;
        }
        let depth = line.chars().take_while(|c| *c == '#').count();
        if !fenced && (1..=6).contains(&depth) && line.as_bytes().get(depth) == Some(&b' ') {
            flush(&mut section, &headings, &mut chunks);
            headings.retain(|(d, _)| *d < depth);
            headings.push((depth, line[depth..].trim().into()));
        }
        let mut cursor = 0;
        for word in line.split_whitespace() {
            let position = cursor + line[cursor..].find(word).expect("word in source");
            section.push((
                i + 1,
                line_offset + position,
                line_offset + position + word.len(),
            ));
            cursor = position + word.len();
        }
    }
    flush(&mut section, &headings, &mut chunks);
    Ok(chunks)
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Edge {
    pub source: String,
    pub target: String,
    pub kind: String,
    pub line: usize,
}
pub fn resolve(source: &str, target: &str, wiki: bool) -> Option<String> {
    let target = target.split(['#', '|', '?']).next()?.trim();
    if target.is_empty() || target.contains(':') || target.starts_with('/') || target.contains('\\')
    {
        return None;
    }
    let mut parts: Vec<&str> = if wiki {
        vec![]
    } else {
        source
            .rsplit_once('/')
            .map(|(p, _)| p.split('/').collect())
            .unwrap_or_default()
    };
    for part in target.split('/') {
        match part {
            "." | "" => {}
            ".." => {
                parts.pop()?;
            }
            _ => parts.push(part),
        }
    }
    let mut result = parts.join("/");
    if !result.ends_with(".md") {
        result.push_str(".md");
    }
    Some(result)
}
pub fn edges(path: &str, text: &str, meta: &Frontmatter) -> Vec<Edge> {
    let mut edges = Vec::new();
    for (line, s) in text.lines().enumerate() {
        for (open, close, wiki) in [("[[", "]]", true), ("](", ")", false)] {
            let mut rest = s;
            while let Some((_, tail)) = rest.split_once(open) {
                let Some((target, tail)) = tail.split_once(close) else {
                    break;
                };
                if (wiki || target.split('#').next().is_some_and(|p| p.ends_with(".md")))
                    && let Some(target) = resolve(path, target, wiki)
                {
                    edges.push(Edge {
                        source: path.into(),
                        target,
                        kind: "link".into(),
                        line: line + 1,
                    });
                }
                rest = tail;
            }
        }
    }
    for (kind, values) in [
        ("supersedes", &meta.supersedes),
        ("superseded_by", &meta.superseded_by),
        ("conflicts_with", &meta.conflicts_with),
    ] {
        for target in targets(values) {
            if let Some(target) = resolve(path, &target, true) {
                edges.push(Edge {
                    source: path.into(),
                    target,
                    kind: kind.into(),
                    line: text
                        .lines()
                        .position(|line| line.trim_start().starts_with(&format!("{kind}:")))
                        .map(|i| i + 1)
                        .unwrap_or(1),
                });
            }
        }
    }
    edges
}

/// Zero-LLM contextual breadcrumb header prepended before embedding so every
/// chunk retains document path and heading hierarchy during vector retrieval.
pub fn contextual_breadcrumb(path: &str, heading_path: &str, text: &str) -> String {
    if heading_path.is_empty() {
        format!("[source: {path}]\n{text}")
    } else {
        format!("[source: {path} | section: {heading_path}]\n{text}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_and_whitespace_have_no_chunks() {
        for text in ["", "\n \t\n", "---\nstatus: active\n---\n"] {
            assert!(split("note.md", text, 200, 20).unwrap().is_empty());
        }
    }
    #[test]
    fn skipped_heading_levels_and_crlf_preserve_source() {
        let chunks = split("note.md", "# A\r\n### C\r\nbody\r\n## B\r\nend", 200, 20).unwrap();
        assert_eq!(chunks[1].heading_path, "A > C");
        assert_eq!(chunks[1].text, "### C\r\nbody");
        assert_eq!((chunks[1].start_line, chunks[1].end_line), (2, 3));
        assert_eq!(chunks[2].heading_path, "A > B");
    }
    #[test]
    fn hash_changes_with_heading_context() {
        let a = split("a.md", "# One\nalpha beta gamma", 2, 0).unwrap();
        let b = split("b.md", "# Two\nalpha beta gamma", 2, 0).unwrap();
        assert_ne!(a.last().unwrap().digest, b.last().unwrap().digest);
    }
    #[test]
    fn frontmatter_scalar_and_array_relationships() {
        let (meta, skip) =
            frontmatter("---\nsupersedes: old\nconflicts_with: [a, b]\n---\nbody").unwrap();
        assert_eq!(skip, 4);
        assert_eq!(targets(&meta.supersedes), vec!["old"]);
        assert_eq!(targets(&meta.conflicts_with), vec!["a", "b"]);
    }
    #[test]
    fn valid_frontmatter_preserves_all_supported_fields() {
        let (meta, skip) = frontmatter(
            "---\nstatus: active\npriority: high\nsalience: 1.5\nsupersedes: old\nsuperseded_by: [new]\nconflicts_with: [a, b]\ntags: [work, notes]\nupdated: '2026-11-19'\n---\nbody",
        )
        .unwrap();
        assert_eq!(skip, 10);
        assert_eq!(
            serde_json::to_value(meta).unwrap(),
            serde_json::json!({
                "status": "active",
                "priority": "high",
                "salience": 1.5,
                "supersedes": "old",
                "superseded_by": ["new"],
                "conflicts_with": ["a", "b"],
                "tags": ["work", "notes"],
                "updated": "2026-11-19"
            })
        );
    }
}

