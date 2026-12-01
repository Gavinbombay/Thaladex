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
pub fn frontmatter(text: &str) -> anyhow::Result<(Frontmatter, usize)> {
    let lines: Vec<_> = text.lines().collect();
    if lines.first() != Some(&"---") {
        return Ok((Frontmatter::default(), 0));
    }
    let Some(end) = lines.iter().skip(1).position(|l| *l == "---") else {
        return Ok((Frontmatter::default(), 0));
    };
    let end = end + 1;
    let metadata = serde_yaml::from_str(&lines[1..end].join("\n")).unwrap_or_else(|error| {
        crate::log::warn("chunk", format_args!("invalid YAML frontmatter; using default metadata: {error}"));
        Frontmatter::default()
    });
    Ok((metadata, end + 1))
}
/// Word budgets are explicit estimates, not a model-specific tokenizer. Long lines
/// split at word boundaries while retaining exact source line coordinates.
pub fn split(path: &str, text: &str, budget: usize, overlap: usize) -> anyhow::Result<Vec<Chunk>> {
    anyhow::ensure!(budget > 0 && overlap < budget, "invalid chunk budget");
    let (_, skip) = frontmatter(text)?;
    let mut chunks = Vec::new();
    let mut headings: Vec<(usize, String)> = Vec::new();
    let mut section: Vec<(usize, usize, usize)> = Vec::new();
    let mut fenced = false;
    let flush = |section: &mut Vec<(usize, usize, usize)>,
                 headings: &[(usize, String)],
                 chunks: &mut Vec<Chunk>| {
        let mut start = 0;
        while start < section.len() {
            let end = (start + budget).min(section.len());
            let excerpt = text[section[start].1..section[end - 1].2].to_owned();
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
                start_line: section[start].0,
                end_line: section[end - 1].0,
                digest,
                vector: None,
            });
            if end == section.len() {
                break;
            }
            start = end - overlap;
        }
        section.clear();
    };
    let mut offset = 0;
    for (i, raw_line) in text.split_inclusive('\n').enumerate() {
        let line = raw_line.trim_end_matches(['\r', '\n']);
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

