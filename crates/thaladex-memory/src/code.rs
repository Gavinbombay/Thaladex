//! Lightweight, line-preserving source chunking. Declaration detection is
//! intentionally heuristic rather than a language parser.
use crate::chunk::{Chunk, Kind};
use sha2::{Digest, Sha256};
use std::path::Path;

pub fn supported(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("rs" | "py" | "ts" | "js" | "md" | "toml" | "sh" | "yml")
    )
}

pub fn ignored(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    // Deny sensitive names before the extension allowlist, including compound
    // extensions such as config.key.toml. Apply the same rule to directories.
    lower.starts_with(".env")
        || lower.contains("secret")
        || lower.starts_with("credentials")
        || lower.starts_with("id_rsa")
        || lower.starts_with("id_ed25519")
        || lower
            .split('.')
            .skip(1)
            .any(|extension| matches!(extension, "key" | "pem" | "token"))
        || name.starts_with('.')
        || matches!(name, "target" | "node_modules" | "__pycache__")
}

fn declaration<'a>(extension: &str, line: &'a str) -> Option<&'a str> {
    let mut rest = line.trim();
    if extension == "rs"
        && let Some(after) = rest.strip_prefix("pub(")
    {
        rest = after.split_once(')')?.1.trim_start();
    }
    // Visibility, async/unsafe/const functions, and JS export modifiers.
    let modifiers: &[&str] = match extension {
        "rs" => &["pub", "async", "unsafe", "const", "default"],
        "py" => &["async"],
        "js" | "ts" => &["export", "default", "async", "abstract", "declare"],
        _ => return None,
    };
    while let Some((word, tail)) = rest.split_once(char::is_whitespace) {
        if !modifiers.contains(&word) {
            break;
        }
        rest = tail.trim_start();
    }
    let keyword = rest.split_whitespace().next()?;
    let recognized = match extension {
        "rs" => matches!(keyword, "fn" | "struct" | "impl" | "mod") || keyword.starts_with("impl<"),
        "py" => matches!(keyword, "def" | "class"),
        "ts" | "js" => matches!(keyword, "function" | "function*" | "class"),
        _ => false,
    };
    recognized.then_some(line.trim())
}

/// Split at declaration starts, then window each section with an approximate
/// word budget and at most 80 source lines. Keep complete lines, even when one
/// indivisible line exceeds the word budget. Overlap is at most ten lines.
pub fn split(path: &str, text: &str, budget: usize, overlap: usize) -> anyhow::Result<Vec<Chunk>> {
    anyhow::ensure!(budget > 0 && overlap < budget, "invalid chunk budget");
    let extension = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    let mut offset = 0;
    let lines: Vec<_> = text
        .split_inclusive('\n')
        .map(|raw| {
            let start = offset;
            offset += raw.len();
            let line = raw.trim_end_matches(['\r', '\n']);
            (
                start,
                start + line.len(),
                line.split_whitespace().count().max(1),
                line,
            )
        })
        .collect();
    let mut boundaries = vec![(0, "")];
    for (i, (_, _, _, line)) in lines.iter().enumerate() {
        if let Some(heading) = declaration(extension, line) {
            if i == 0 {
                boundaries[0].1 = heading;
            } else {
                boundaries.push((i, heading));
            }
        }
    }
    boundaries.push((lines.len(), ""));
    let mut chunks = Vec::new();
    for pair in boundaries.windows(2) {
        let (mut start, heading) = pair[0];
        let stop = pair[1].0;
        // Avoid duplicating arbitrarily long declaration lines as breadcrumbs.
        let heading_path: String = heading.chars().take(160).collect();
        while start < stop {
            let mut end = start;
            let mut words = 0usize;
            while end < stop && end - start < 80 {
                let next = lines[end].2;
                if end > start && words.saturating_add(next) > budget {
                    break;
                }
                words = words.saturating_add(next);
                end += 1;
            }
            let excerpt = &text[lines[start].0..lines[end - 1].1];
            if !excerpt.trim().is_empty() {
                let digest = format!(
                    "{:x}",
                    Sha256::digest(format!("code\n{heading_path}\n{excerpt}").as_bytes())
                );
                chunks.push(Chunk {
                    kind: Kind::Code,
                    path: path.into(),
                    text: excerpt.into(),
                    heading_path: heading_path.clone(),
                    start_line: start + 1,
                    end_line: end,
                    digest,
                    vector: None,
                });
            }
            if end == stop {
                break;
            }
            let mut next = end;
            let mut overlap_words = 0usize;
            while next > start + 1 && end - next < 10 && overlap_words < overlap {
                overlap_words = overlap_words.saturating_add(lines[next - 1].2);
                next -= 1;
            }
            start = next;
        }
    }
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitive_names_override_allowlisted_extensions() {
        for name in [
            ".env",
            ".env.local.sh",
            "my-secrets.yml",
            "SECRET.toml",
            "credentials.md",
            "Credentials-prod.sh",
            "id_rsa",
            "id_RSA.md",
            "id_ed25519.pub",
            "ID_ED25519.toml",
            "client.key",
            "client.KEY.yml",
            "cert.pem",
            "cert.PEM.md",
            "access.token",
            "access.Token.sh",
        ] {
            assert!(ignored(name), "{name} was not excluded");
        }
        for name in ["main.rs", "config.toml", "keybindings.md", "tokenizer.py"] {
            assert!(!ignored(name));
            assert!(supported(Path::new(name)));
        }
    }

    #[test]
    fn declarations_and_exact_source_lines() {
        for (path, source, headings) in [
            (
                "a.rs",
                "// preface\r\npub(crate) struct Foo;\r\nimpl Foo {\r\n    async fn go() {}\r\n}\r\nmod inner;",
                vec![
                    "",
                    "pub(crate) struct Foo;",
                    "impl Foo {",
                    "async fn go() {}",
                    "mod inner;",
                ],
            ),
            (
                "a.py",
                "class Foo:\n    pass\n    async def run(self):\n        pass\ndef end(): pass\n",
                vec!["class Foo:", "async def run(self):", "def end(): pass"],
            ),
            (
                "a.ts",
                "export default class Foo {}\nexport async function run() {}",
                vec![
                    "export default class Foo {}",
                    "export async function run() {}",
                ],
            ),
            (
                "a.js",
                "function* gen() {}\nclass Foo {}",
                vec!["function* gen() {}", "class Foo {}"],
            ),
        ] {
            let chunks = split(path, source, 200, 20).unwrap();
            assert_eq!(
                chunks
                    .iter()
                    .map(|c| c.heading_path.as_str())
                    .collect::<Vec<_>>(),
                headings
            );
            let lines: Vec<_> = source.split_inclusive('\n').collect();
            for chunk in chunks {
                assert_eq!(
                    chunk.text,
                    lines[chunk.start_line - 1..chunk.end_line]
                        .concat()
                        .trim_end_matches(['\r', '\n'])
                );
                assert_eq!(chunk.kind, Kind::Code);
            }
        }
    }

    #[test]
    fn windows_overlap_and_cover_source_without_declarations() {
        let source = (1..=170).map(|i| format!("line{i}\n")).collect::<String>();
        let chunks = split("script.sh", &source, 200, 20).unwrap();
        assert_eq!(
            chunks
                .iter()
                .map(|c| (c.start_line, c.end_line))
                .collect::<Vec<_>>(),
            vec![(1, 80), (71, 150), (141, 170)]
        );
        assert!(split("a.py", "\n \n", 2, 1).unwrap().is_empty());
        assert_eq!(
            split("a.py", "very long single line\nnext", 1, 0)
                .unwrap()
                .len(),
            2
        );
    }
}
