use crate::{config::Config, embedding::Embedder, index, search};
use anyhow::{Context, Result, bail, ensure};
use fs2::FileExt;
use serde_json::{Value, json};
use std::io::Write;

pub fn tools() -> Value {
    json!([
        {"name":"search","description":"Hybrid Vault and code search with source citations and explicit conflict markers","inputSchema":{"type":"object","properties":{"query":{"type":"string","maxLength":search::MAX_QUERY_CHARS},"limit":{"type":"integer","minimum":1,"maximum":100},"kind":{"type":"string","enum":["all","vault","code"],"default":"all"}},"required":["query"],"additionalProperties":false}},
        {"name":"read_page","description":"Read a Markdown page","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}},
        {"name":"backlinks","description":"Find pages linking to a page via wiki or Markdown links","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}},
        {"name":"recent_changes","description":"List pages by modification time","inputSchema":{"type":"object","properties":{"limit":{"type":"integer","minimum":1,"maximum":100}},"additionalProperties":false}},
        {"name":"append_log","description":"Append timestamped text under Notes/History; never overwrite existing bytes","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"}},"required":["path","text"],"additionalProperties":false}}
    ])
}
fn string<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("missing string {key}"))
}
pub fn call(config: &Config, name: &str, args: &Value) -> Result<Value> {
    call_with_build(config, name, args, index::build)
}

pub(crate) fn call_with_build(
    config: &Config,
    name: &str,
    args: &Value,
    build: fn(&Config) -> Result<index::Index>,
) -> Result<Value> {
    config.validate()?;
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .unwrap_or(20)
        .clamp(1, 100) as usize;
    match name {
        "read_page" => {
            let path = string(args, "path")?;
            let text = String::from_utf8(index::read_bounded(
                index::open_page(&config.vault_root, path, false)?,
                config.max_page_bytes,
            )?)?;
            Ok(
                json!({"path":path,"text":text,"citation":format!("{path}:1-{}",text.lines().count().max(1))}),
            )
        }
        "append_log" => {
            let path = string(args, "path")?;
            let relative = path
                .strip_prefix("Notes/History/")
                .context("append restricted to Notes/History")?;
            ensure!(
                !relative.contains('/') && !relative.contains('\\'),
                "history filename required"
            );
            index::member(&config.vault_root, path)?;
            let text = string(args, "text")?;
            ensure!(
                !text.is_empty() && text.len() <= 65536,
                "log text must be 1..65536 bytes"
            );
            let mut file = index::open_page(&config.vault_root, path, true)?;
            file.lock_exclusive()?;
            writeln!(file, "\n## {}\n{}", chrono::Utc::now().to_rfc3339(), text)?;
            file.sync_all()?;
            // The append has committed; report index freshness separately if rebuilding fails.
            let indexed = build(config).is_ok();
            Ok(json!({"path":path,"appended":true,"indexed":indexed}))
        }
        "search" => {
            let query = string(args, "query")?;
            search::validate_query(query)?;
            let kind = args
                .get("kind")
                .map(|v| {
                    serde_json::from_value::<search::KindFilter>(v.clone())
                        .map_err(|_| anyhow::anyhow!("invalid search kind"))
                })
                .transpose()?
                .unwrap_or_default();
            let layer = args
                .get("layer")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let corpus = args
                .get("corpus")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let opts = search::SearchOptions {
                kind,
                layer,
                corpus,
            };
            let index = index::load(config).or_else(|_| build(config))?;
            search::search_with_config(&index, config, &Embedder::new(config)?, query, limit, &opts)
        }
        "backlinks" | "recent_changes" => {
            let index = index::load(config).or_else(|_| build(config))?;
            match name {
                "backlinks" => {
                    let path = string(args, "path")?;
                    index::member(&config.vault_root, path)?;
                    let results: Vec<_> = index.edges.iter().filter(|e|e.target==path).map(|e|json!({"path":e.source,"citation":format!("{}:{}-{}",e.source,e.line,e.line),"edge":e})).collect();
                    Ok(json!({"results":results}))
                }
                _ => {
                    let mut pages: Vec<_> = index
                        .pages
                        .iter()
                        .filter(|p| p.kind == crate::chunk::Kind::Vault)
                        .collect();
                    pages.sort_by(|a, b| b.modified.cmp(&a.modified).then(a.path.cmp(&b.path)));
                    Ok(
                        json!({"results":pages.into_iter().take(limit).map(|p|json!({"path":p.path,"modified":p.modified,"citation":format!("{}:1-{}",p.path,p.text.lines().count().max(1))})).collect::<Vec<_>>()}),
                    )
                }
            }
        }
        _ => bail!("unknown tool"),
    }
}

pub fn dispatch(config: &Config, request: &Value) -> Option<Value> {
    let id = request.get("id")?.clone();
    let method = request.get("method").and_then(Value::as_str).unwrap_or("");
    let result = match method {
        "initialize" => {
            json!({"protocolVersion":"2024-11-05","capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"crew-vault-mcp","version":env!("CARGO_PKG_VERSION")}})
        }
        "ping" => json!({}),
        "tools/list" => json!({"tools":tools()}),
        "tools/call" => {
            let params = &request["params"];
            let outcome = call(
                config,
                params["name"].as_str().unwrap_or(""),
                &params["arguments"],
            );
            match outcome {
                Ok(value) => {
                    json!({"content":[{"type":"text","text":value.to_string()}],"isError":false})
                }
                Err(error) => {
                    eprintln!("MCP tool failed: {error:#}");
                    json!({"content":[{"type":"text","text":"TOOL_FAILED: Unable to complete tool request."}],"isError":true})
                }
            }
        }
        _ => {
            return Some(
                json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Method not found"}}),
            );
        }
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}
