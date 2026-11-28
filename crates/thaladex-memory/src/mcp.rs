use crate::{
    config::Config,
    embedding::Embedder,
    index,
    memory::{self, MemoryStore, NewEpisode, NewFact},
    search,
};
use anyhow::{Context, Result, bail, ensure};
use fs2::FileExt;
use serde_json::{Value, json};
use std::io::Write;

pub fn tools() -> Value {
    json!([
        {
            "name": "search",
            "description": "Hybrid Vault, code, and cognitive memory search with source citations and explicit conflict markers",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "maxLength": search::MAX_QUERY_CHARS},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "kind": {"type": "string", "enum": ["all", "vault", "code"], "default": "all"},
                    "layer": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "as_of": {"type": "string", "maxLength": 64}
                },
                "required": ["query"],
                "additionalProperties": false
            }
        },
        {"name":"read_page","description":"Read a Markdown page","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}},
        {"name":"backlinks","description":"Find pages linking to a page via wiki or Markdown links","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}},
        {"name":"recent_changes","description":"List pages by modification time","inputSchema":{"type":"object","properties":{"limit":{"type":"integer","minimum":1,"maximum":100}},"additionalProperties":false}},
        {"name":"append_log","description":"Append timestamped text under Notes/History; never overwrite existing bytes","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"}},"required":["path","text"],"additionalProperties":false}},
        {
            "name": "memory_add_episode",
            "description": "Record an episodic memory in a cognitive layer with pre-write secret redaction",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "layer": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS, "default": "agent_memory"},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS, "default": "default"},
                    "title": {"type": "string", "maxLength": 256},
                    "content": {"type": "string", "maxLength": memory::MAX_CONTENT_CHARS},
                    "source": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS, "default": "mcp"}
                },
                "required": ["title", "content"],
                "additionalProperties": false
            }
        },
        {
            "name": "memory_add_fact",
            "description": "Record a bi-temporal atomic fact linked to an episode with entity extraction and optional auto-supersession",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "episode_id": {"type": "integer", "minimum": 1},
                    "statement": {"type": "string", "maxLength": 4096},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.9},
                    "status": {"type": "string", "enum": ["active", "superseded", "draft"], "default": "active"},
                    "valid_from": {"type": "string", "maxLength": 64},
                    "valid_until": {"type": "string", "maxLength": 64},
                    "supersedes_fact_id": {"type": "integer", "minimum": 1},
                    "subject": {"type": "string", "maxLength": 256},
                    "predicate": {"type": "string", "maxLength": 128},
                    "object": {"type": "string", "maxLength": 1024},
                    "aliases": {"type": "array", "items": {"type": "string", "maxLength": 256}, "maxItems": 32},
                    "auto_supersede": {"type": "boolean", "default": false}
                },
                "required": ["episode_id", "statement"],
                "additionalProperties": false
            }
        },
        {
            "name": "memory_consolidate",
            "description": "Detect and optionally supersede contradicting active facts sharing the same entity and predicate",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "layer": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "corpus": {"type": "string", "maxLength": memory::MAX_LABEL_CHARS},
                    "apply": {"type": "boolean", "default": false}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "memory_layers",
            "description": "List cognitive memory layers with episode and fact counts",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }
    ])
}

fn string<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("missing string {key}"))
}

fn attach_memory_search(
    config: &Config,
    embedder: &Embedder,
    query: &str,
    args: &Value,
    limit: usize,
    resp: &mut Value,
) -> Result<()> {
    let layer = args
        .get("layer")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let corpus = args
        .get("corpus")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let as_of = args
        .get("as_of")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    if let Some(l) = layer {
        memory::validate_label(l, "layer")?;
    }
    if let Some(c) = corpus {
        memory::validate_label(c, "corpus")?;
    }
    let as_of_canon = as_of
        .map(|ts| memory::validate_timestamp(ts, "as_of"))
        .transpose()?;
    let as_of = as_of_canon.as_deref();
    let store = MemoryStore::open(&config.state_root)?;
    let query_vector = if store.has_vectors()? {
        if let Some(cached) = embedder.cached_query_vector(query) {
            Some(cached)
        } else if embedder.has_endpoints() {
            embedder.embed_query(query, None).ok().flatten()
        } else {
            None
        }
    } else {
        None
    };
    let mem_hits = store.search_records_hybrid(
        query,
        query_vector.as_deref(),
        layer,
        corpus,
        as_of,
        limit,
    )?;
    let audit_query = if crate::redaction::check_secrets(query).is_err() {
        "[REDACTED QUERY]"
    } else {
        query
    };
    let _ = store.record_audit(
        "search",
        layer.unwrap_or("all"),
        corpus.unwrap_or("all"),
        "query",
        &format!("Search '{}' ({} memory records)", audit_query, mem_hits.len()),
    );
    if let Some(obj) = resp.as_object_mut() {
        if !mem_hits.is_empty() {
            obj.insert("why_empty".to_string(), Value::Null);
            let mut chips = obj
                .get("cite_chips")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for h in &mem_hits {
                if let Some(cit) = h.get("citation").and_then(Value::as_str) {
                    chips.push(json!({
                        "citation": cit,
                        "layer": h.get("layer").and_then(Value::as_str).unwrap_or("agent_memory"),
                        "corpus": h.get("corpus").and_then(Value::as_str).unwrap_or("default"),
                        "kind": h.get("record_type").and_then(Value::as_str).unwrap_or("episode")
                    }));
                }
            }
            obj.insert("cite_chips".to_string(), Value::Array(chips));
        }
        obj.insert("memory_records".to_string(), Value::Array(mem_hits));
    }
    Ok(())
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
            let embedder = Embedder::new(config)?;
            let mut resp =
                search::search_with_config(&index, config, &embedder, query, limit, &opts)?;
            attach_memory_search(config, &embedder, query, args, limit, &mut resp)?;
            Ok(resp)
        }
        "memory_layers" => {
            let store = MemoryStore::open(&config.state_root)?;
            let layers = store.list_layers()?;
            Ok(json!({"layers": layers}))
        }
        "memory_add_episode" => {
            let mut req: NewEpisode =
                serde_json::from_value(args.clone()).context("invalid episode arguments")?;
            if args.get("source").is_none() {
                req.source = "mcp".to_string();
            }
            let store = MemoryStore::open(&config.state_root)?;
            let embedder = Embedder::new(config).ok();
            let ep = store.add_episode_with_embedder(&req, embedder.as_ref(), &config.model)?;
            Ok(serde_json::to_value(ep)?)
        }
        "memory_add_fact" => {
            let req: NewFact =
                serde_json::from_value(args.clone()).context("invalid fact arguments")?;
            let store = MemoryStore::open(&config.state_root)?;
            let embedder = Embedder::new(config).ok();
            let fact = store.add_fact_with_embedder(&req, embedder.as_ref(), &config.model)?;
            Ok(serde_json::to_value(fact)?)
        }
        "memory_consolidate" => {
            let layer = args
                .get("layer")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let corpus = args
                .get("corpus")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let apply = args.get("apply").and_then(Value::as_bool).unwrap_or(false);
            let store = MemoryStore::open(&config.state_root)?;
            store.consolidate(layer, corpus, apply)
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
                    let msg = if memory::is_redaction_blocked(&error).is_some() {
                        "REDACTION_BLOCKED: Content blocked by secret redaction policy."
                    } else {
                        "TOOL_FAILED: Unable to complete tool request."
                    };
                    json!({"content":[{"type":"text","text":msg}],"isError":true})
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
