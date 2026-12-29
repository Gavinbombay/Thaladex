#![forbid(unsafe_code)]
use anyhow::{Context, Result, bail};
use std::{
    io::{self, BufRead, Read, Write},
    path::PathBuf,
    time::Duration,
};
use thaladex_memory::{config::Config, demo, index, mcp};

const USAGE: &str = "usage: thaladex-memory <init [DIR] [--force] | demo [--port PORT] [--seed-only] | CONFIG [index|serve|serve-http|serve-proxy|verify-ledger]>";

const MCP_LIMIT: usize = mcp::MCP_STDIO_DEFAULT_LIMIT;

fn discard_until_newline(input: &mut impl Read) -> Result<()> {
    let mut buf = [0u8; 65_536];
    loop {
        let read = input.read(&mut buf)?;
        if read == 0 || buf[..read].contains(&b'\n') {
            break;
        }
    }
    Ok(())
}

fn read_stdio_json_line(input: &mut impl BufRead, payload_limit: usize) -> Result<Option<String>> {
    let mut line = String::new();
    let initial = input
        .by_ref()
        .take((MCP_LIMIT as u64).saturating_add(1))
        .read_line(&mut line)?;
    if initial == 0 {
        return Ok(None);
    }
    if line.ends_with('\n') {
        return Ok(Some(line));
    }
    if !mcp::stdio_line_qualifies_for_payload_body(line.as_bytes()) {
        discard_until_newline(input.by_ref())?;
        bail!("MCP message exceeds configured limit");
    }
    if payload_limit <= MCP_LIMIT {
        discard_until_newline(input.by_ref())?;
        bail!("MCP message exceeds configured limit");
    }
    while !line.ends_with('\n') {
        if line.len() > payload_limit {
            discard_until_newline(input.by_ref())?;
            bail!("MCP message exceeds tool limit");
        }
        if mcp::stdio_extended_read_must_abort(line.as_bytes()) {
            discard_until_newline(input.by_ref())?;
            bail!("MCP message exceeds configured limit");
        }
        let mut extra = String::new();
        let remaining = (payload_limit as u64)
            .saturating_add(1)
            .saturating_sub(line.len() as u64);
        let read = input.by_ref().take(remaining).read_line(&mut extra)?;
        if read == 0 {
            break;
        }
        line.push_str(&extra);
        if mcp::stdio_extended_read_must_abort(line.as_bytes()) {
            discard_until_newline(input.by_ref())?;
            bail!("MCP message exceeds configured limit");
        }
    }
    if line.len() > payload_limit {
        discard_until_newline(input.by_ref())?;
        bail!("MCP message exceeds tool limit");
    }
    Ok(Some(line))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let first = args.next().context(USAGE)?;

    if first == "init" {
        let opts = demo::parse_init_args(args)?;
        let summary = demo::run_init(&opts)?;
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }
    if first == "demo" {
        let opts = demo::parse_demo_args(args)?;
        return demo::run_demo(&opts);
    }
    if first == "-h" || first == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    if first == "-V" || first == "--version" {
        println!("thaladex-memory {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    let config_path = PathBuf::from(first);
    let mode = args.next().unwrap_or_else(|| "serve".into());
    let config = Config::load(&config_path)?;
    if mode == "index" {
        let index = index::build(&config)?;
        let _ = thaladex_memory::memory::MemoryStore::close_and_checkpoint_pool(&config.state_root);
        println!(
            "{}",
            serde_json::json!({"pages":index.pages.len(),"model":index.model,"dimension":index.dimension,"built_at":index.built_at})
        );
        return Ok(());
    }
    if mode == "verify-ledger" {
        let store = thaladex_memory::memory::MemoryStore::open(&config.state_root)?;
        let report = store.verify_ledger()?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        if !report.ok {
            std::process::exit(1);
        }
        return Ok(());
    }
    if mode == "serve-http" {
        index::build(&config)?;
        return thaladex_memory::http::serve(config);
    }
    if mode == "serve-proxy" {
        return thaladex_memory::proxy::run_serve_proxy(config);
    }
    if mode != "serve" {
        bail!("expected index, serve, serve-http, serve-proxy or verify-ledger");
    }
    // SSH stdio transport creates no network listener. Config still rejects nonloopback binds.
    index::build(&config)?;
    let worker_path = config_path.clone();
    std::thread::spawn(move || {
        loop {
            let interval = Config::load(&worker_path)
                .map(|c| c.hourly_seconds)
                .unwrap_or(3600);
            std::thread::sleep(Duration::from_secs(interval));
            match Config::load(&worker_path).and_then(|c| index::build(&c)) {
                Ok(index) => thaladex_memory::log::info("daemon", format_args!("index refreshed: {} pages", index.pages.len())),
                Err(_) => thaladex_memory::log::warn("daemon", format_args!("index refresh failed; previous index retained")),
            }
        }
    });
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut output = io::stdout().lock();
    loop {
        let active = Config::load(&config_path)?;
        let Some(line) = read_stdio_json_line(&mut input, active.payload_body_limit())? else {
            let _ = thaladex_memory::memory::MemoryStore::close_and_checkpoint_pool(&config.state_root);
            break;
        };
        let line_len = line.len();
        let response = match serde_json::from_str::<serde_json::Value>(&line) {
            Ok(request) => {
                if line_len > MCP_LIMIT && !mcp::oversized_stdio_line_permitted(&request) {
                    let id = request.get("id").cloned().unwrap_or(serde_json::Value::Null);
                    Some(serde_json::json!({
                        "jsonrpc":"2.0",
                        "id":id,
                        "error":{"code":-32600,"message":"line exceeds maximum size"}
                    }))
                } else {
                    mcp::dispatch(&active, &request)
                }
            }
            Err(_) => Some(
                serde_json::json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}),
            ),
        };
        if let Some(response) = response {
            writeln!(output, "{response}")?;
            output.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod stdio_read_tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn reads_store_payload_lines_past_default_cap_name_first() {
        let text = "a".repeat(1_100_000);
        let line = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{{\"name\":\"memory_store_payload\",\"arguments\":{{\"title\":\"log\",\"content\":\"{text}\"}}}}}}\n"
        );
        let limit = 1_100_000usize.saturating_mul(6).saturating_add(16_384);
        let mut input = Cursor::new(line.as_bytes());
        let out = read_stdio_json_line(&mut input, limit).unwrap().unwrap();
        assert_eq!(out.len(), line.len());
        assert!(mcp::stdio_line_qualifies_for_payload_body(out.as_bytes()));
    }

    #[test]
    fn reads_store_payload_lines_past_default_cap_serde_key_order() {
        use serde_json::json;
        let text = "a".repeat(1_100_000);
        let mut line = serde_json::to_string(&json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{"name":"memory_store_payload","arguments":{"title":"log","content":text}}
        }))
        .unwrap();
        line.push('\n');
        assert!(line.len() > MCP_LIMIT);
        let limit = 1_100_000usize.saturating_mul(6).saturating_add(16_384);
        let mut input = Cursor::new(line.as_bytes());
        let out = read_stdio_json_line(&mut input, limit).unwrap().unwrap();
        assert_eq!(out.len(), line.len());
        let request: serde_json::Value = serde_json::from_str(out.trim_end()).unwrap();
        assert!(mcp::oversized_stdio_line_permitted(&request));
    }

    #[test]
    fn rejects_oversized_search_lines_at_default_cap() {
        let padding = "z".repeat(MCP_LIMIT);
        let line = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{{\"name\":\"search\",\"arguments\":{{\"query\":\"{padding}\"}}}}}}\n"
        );
        let mut input = Cursor::new(line.as_bytes());
        assert!(read_stdio_json_line(&mut input, 6_000_000).is_err());
    }
}