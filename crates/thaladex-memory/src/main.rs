#![forbid(unsafe_code)]
use anyhow::{Context, Result, bail};
use std::{
    io::{self, BufRead, Read, Write},
    path::PathBuf,
    time::Duration,
};
use thaladex_memory::{config::Config, demo, index, mcp};

const USAGE: &str = "usage: thaladex-memory <init [DIR] [--force] | demo [--port PORT] [--seed-only] | CONFIG [index|serve|serve-http|serve-proxy|verify-ledger]>";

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
    const MCP_LIMIT: usize = 1_048_576;
    let line_limit = config.payload_body_limit().max(MCP_LIMIT);
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut output = io::stdout().lock();
    loop {
        let mut line = String::new();
        let count = input.by_ref().take(line_limit as u64 + 1).read_line(&mut line)?;
        if count == 0 {
            let _ = thaladex_memory::memory::MemoryStore::close_and_checkpoint_pool(&config.state_root);
            break;
        }
        if count > line_limit {
            bail!("MCP message exceeds configured limit");
        }
        let response = match serde_json::from_str::<serde_json::Value>(&line) {
            Ok(request) => {
                let config = Config::load(&config_path)?;
                let payload = request["method"] == "tools/call"
                    && request["params"]["name"] == "memory_store_payload";
                if count > if payload { config.payload_body_limit() } else { MCP_LIMIT } {
                    bail!("MCP message exceeds tool limit");
                }
                mcp::dispatch(&config, &request)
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
