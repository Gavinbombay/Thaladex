#![forbid(unsafe_code)]
use anyhow::{Context, Result, bail};
use thaladex_memory::{config::Config, index, mcp};
use std::{
    io::{self, BufRead, Read, Write},
    path::PathBuf,
    time::Duration,
};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let config_path = PathBuf::from(
        args.next()
            .context("usage: thaladex-memory CONFIG [index|serve|serve-http|verify-ledger]")?,
    );
    let mode = args.next().unwrap_or_else(|| "serve".into());
    let config = Config::load(&config_path)?;
    if mode == "index" {
        let index = index::build(&config)?;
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
    if mode != "serve" {
        bail!("expected index, serve, serve-http or verify-ledger");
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
                Ok(index) => eprintln!("index refreshed: {} pages", index.pages.len()),
                Err(_) => eprintln!("index refresh failed; previous index retained"),
            }
        }
    });
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut output = io::stdout().lock();
    loop {
        let mut line = String::new();
        let count = input.by_ref().take(1_048_577).read_line(&mut line)?;
        if count == 0 {
            break;
        }
        if count > 1_048_576 {
            bail!("MCP message exceeds one MiB");
        }
        let response = match serde_json::from_str(&line) {
            Ok(request) => {
                let config = Config::load(&config_path)?;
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
