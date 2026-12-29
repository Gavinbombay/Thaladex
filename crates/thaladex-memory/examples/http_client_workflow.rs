//! HTTP client workflow against a running `serve-http` instance.
//!
//! ```text
//! Usage:
//!   cargo run --example http_client_workflow --locked -- http://127.0.0.1:18640
//!
//! Start the server in another terminal (loopback only, from repo root):
//!   mkdir -p vault state
//!   thaladex-memory configs/v10-rust-only.toml serve-http
//! Or copy `deploy/thaladex-memory-rust-only.toml.example` and set absolute vault/state paths.
//! ```
#![forbid(unsafe_code)]

use std::{env, process};

use reqwest::blocking::Client;
use serde_json::{Value, json};

const USAGE: &str = "usage: http_client_workflow <base-url>\n\
example: http_client_workflow http://127.0.0.1:18640\n\n\
Run `thaladex-memory <config.toml> serve-http` first (loopback bind required).";

fn base_url() -> String {
    let mut args = env::args().skip(1);
    let first = args.next();
    if first.as_deref() == Some("-h") || first.as_deref() == Some("--help") {
        println!("{USAGE}");
        process::exit(0);
    }
    let Some(url) = first else {
        eprintln!("{USAGE}");
        process::exit(2);
    };
    url.trim_end_matches('/').to_string()
}

fn post_json(client: &Client, base: &str, path: &str, body: &Value) -> reqwest::Result<Value> {
    client
        .post(format!("{base}{path}"))
        .json(body)
        .send()?
        .error_for_status()?
        .json()
}

fn main() -> anyhow::Result<()> {
    let base = base_url();
    let client = Client::builder().no_proxy().build()?;

    let health: Value = client
        .get(format!("{base}/health"))
        .send()?
        .error_for_status()?
        .json()?;
    println!("health: {}", health);

    let cold_lines: String = (1..=220)
        .map(|n| format!("http-example-line-{n:04} unique-token\n"))
        .collect();
    let stored = post_json(
        &client,
        &base,
        "/v1/memory/store_payload",
        &json!({
            "title": "HTTP DX log",
            "content": cold_lines,
            "layer": "project",
            "corpus": "manual",
            "content_type": "text/plain"
        }),
    )?;
    let source_ref = stored["source_ref"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("store_payload missing source_ref"))?;
    println!("stored cold payload {source_ref}");

    let compiled = post_json(
        &client,
        &base,
        "/v1/context/compile",
        &json!({
            "query": "http-example-line unique-token",
            "layer": "project",
            "corpus": "manual",
            "token_budget": 2048,
            "include_vault": false
        }),
    )?;
    let completeness = &compiled["completeness"];
    println!(
        "compile completeness_status={} is_complete={}",
        completeness["completeness_status"], completeness["is_complete"]
    );
    let hint = completeness["recovery_hint"]
        .as_str()
        .unwrap_or("(no recovery hint)");
    println!("recovery_hint: {hint}");

    let expand = post_json(
        &client,
        &base,
        "/v1/memory/expand_span",
        &json!({
            "source_ref": source_ref,
            "layer": "project",
            "corpus": "manual",
            "chunk_start": 0,
            "chunk_end": 0
        }),
    )?;
    println!(
        "expand_span status={} chunks={}",
        expand["completeness_status"],
        expand["chunks"].as_array().map_or(0, Vec::len)
    );

    Ok(())
}