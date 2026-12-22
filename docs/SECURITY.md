# Security Policy: Thaladex

## Supported Versions

Thaladex maintains security support for the current release line on `main`.

| Version | Supported |
| ------- | --------- |
| 0.6.x   | Yes       |

## Reporting a Vulnerability

If you discover a security vulnerability in Thaladex, please report it responsibly rather than opening a public issue via GitHub Private Vulnerability Reporting:
https://github.com/Gavinbombay/Thaladex/security/advisories/new

Include:
- Type of issue (for example: SSRF, XSS, path traversal, secret leak, or denial of service).
- Location in source code or API endpoint.
- Reproduction steps or minimal sanitized proof-of-concept payload.
- Any suggested mitigations.

You will receive an acknowledgment within 48 hours and updates as a patch is prepared.

## Security Architecture Highlights (v0.6.0)

- **Pure Rust Safety**: The core engine enforces `#![forbid(unsafe_code)]` across the crate root.
- **Pre-Write Secret Redaction**: Inbound facts, episodes, scenes, and withdrawal metadata are scanned for API keys, Stripe prefixes (`sk_live_`, `rk_live_`, `sk_test_`, `rk_test_`), private keys, password/secret keys, and provider tokens before persistence (`422 REDACTION_BLOCKED`).
- **Durable Withdrawal & Tombstoning**: Scoped `source_ref_tombstones` and `v06_sources` persist withdrawals across restarts; retrying a tombstoned unkeyed `source_ref` fails closed with HTTP `409 SOURCE_REF_TOMBSTONED` on both batch and single ingestion routes.
- **Strict SSRF & Loopback Containment**: Upstream embedding and reranking endpoints are restricted to loopback/allowlist rules, redirects are disabled, and cloud metadata endpoints (`169.254.169.254`) are blocked. Both the Rust server and `thaladex_proxy.py` enforce loopback `Host`, `Origin`, `Sec-Fetch-Site`, and JSON `Content-Type` guards.
- **Provenance Sanitization & Bounded Resources**: Compiler output strips CR/LF in headers and escapes forged provenance markers (`CAND-008`). Request bodies, `Content-Length`, `Transfer-Encoding`, and overlap windows (`MAX_OVERLAP_CHARS = 512`) are strictly bounded.
- **Proxy Checkpoint Layout**: Store `--withdrawal-state` inside a dedicated `0700` directory (`0600` checkpoint file) owned solely by the proxy service account to mitigate local pathname races (`thaladex:proxy-checkpoint-path-race`).
- **Audit Ledger & Systemd Hardening**: Append-only SHA-256 hash-chained `folio_audit` ledger plus least-privilege systemd units (`deploy/thaladex-memory-{http,index}.service`) with `NoNewPrivileges=yes`, `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, and `PrivateDevices=yes`.
