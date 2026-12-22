# Security Policy

## Supported Versions

Thaladex provides security fixes for the latest release on `main`.

| Version | Supported |
| ------- | --------- |
| 0.6.x   | Yes       |
| 0.5.x   | Security-critical migration notes only (upgrade to 0.6.0) |
| < 0.5.0 | No        |

## Reporting a Vulnerability

Please do not open a public GitHub issue for suspected security vulnerabilities.

Report vulnerabilities privately via GitHub Private Vulnerability Reporting:
https://github.com/Gavinbombay/Thaladex/security/advisories/new

Include:
- Vulnerability class (for example, SSRF, XSS, path traversal, secret leak, or DoS).
- Affected file, endpoint, or MCP tool.
- Minimal sanitized reproduction steps (never attach live credentials or private data).

You will receive an acknowledgment within 48 hours and status updates while a fix is prepared.

## Security Architecture and Audit

- Full security architecture notes: [docs/SECURITY.md](docs/SECURITY.md)
- Latest security audit report: [AUDIT.md](AUDIT.md)
- Upgrade and snapshot rollback guide: [docs/UPGRADE-AND-ROLLBACK.md](docs/UPGRADE-AND-ROLLBACK.md)

## Local Loopback Trust Boundary

Thaladex enforces loopback-only binding (`127.0.0.1` / `::1`) in `Config::validate()` and enforces loopback `Host`, `Origin`, and `Sec-Fetch-Site` checks alongside strict `Content-Type: application/json` validation on mutating requests.

- Treat the HTTP server as a single-user local service.
- Do not expose loopback ports directly over a LAN or public interface; place an authenticating reverse proxy in front of loopback if remote access is required.
- For the context proxy (`integrations/context-proxy/thaladex_proxy.py`), keep the `--withdrawal-state` checkpoint directory (and parent chain) owned exclusively by the proxy service account with `0700` directory and `0600` file permissions. Optional `--auth-token` / `THALADEX_PROXY_AUTH_TOKEN` enables constant-time bearer auth on proxy routes.
- All write paths (episodes, facts, scenes, and withdrawal metadata) run the built-in secret redaction guard (`422 REDACTION_BLOCKED`) before persisting to SQLite.
