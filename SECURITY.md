# Security Policy

## Supported Versions

Thaladex provides security fixes for the latest release on `main`.

| Version | Supported |
| ------- | --------- |
| 0.3.x   | Yes       |
| < 0.3.0 | No        |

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
