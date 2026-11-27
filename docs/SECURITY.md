# Security Policy: Thaladex

## Supported Versions

Thaladex maintains security support on the main development branch.

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Reporting a Vulnerability

If you discover a security vulnerability in Thaladex, please report it responsibly rather than opening a public issue.

Please send details to:
`security@thaladex.app`

Include:
- Type of issue (e.g. SSRF, XSS, secret leak, denial of service).
- Location in source code or API endpoint.
- Reproduction steps or proof-of-concept payload.
- Any suggested mitigations.

You will receive an acknowledgment within 48 hours and updates as a patch is prepared.

## Security Architecture Highlights

- Pure Rust Safety: The core engine enforces `#![forbid(unsafe_code)]`.
- Pre-Write Secret Redaction: Inbound facts and episodes are scanned for API keys, private keys, and provider tokens before persistence.
- Strict SSRF Containment: Upstream embedding and reranking endpoints are restricted to loopback by default. Cloud metadata endpoints (`169.254.169.254`) are blocked.
- Bounded Resources: Inbound request bodies are strictly bounded at 2 MB, and request handling is metered by concurrent semaphores and timeouts.
- Defense in Depth: Embedded UI routes enforce strict Content-Security-Policy and framing defenses.
