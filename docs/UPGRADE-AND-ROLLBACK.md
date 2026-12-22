# Thaladex v0.6 Installation, Upgrade, and Rollback Guide

## Durability Contract

Thaladex uses SQLite in WAL mode with `synchronous=NORMAL` and runs an explicit `PRAGMA wal_checkpoint(TRUNCATE)` on graceful shutdown (`SIGINT`/`SIGTERM` in `serve-http`, clean exit in `serve` and `index`).

- **Process crash (`SIGKILL`)**: Committed writes survive process termination in the OS page cache and WAL (verified by SIGKILL recovery tests).
- **Host power loss**: `synchronous=NORMAL` does not guarantee zero-loss durability across sudden host power loss; operators requiring power-loss durability should configure filesystem/UPS protection or run explicit checkpoints.

## Fresh Systemd Installation

The shipped units (`deploy/thaladex-memory-http.service` and `deploy/thaladex-memory-index.service`) run as a dedicated least-privilege system account (`thaladex-memory`), bind strictly to loopback, and enforce `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, `PrivateDevices=yes`, `NoNewPrivileges=yes`, and `WorkingDirectory=/var/lib/thaladex-memory`.

1. Provision the dedicated `thaladex-memory` service user and group:
   ```bash
   sudo systemd-sysusers deploy/thaladex-memory.sysusers
   # Equivalent without systemd-sysusers:
   # sudo useradd --system --no-create-home --home-dir /var/lib/thaladex-memory --shell /usr/sbin/nologin thaladex-memory
   ```
2. Provision `/etc/thaladex-memory/config.toml` with explicit absolute state and vault paths (`configs/v06-recommended.toml` and `deploy/thaladex-memory.toml.example` select the v0.6 Combined profile (`rerank_mode = "combined"`, `rerank_conditional_margin = 0.15`, local Cadence v2.0 reranker); `configs/v06-rust-only.toml` and `deploy/thaladex-memory-rust-only.toml.example` provide the standalone pure-Rust option):
   ```bash
   sudo install -d -m 0750 -o root -g thaladex-memory /etc/thaladex-memory
   sudo install -m 0640 -o root -g thaladex-memory deploy/thaladex-memory.toml.example /etc/thaladex-memory/config.toml
   ```
   Using absolute paths (`vault_root = "/var/lib/thaladex-memory/vault"`, `state_root = "/var/lib/thaladex-memory/state"`) ensures both systemd services and interactive CLI invocations (such as `verify-ledger` run from `/`) resolve the exact same store. Relative paths (`./vault`, `./state`) also work under systemd because both shipped units set `WorkingDirectory=/var/lib/thaladex-memory` alongside `StateDirectory=thaladex-memory`.
3. Install the binary and staged unit files (note positional config path, no `--config` flag):
   ```bash
   sudo install -m 0755 target/release/thaladex-memory /usr/local/bin/thaladex-memory
   sudo install -m 0644 deploy/thaladex-memory-http.service /etc/systemd/system/thaladex-memory-http.service
   sudo install -m 0644 deploy/thaladex-memory-index.service /etc/systemd/system/thaladex-memory-index.service
   sudo systemctl daemon-reload
   sudo systemctl enable --now thaladex-memory-http.service
   ```
4. Verify service status, health, vault indexing, and ledger integrity:
   ```bash
   systemctl status thaladex-memory-http.service
   curl -fsS http://127.0.0.1:18640/health
   sudo systemctl start thaladex-memory-index.service
   sudo -u thaladex-memory /usr/local/bin/thaladex-memory /etc/thaladex-memory/config.toml verify-ledger
   ```

> Note for existing custom/legacy deployments: hosts running a legacy configuration path (such as `/etc/thaladex/config.json` in MCP `serve` mode under a local user) must keep their existing config path or explicitly reconcile `ExecStart` in their unit file rather than assuming `/etc/thaladex-memory/config.toml`.

## Upgrading from v0.5.x to v0.6.0

1. Stop the running service cleanly so SQLite checkpoints the WAL:
   ```bash
   sudo systemctl stop thaladex-memory-http.service
   ```
2. Back up the existing binary and state directory (preserving ownership and permissions) before upgrading:
   ```bash
   sudo cp -a /usr/local/bin/thaladex-memory /usr/local/bin/thaladex-memory.v05.bak
   sudo cp -a /var/lib/thaladex-memory /var/lib/thaladex-memory.v05.bak
   ```
3. Ensure the `thaladex-memory` account and `/etc/thaladex-memory/config.toml` exist (steps 1 and 2 of Fresh Systemd Installation), then install the `0.6.0` binary and updated systemd units:
   ```bash
   sudo install -m 0755 target/release/thaladex-memory /usr/local/bin/thaladex-memory
   sudo install -m 0644 deploy/thaladex-memory-http.service /etc/systemd/system/thaladex-memory-http.service
   sudo install -m 0644 deploy/thaladex-memory-index.service /etc/systemd/system/thaladex-memory-index.service
   sudo systemctl daemon-reload
   sudo systemctl start thaladex-memory-http.service
   ```
4. Verify health, retrieval, and ledger integrity:
   ```bash
   curl -fsS http://127.0.0.1:18640/health
   sudo -u thaladex-memory /usr/local/bin/thaladex-memory /etc/thaladex-memory/config.toml verify-ledger
   ```

## Rolling Back to v0.5.x

**Important rollback boundary**: In-place downgrade of an upgraded v0.6 database without restoring the pre-upgrade snapshot backup is **not supported**. Although v0.5.1 and v0.6.0 share `MEMORY_SCHEMA_VERSION = 8` (and future schema version bumps fail closed with `unsupported newer memory schema`), v0.5.x binaries ignore v0.6 side tables (`v06_sources`, `event_tombstones`, `source_ref_tombstones`, `event_identities`) and could silently resurface withdrawn sources. Post-backup writes are not present in the pre-upgrade snapshot and require external ordered journal replay if recovery is needed (see `docs/V06-QUALIFICATION.md`).

1. Stop the v0.6 service cleanly:
   ```bash
   sudo systemctl stop thaladex-memory-http.service
   ```
2. Restore the backed-up binary and state directory while preserving `thaladex-memory` ownership:
   ```bash
   sudo cp -a /usr/local/bin/thaladex-memory.v05.bak /usr/local/bin/thaladex-memory
   sudo rm -rf /var/lib/thaladex-memory
   sudo cp -a /var/lib/thaladex-memory.v05.bak /var/lib/thaladex-memory
   sudo chown -R thaladex-memory:thaladex-memory /var/lib/thaladex-memory
   ```
3. Restart and verify health and ledger integrity:
   ```bash
   sudo systemctl start thaladex-memory-http.service
   curl -fsS http://127.0.0.1:18640/health
   sudo -u thaladex-memory /usr/local/bin/thaladex-memory /etc/thaladex-memory/config.toml verify-ledger
   ```
