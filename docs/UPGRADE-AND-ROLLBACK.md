# Thaladex Installation, Upgrade, and Rollback Guide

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
2. Provision `/etc/thaladex-memory/config.toml` with explicit absolute state and vault paths (`configs/v10-recommended.toml` and `deploy/thaladex-memory.toml.example` select the v1.0 Combined profile (`rerank_mode = "combined"`, `rerank_conditional_margin = 0.15`, local Cadence v2.0 reranker); `configs/v10-rust-only.toml` and `deploy/thaladex-memory-rust-only.toml.example` provide the standalone pure-Rust option; legacy v0.6 profiles remain at `configs/v06-*.toml`):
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

## Resource requirements

| Profile | CPU | RAM | Disk | GPU / NPU |
| :--- | :--- | :--- | :--- | :--- |
| Rust-heuristic HTTP profile (`configs/v10-rust-only.toml`, optional loopback `endpoints = ["http://127.0.0.1:18610/v1/embeddings"]`, `rerank_mode = "rust_heuristic"`) | 2 cores | 4 GiB | 10 GiB for state + modest vault | Optional embedding sidecar on loopback |
| True zero-sidecar CPU-only (`deploy/thaladex-memory-rust-only.toml.example`, empty `endpoints`, `rerank_mode = "rust_heuristic"`) | 2 cores | 4 GiB | 10 GiB for state + modest vault | None |
| Recommended (`configs/v10-recommended.toml` with local embeddings + optional Cadence reranker) | 4 cores | 8 GiB | 20 GiB+ state/vault | Optional: embedding host (for example `bge-small-en-v1.5`) and optional Cadence v2.0 rerank sidecar on loopback |
| Native context proxy (`serve-proxy` with `[proxy]`) | 4 cores | 8 GiB | Same as HTTP profile | Upstream chat host per `llm_endpoint` / `proxy.upstream_url` |

Systemd units set `MemoryMax=4G` as a conservative starter; raise it when indexes or payload archives exceed that footprint.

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

## Upgrading from v0.6.0 to v1.0.0-rc.1

Schema user_version stays `8`; the RC upgrades the binary and documentation contract without an in-place migration.

The **1.0.0-rc.1** name is the consolidated release track (documentation, configs, operator guides). Individual integration lanes may still ship a crate and binary that report **`0.6.1`** via `thaladex-memory --version` and `/health` until C8-L5 bumps `Cargo.toml` to `1.0.0-rc.1`. Treat the RC as the compatibility boundary in docs, not the semver string on the binary, when they differ.

1. Stop the running service cleanly so SQLite checkpoints the WAL:
   ```bash
   sudo systemctl stop thaladex-memory-http.service
   ```
2. Back up the binary, config, and state directory. Prefer an online SQLite snapshot while the service is stopped:
   ```bash
   sudo cp -a /usr/local/bin/thaladex-memory /usr/local/bin/thaladex-memory.v060.bak
   sudo install -d -m 0750 -o thaladex-memory -g thaladex-memory /var/backups/thaladex-memory
   sudo -u thaladex-memory sqlite3 /var/lib/thaladex-memory/state/memory_layers.sqlite \
     "VACUUM INTO '/var/backups/thaladex-memory/memory-v060-$(date -u +%Y%m%dT%H%M%SZ).sqlite3';"
   sha256sum /var/backups/thaladex-memory/memory-v060-*.sqlite3
   sudo cp -a /var/lib/thaladex-memory /var/lib/thaladex-memory.v060.bak
   ```
   The `VACUUM INTO` file is a portable logical snapshot of the committed database. Retain `-wal` / `-shm` copies only when you also need the exact pre-checkpoint WAL bytes; otherwise rely on the vacuumed snapshot plus a graceful stop.
3. Install the `1.0.0-rc.1` binary (or build from tag) and refresh systemd units if they changed:
   ```bash
   sudo install -m 0755 target/release/thaladex-memory /usr/local/bin/thaladex-memory
   sudo install -m 0644 deploy/thaladex-memory-http.service /etc/systemd/system/thaladex-memory-http.service
   sudo install -m 0644 deploy/thaladex-memory-index.service /etc/systemd/system/thaladex-memory-index.service
   sudo systemctl daemon-reload
   ```
4. Reconcile config toward v1.0 profiles (`configs/v10-recommended.toml` or `configs/v10-rust-only.toml`). Loopback `bind` is mandatory. Native Rust context proxy uses `serve-proxy` with an explicit `[proxy]` block (see `docs/V10-CONTRACTS.md`).
5. Start and verify:
   ```bash
   sudo systemctl start thaladex-memory-http.service
   curl -fsS http://127.0.0.1:18640/health
   sudo -u thaladex-memory /usr/local/bin/thaladex-memory /etc/thaladex-memory/config.toml verify-ledger
   /usr/local/bin/thaladex-memory --version
   ```
6. Optional user-space install for developers (no root):
   ```bash
   scripts/install-local.sh --bin target/release/thaladex-memory --init-config
   ```

## Rolling Back from v1.0.0-rc.1 to v0.6.0

Rolling back requires restoring the pre-upgrade binary **and** state snapshot taken before the RC wrote new data.

1. Stop the RC service cleanly:
   ```bash
   sudo systemctl stop thaladex-memory-http.service
   ```
2. Restore the v0.6.0 binary and state tree:
   ```bash
   sudo cp -a /usr/local/bin/thaladex-memory.v060.bak /usr/local/bin/thaladex-memory
   sudo rm -rf /var/lib/thaladex-memory
   sudo cp -a /var/lib/thaladex-memory.v060.bak /var/lib/thaladex-memory
   sudo chown -R thaladex-memory:thaladex-memory /var/lib/thaladex-memory
   ```
   Alternatively, restore only the database from `VACUUM INTO` backup after clearing `state/`:
   ```bash
   sudo systemctl stop thaladex-memory-http.service
   sudo rm -f /var/lib/thaladex-memory/state/memory_layers.sqlite*
   sudo -u thaladex-memory sqlite3 /var/lib/thaladex-memory/state/memory_layers.sqlite \
     ".restore '/var/backups/thaladex-memory/memory-v060-YYYYMMDDTHHMMSSZ.sqlite3'"
   sudo -u thaladex-memory sqlite3 /var/lib/thaladex-memory/state/memory_layers.sqlite 'PRAGMA integrity_check;'
   ```
3. If the RC release was deployed from git, revert the merge commit on the packaging branch (adjust SHA):
   ```bash
   git revert -m 1 <merge_commit_sha>
   ```
4. Restart v0.6.0 and verify:
   ```bash
   sudo systemctl start thaladex-memory-http.service
   curl -fsS http://127.0.0.1:18640/health
   sudo -u thaladex-memory /usr/local/bin/thaladex-memory /etc/thaladex-memory/config.toml verify-ledger
   ```

Post-restore writes made only under the RC binary are absent from the v0.6.0 snapshot; replay them from external journals if required.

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
