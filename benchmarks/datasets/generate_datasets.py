#!/usr/bin/env python3
"""Deterministic fixture generator for the Thaladex benchmark suite.

Generates four JSON datasets under benchmarks/datasets/ using Python stdlib only:
  1. track1_multihop.json         (LoCoMo-style multi-hop vault + conversational memory recall)
  2. track2_bitemporal.json       (LongMemEval-style bi-temporal updates, supersession, consolidation)
  3. track3_lexical_erasure.json  (Exact identifiers vs semantic paraphrases + rerank disambiguation)
  4. track4_abstention.json       (why_empty root-cause diagnostics + scale benchmark config)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DATASET_DIR = Path(__file__).resolve().parent


def build_track1_multihop() -> dict[str, Any]:
    """Track 1: Multi-hop Vault PPR (1-hop, 2-hop, 3-hop) + entity-linked Memory recall."""
    vault_pages: list[dict[str, str]] = []

    chains = [
        {
            "id": "chain_a",
            "query": "telemetry intake collector alpha",
            "seed_path": "ops/chain_a_seed.md",
            "seed_text": (
                "# Telemetry Intake Collector Alpha\n\n"
                "The telemetry intake collector alpha ingests structured health frames from edge daemons.\n"
                "Downstream routing is documented in [[ops/chain_a_hop1]].\n"
            ),
            "hop1_path": "ops/chain_a_hop1.md",
            "hop1_text": (
                "# Ring Buffer Staging Relay\n\n"
                "Staging relays smooth bursty traffic into fixed 64 MiB ring segments.\n"
                "Cold compaction settings are kept in [[ops/chain_a_hop2]].\n"
            ),
            "hop2_path": "ops/chain_a_hop2.md",
            "hop2_text": (
                "# Parquet Compaction Manifest\n\n"
                "Nightly column compaction rolls closed segments into zstd-compressed archives.\n"
                "Disaster recovery verification lives in [[ops/chain_a_hop3]].\n"
            ),
            "hop3_path": "ops/chain_a_hop3.md",
            "hop3_text": (
                "# Checksum Audit Vault Sentinel\n\n"
                "Every closed archive is verified with SHA-256 digests and recorded on cold storage.\n"
            ),
        },
        {
            "id": "chain_b",
            "query": "nvme mirror resilver bravo",
            "seed_path": "ops/chain_b_seed.md",
            "seed_text": (
                "# NVMe Mirror Resilver Bravo\n\n"
                "The nvme mirror resilver bravo procedure tracks degraded solid-state array rebuilds.\n"
                "Controller queue parameters are detailed in [[ops/chain_b_hop1]].\n"
            ),
            "hop1_path": "ops/chain_b_hop1.md",
            "hop1_text": (
                "# Submission Queue Depth Governor\n\n"
                "Throttle background scrubs to queue depth 16 whenever foreground latency spikes.\n"
                "Power-state firmware rules are described in [[ops/chain_b_hop2]].\n"
            ),
            "hop2_path": "ops/chain_b_hop2.md",
            "hop2_text": (
                "# Autonomous Power State Guard\n\n"
                "Disable deep link sleep states on dual-lane riser slots during sustained writes.\n"
                "Thermal chassis airflow targets are in [[ops/chain_b_hop3]].\n"
            ),
            "hop3_path": "ops/chain_b_hop3.md",
            "hop3_text": (
                "# Chassis Intake Fan Curve Policy\n\n"
                "Maintain minimum 45 percent intake RPM whenever storage bays exceed 58 Celsius.\n"
            ),
        },
        {
            "id": "chain_c",
            "query": "loopback edge ingress charlie",
            "seed_path": "ops/chain_c_seed.md",
            "seed_text": (
                "# Loopback Edge Ingress Charlie\n\n"
                "Loopback edge ingress charlie terminates local TLS routes for internal dashboards.\n"
                "Certificate renewal hooks are tracked in [[ops/chain_c_hop1]].\n"
            ),
            "hop1_path": "ops/chain_c_hop1.md",
            "hop1_text": (
                "# Automated ACME Renewal Daemon\n\n"
                "Certificates rotate 30 days before expiry using DNS-01 validation challenges.\n"
                "Reverse proxy header hardening is listed in [[ops/chain_c_hop2]].\n"
            ),
            "hop2_path": "ops/chain_c_hop2.md",
            "hop2_text": (
                "# Strict Transport Header Profile\n\n"
                "Enforce Content-Security-Policy, nosniff, and DENY framing on all management routes.\n"
                "Incident escalation contacts are listed in [[ops/chain_c_hop3]].\n"
            ),
            "hop3_path": "ops/chain_c_hop3.md",
            "hop3_text": (
                "# On-Call Escalation Roster\n\n"
                "Primary security responder handles certificate or header regression alerts within 15 minutes.\n"
            ),
        },
        {
            "id": "chain_d",
            "query": "scheduler quota arbitrator delta",
            "seed_path": "ops/chain_d_seed.md",
            "seed_text": (
                "# Scheduler Quota Arbitrator Delta\n\n"
                "The scheduler quota arbitrator delta caps concurrent GPU jobs per tenant namespace.\n"
                "Preemption grace windows are defined in [[ops/chain_d_hop1]].\n"
            ),
            "hop1_path": "ops/chain_d_hop1.md",
            "hop1_text": (
                "# Graceful Checkpoint Drain Window\n\n"
                "Workers receive a 90-second drain signal before checkpoint flush and slot release.\n"
                "Artifact staging quotas are documented in [[ops/chain_d_hop2]].\n"
            ),
            "hop2_path": "ops/chain_d_hop2.md",
            "hop2_text": (
                "# Ephemeral Scratch Cleanup Policy\n\n"
                "Temporary staging tarballs expire after 6 hours and are unlinked atomically.\n"
                "Ledger reconciliation rules are in [[ops/chain_d_hop3]].\n"
            ),
            "hop3_path": "ops/chain_d_hop3.md",
            "hop3_text": (
                "# Compute Unit Ledger Audit\n\n"
                "Reconcile session duration receipts against the daily budget ledger every midnight UTC.\n"
            ),
        },
    ]

    for c in chains:
        vault_pages.append({"path": c["seed_path"], "content": c["seed_text"]})
        vault_pages.append({"path": c["hop1_path"], "content": c["hop1_text"]})
        vault_pages.append({"path": c["hop2_path"], "content": c["hop2_text"]})
        vault_pages.append({"path": c["hop3_path"], "content": c["hop3_text"]})

    vault_pages.append(
        {
            "path": "ops/legacy_backup_v1.md",
            "content": (
                "---\nstatus: superseded\nsuperseded_by: ops/modern_backup_v2.md\n---\n"
                "# Legacy Backup Procedure V1\n\n"
                "Manual rsync snapshots run every Sunday over SSH.\n"
            ),
        }
    )
    vault_pages.append(
        {
            "path": "ops/modern_backup_v2.md",
            "content": (
                "---\nstatus: active\nsupersedes: ops/legacy_backup_v1.md\n---\n"
                "# Modern Incremental Backup V2\n\n"
                "Encrypted incremental snapshots run hourly with automated restore verification.\n"
            ),
        }
    )

    distractor_topics = [
        ("docs/distractor_01.md", "Kitchen Inventory Log", "Coffee beans, oat milk, ceramic mugs, and kettle descaling schedule."),
        ("docs/distractor_02.md", "Garden Irrigation Notes", "Drip line timers run at 06:00 for tomatoes, basil, and rosemary beds."),
        ("docs/distractor_03.md", "Bicycle Maintenance Checklist", "Degrease chain every 300 km and inspect brake pad wear indicators."),
        ("docs/distractor_04.md", "Acoustic Panel Placement", "Mount broadband foam absorbers at first reflection points in studio."),
        ("docs/distractor_05.md", "Sourdough Fermentation Guide", "Bulk ferment at 24 Celsius for 4 hours with three coil folds."),
        ("docs/distractor_06.md", "Astronomy Binocular Targets", "Pleiades, Orion Nebula, and Andromeda Galaxy are clear in autumn skies."),
        ("docs/distractor_07.md", "Woodworking Joinery Notes", "Cut mortise and tenon joints with 0.2 mm glue clearance."),
        ("docs/distractor_08.md", "Hiking Pack Weight List", "Ultralight tarp, titanium stove, water filter, and merino base layer."),
        ("docs/distractor_09.md", "Vinyl Turntable Calibration", "Set tracking force to 1.8 grams and align cartridge overhang."),
        ("docs/distractor_10.md", "Aquarium Nitrogen Cycle", "Monitor ammonia, nitrite, and nitrate weekly before adding tetras."),
    ]
    for path, title, body in distractor_topics:
        vault_pages.append({"path": path, "content": f"# {title}\n\n{body}\n"})

    episodes: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    memory_queries: list[dict[str, Any]] = []

    project_threads = [
        {
            "project": "Project Helion",
            "host": "Cluster Borealis",
            "setting_pred": "io_scheduler",
            "setting_val": "kyber-v2-tuned",
            "owner": "Mina Patel",
            "port": "19401",
            "layer": "agent_memory",
            "corpus": "locomo-ops",
        },
        {
            "project": "Project Solis",
            "host": "Cluster Hyperion",
            "setting_pred": "cache_policy",
            "setting_val": "writeback-crc32",
            "owner": "Devon Brooks",
            "port": "19402",
            "layer": "agent_memory",
            "corpus": "locomo-ops",
        },
        {
            "project": "Project Nereid",
            "host": "Cluster Calypso",
            "setting_pred": "compression_codec",
            "setting_val": "zstd-level-6",
            "owner": "Tessa Lind",
            "port": "19403",
            "layer": "episodic",
            "corpus": "locomo-ops",
        },
        {
            "project": "Project Vesper",
            "host": "Cluster Oberon",
            "setting_pred": "tls_cipher_suite",
            "setting_val": "chacha20-poly1305",
            "owner": "Kenji Sato",
            "port": "19404",
            "layer": "semantic",
            "corpus": "locomo-ops",
        },
        {
            "project": "Project Thalassa",
            "host": "Cluster Triton",
            "setting_pred": "wal_checkpoint_pages",
            "setting_val": "4096-pages-sync",
            "owner": "Nora Alvarez",
            "port": "19405",
            "layer": "knowledge_base",
            "corpus": "locomo-ops",
        },
        {
            "project": "Project Kestrel",
            "host": "Cluster Enceladus",
            "setting_pred": "fan_floor_pct",
            "setting_val": "48-percent-min",
            "owner": "Omar Farooq",
            "port": "19406",
            "layer": "procedural",
            "corpus": "locomo-ops",
        },
    ]

    for idx, t in enumerate(project_threads, start=1):
        ep_a = f"ep_{idx}_s1"
        ep_b = f"ep_{idx}_s2"
        ep_c = f"ep_{idx}_s3"
        ep_d = f"ep_{idx}_s4"
        episodes.extend(
            [
                {
                    "ref": ep_a,
                    "layer": t["layer"],
                    "corpus": t["corpus"],
                    "title": f"Session 1 planning for {t['project']}",
                    "content": f"Kickoff notes: {t['project']} is scheduled to deploy onto {t['host']}.",
                    "source": "session-1",
                },
                {
                    "ref": ep_b,
                    "layer": t["layer"],
                    "corpus": t["corpus"],
                    "title": f"Session 2 infrastructure tuning for {t['host']}",
                    "content": f"Hardware tuning confirmed {t['host']} requires {t['setting_pred']} set to {t['setting_val']}.",
                    "source": "session-2",
                },
                {
                    "ref": ep_c,
                    "layer": t["layer"],
                    "corpus": t["corpus"],
                    "title": f"Session 3 ownership handoff for {t['project']}",
                    "content": f"Operational ownership of {t['project']} transitioned to lead engineer {t['owner']}.",
                    "source": "session-3",
                },
                {
                    "ref": ep_d,
                    "layer": t["layer"],
                    "corpus": t["corpus"],
                    "title": f"Session 4 telemetry port allocation for {t['host']}",
                    "content": f"Metrics exporter on {t['host']} listens on loopback port {t['port']}.",
                    "source": "session-4",
                },
            ]
        )

        facts.extend(
            [
                {
                    "ref": f"fact_{idx}_deploy",
                    "episode_ref": ep_a,
                    "statement": f"{t['project']} deploys on {t['host']}.",
                    "subject": t["project"],
                    "predicate": "deploys_on",
                    "object": t["host"],
                    "confidence": 0.95,
                },
                {
                    "ref": f"fact_{idx}_setting",
                    "episode_ref": ep_b,
                    "statement": f"{t['host']} requires {t['setting_pred']} set to {t['setting_val']}.",
                    "subject": t["host"],
                    "predicate": t["setting_pred"],
                    "object": t["setting_val"],
                    "confidence": 0.96,
                },
                {
                    "ref": f"fact_{idx}_owner",
                    "episode_ref": ep_c,
                    "statement": f"{t['project']} lead maintainer is {t['owner']}.",
                    "subject": t["project"],
                    "predicate": "lead_maintainer",
                    "object": t["owner"],
                    "confidence": 0.92,
                },
                {
                    "ref": f"fact_{idx}_port",
                    "episode_ref": ep_d,
                    "statement": f"{t['host']} metrics endpoint uses port {t['port']}.",
                    "subject": t["host"],
                    "predicate": "metrics_port",
                    "object": t["port"],
                    "confidence": 0.94,
                },
                {
                    "ref": f"fact_{idx}_audit",
                    "episode_ref": ep_c,
                    "statement": f"{t['owner']} approves quarterly compliance reviews for {t['project']}.",
                    "subject": t["owner"],
                    "predicate": "approves_reviews",
                    "object": t["project"],
                    "confidence": 0.90,
                },
                {
                    "ref": f"fact_{idx}_backup",
                    "episode_ref": ep_b,
                    "statement": f"{t['host']} snapshots replicate hourly to cold vault.",
                    "subject": t["host"],
                    "predicate": "snapshot_schedule",
                    "object": "hourly-cold-vault",
                    "confidence": 0.91,
                },
            ]
        )

        memory_queries.append(
            {
                "id": f"mem_direct_{idx}",
                "kind": "memory",
                "hop_requirement": 1,
                "category": "multi_session_direct",
                "query": f"{t['project']} lead maintainer",
                "layer": t["layer"],
                "corpus": t["corpus"],
                "expected_substrings": [t["owner"]],
                "relevant_substrings": {t["owner"]: 3, t["host"]: 1},
            }
        )
        memory_queries.append(
            {
                "id": f"mem_2hop_{idx}",
                "kind": "memory",
                "hop_requirement": 2,
                "category": "entity_graph_2hop",
                "query": f"{t['project']} deploys",
                "layer": t["layer"],
                "corpus": t["corpus"],
                "expected_substrings": [t["setting_val"]],
                "relevant_substrings": {t["setting_val"]: 3, t["host"]: 2, t["port"]: 1},
            }
        )

    vault_queries: list[dict[str, Any]] = []
    for c in chains:
        vault_queries.append(
            {
                "id": f"vault_chain_{c['id']}",
                "kind": "vault",
                "hop_requirement": 3,
                "category": "vault_full_chain",
                "query": c["query"],
                "expected_paths": [c["seed_path"], c["hop1_path"], c["hop2_path"], c["hop3_path"]],
                "expected_2hop_path": c["hop2_path"],
                "expected_3hop_path": c["hop3_path"],
                "relevant_paths": {
                    c["seed_path"]: 3,
                    c["hop1_path"]: 2,
                    c["hop2_path"]: 2,
                    c["hop3_path"]: 2,
                },
            }
        )
        vault_queries.append(
            {
                "id": f"vault_2hop_{c['id']}",
                "kind": "vault",
                "hop_requirement": 2,
                "category": "vault_2hop_target",
                "query": c["query"],
                "expected_paths": [c["hop2_path"]],
                "expected_2hop_path": c["hop2_path"],
                "relevant_paths": {c["hop2_path"]: 3, c["hop1_path"]: 1, c["seed_path"]: 1},
            }
        )
        vault_queries.append(
            {
                "id": f"vault_3hop_{c['id']}",
                "kind": "vault",
                "hop_requirement": 3,
                "category": "vault_3hop_target",
                "query": c["query"],
                "expected_paths": [c["hop3_path"]],
                "expected_3hop_path": c["hop3_path"],
                "relevant_paths": {c["hop3_path"]: 3, c["hop2_path"]: 1, c["seed_path"]: 1},
            }
        )

    return {
        "track": "track1_multihop",
        "description": "LoCoMo-style multi-hop Vault PPR (1/2/3-hop) and multi-session entity-linked Memory recall.",
        "vault_pages": vault_pages,
        "episodes": episodes,
        "facts": facts,
        "queries": vault_queries + memory_queries,
    }


def build_track2_bitemporal() -> dict[str, Any]:
    """Track 2: LongMemEval-style bi-temporal knowledge updates, supersession, and consolidation."""
    t1 = "2026-01-15T00:00:00Z"
    t2 = "2026-06-15T00:00:00Z"
    t3 = "2026-11-15T00:00:00Z"

    as_of_t1 = "2026-03-01T00:00:00Z"
    as_of_t2 = "2026-08-01T00:00:00Z"

    specs = [
        {
            "mode": "explicit_supersede",
            "subject": "Warp GPU Node",
            "predicate": "power_limit_watts",
            "query": "Warp GPU Node power limit watts",
            "vals": ["175W-stock", "140W-mid", "125W-final"],
            "layer": "procedural",
            "corpus": "bitemp-fleet",
        },
        {
            "mode": "explicit_supersede",
            "subject": "Echo Render Host",
            "predicate": "blender_release",
            "query": "Echo Render Host blender release",
            "vals": ["blender-4.2.1", "blender-4.4.0", "blender-4.5.16-lts"],
            "layer": "knowledge_base",
            "corpus": "bitemp-fleet",
        },
        {
            "mode": "explicit_supersede",
            "subject": "Beacon Edge Proxy",
            "predicate": "tls_profile",
            "query": "Beacon Edge Proxy tls profile",
            "vals": ["tls-1.2-compat", "tls-1.3-hybrid", "tls-1.3-strict-acme"],
            "layer": "procedural",
            "corpus": "bitemp-fleet",
        },
        {
            "mode": "explicit_supersede",
            "subject": "Diffuser Router",
            "predicate": "job_timeout_cap",
            "query": "Diffuser Router job timeout cap",
            "vals": ["1800s-initial", "5400s-extended", "21600s-longrun"],
            "layer": "semantic",
            "corpus": "bitemp-fleet",
        },
        {
            "mode": "auto_supersede",
            "subject": "A15 Worker",
            "predicate": "idle_reenroll_seconds",
            "query": "A15 Worker idle reenroll seconds",
            "vals": ["60s-aggressive", "120s-balanced", "180s-gamer-guard"],
            "layer": "procedural",
            "corpus": "bitemp-fleet",
        },
        {
            "mode": "auto_supersede",
            "subject": "Colab G4 Lane",
            "predicate": "compute_unit_floor",
            "query": "Colab G4 Lane compute unit floor",
            "vals": ["50-cu-trial", "100-cu-staging", "200-cu-hard-floor"],
            "layer": "procedural",
            "corpus": "bitemp-fleet",
        },
        {
            "mode": "consolidate",
            "subject": "Streamline Vault",
            "predicate": "embedding_model",
            "query": "Streamline Vault embedding model",
            "vals": ["minilm-l6-v2", "nomic-embed-v1", "bge-small-en-v1.5"],
            "layer": "knowledge_base",
            "corpus": "bitemp-fleet",
        },
        {
            "mode": "consolidate",
            "subject": "NUC Controller",
            "predicate": "backup_cadence",
            "query": "NUC Controller backup cadence",
            "vals": ["weekly-manual", "daily-cron", "hourly-wal-snapshot"],
            "layer": "agent_memory",
            "corpus": "bitemp-fleet",
        },
    ]

    episodes: list[dict[str, Any]] = [
        {
            "ref": f"ep_bitemp_{layer}",
            "layer": layer,
            "corpus": "bitemp-fleet",
            "title": f"Bi-temporal configuration timeline ({layer})",
            "content": f"Chronological configuration records for {layer} across 2026.",
            "source": "bitemporal-bench",
        }
        for layer in ["procedural", "knowledge_base", "semantic", "agent_memory"]
    ]

    facts: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []

    for idx, s in enumerate(specs, start=1):
        ep_ref = f"ep_bitemp_{s['layer']}"
        f_refs = [f"bt_{idx}_t1", f"bt_{idx}_t2", f"bt_{idx}_t3"]
        times = [t1, t2, t3]
        for step_i, (f_ref, ts, val) in enumerate(zip(f_refs, times, s["vals"])):
            rec: dict[str, Any] = {
                "ref": f_ref,
                "episode_ref": ep_ref,
                "mode": s["mode"],
                "statement": f"{s['subject']} {s['predicate']} is {val}.",
                "subject": s["subject"],
                "predicate": s["predicate"],
                "object": val,
                "valid_from": ts,
                "confidence": 0.95,
            }
            if s["mode"] == "explicit_supersede" and step_i > 0:
                rec["supersedes_ref"] = f_refs[step_i - 1]
            elif s["mode"] == "auto_supersede" and step_i > 0:
                rec["auto_supersede"] = True
            facts.append(rec)

        queries.append(
            {
                "id": f"bt_q{idx}_t1",
                "mode": s["mode"],
                "horizon": "T1",
                "query": s["query"],
                "layer": s["layer"],
                "corpus": s["corpus"],
                "as_of": as_of_t1,
                "expected_value": s["vals"][0],
                "stale_values": [s["vals"][1], s["vals"][2]],
            }
        )
        queries.append(
            {
                "id": f"bt_q{idx}_t2",
                "mode": s["mode"],
                "horizon": "T2",
                "query": s["query"],
                "layer": s["layer"],
                "corpus": s["corpus"],
                "as_of": as_of_t2,
                "expected_value": s["vals"][1],
                "stale_values": [s["vals"][0], s["vals"][2]],
            }
        )
        queries.append(
            {
                "id": f"bt_q{idx}_current",
                "mode": s["mode"],
                "horizon": "T3_current",
                "query": s["query"],
                "layer": s["layer"],
                "corpus": s["corpus"],
                "as_of": None,
                "expected_value": s["vals"][2],
                "stale_values": [s["vals"][0], s["vals"][1]],
            }
        )

    return {
        "track": "track2_bitemporal",
        "description": "LongMemEval-style bi-temporal updates across 3 time horizons with explicit supersession, auto_supersede, and contradiction consolidation.",
        "episodes": episodes,
        "facts": facts,
        "queries": queries,
    }


def build_track3_lexical_erasure() -> dict[str, Any]:
    """Track 3: Exact identifiers (UUIDs, SHAs, kernel flags, error codes) + semantic paraphrases + rerank."""
    vault_pages: list[dict[str, str]] = []
    episodes: list[dict[str, Any]] = [
        {
            "ref": "ep_lex_exact",
            "layer": "agent_memory",
            "corpus": "lex-stress",
            "title": "Exact identifier incident records",
            "content": "Diagnostic records containing exact UUIDs, commit SHAs, kernel flags, and error codes.",
            "source": "lex-bench",
        },
        {
            "ref": "ep_lex_semantic",
            "layer": "knowledge_base",
            "corpus": "lex-stress",
            "title": "Descriptive operational guidance",
            "content": "Prose guidance describing failure symptoms using distinct terminology from user queries.",
            "source": "lex-bench",
        },
    ]
    facts: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []

    exact_cases = [
        ("uuid", "7f4c9a12-8b3d-4e91-a6c0-9d2f5b1e8a43", "Snapshot manifest 7f4c9a12-8b3d-4e91-a6c0-9d2f5b1e8a43 tracks nightly archive integrity."),
        ("uuid", "b31e08d4-5c2a-49f7-81de-3a6c90e4b712", "Lease correlation id b31e08d4-5c2a-49f7-81de-3a6c90e4b712 belongs to worker pool west."),
        ("uuid", "e82a7c19-1d4b-4a03-9f61-5c0e8b2d4a90", "Audit receipt e82a7c19-1d4b-4a03-9f61-5c0e8b2d4a90 verified clean after schema migration."),
        ("uuid", "3d90f4a1-6e72-4c88-b215-7e1a4c9f0d63", "Replication checkpoint 3d90f4a1-6e72-4c88-b215-7e1a4c9f0d63 completed with zero drift."),
        ("uuid", "9a54c1e8-2b6f-4d30-a847-1f3b6e8c2d51", "Artifact bundle 9a54c1e8-2b6f-4d30-a847-1f3b6e8c2d51 passed SHA-256 verification."),
        ("uuid", "6c18b3f5-9a40-4e27-8d52-4b9a7c0e3f18", "Job dispatch token 6c18b3f5-9a40-4e27-8d52-4b9a7c0e3f18 ran on GPU slot zero."),
        ("commit_sha", "c91a4f7e2d0b", "Commit c91a4f7e2d0b fixed deadlock in cross-process query permit acquisition."),
        ("commit_sha", "8e31b7d4a59c", "Commit 8e31b7d4a59c added directory-relative open semantics for path traversal defense."),
        ("commit_sha", "4b7d20e9f13a", "Commit 4b7d20e9f13a enabled WAL checkpoint batching on SQLite memory store."),
        ("kernel_flag", "amd_iommu=on", "Boot parameter amd_iommu=on is required alongside passthrough mode for stable PCIe DMA."),
        ("kernel_flag", "pcie_aspm=off", "Boot parameter pcie_aspm=off eliminates NVMe link drop events on dual-GPU risers."),
        ("kernel_flag", "nvme_core.default_ps_max_latency_us=0", "Setting nvme_core.default_ps_max_latency_us=0 prevents autonomous NVMe sleep timeouts."),
        ("error_code", "ERR_CUDA_OOM_0x8007000E", "Error code ERR_CUDA_OOM_0x8007000E indicates device allocator fragmentation during batch inference."),
        ("error_code", "E_RAFT_QUORUM_SPLIT_409", "Error code E_RAFT_QUORUM_SPLIT_409 triggers read-only fencing until leader election converges."),
        ("error_code", "ERR_NVME_RESET_TIMEOUT_504", "Error code ERR_NVME_RESET_TIMEOUT_504 requires link retrain and queue flush recovery."),
    ]

    for idx, (cat, token, text) in enumerate(exact_cases, start=1):
        path = f"lex/exact_{idx:02d}_{cat}.md"
        vault_pages.append({"path": path, "content": f"# Record {idx:02d} ({cat})\n\n{text}\n"})
        facts.append(
            {
                "ref": f"lex_exact_{idx:02d}",
                "episode_ref": "ep_lex_exact",
                "statement": text,
                "confidence": 0.95,
            }
        )
        queries.append(
            {
                "id": f"lex_exact_q{idx:02d}",
                "category": "exact_identifier",
                "subcategory": cat,
                "query": token,
                "expected_vault_path": path,
                "expected_substring": token,
            }
        )

    paraphrase_cases = [
        (
            "overheating slowdown on auxiliary graphics card",
            "Excessive junction temperatures above 92 Celsius forced automatic clock throttling on the secondary compute accelerator.",
        ),
        (
            "disk space full crash during nightly archive",
            "Volume exhaustion halted compressed tarball creation when available storage fell below two gigabytes.",
        ),
        (
            "network packet loss between worker machines",
            "Inter-node Ethernet frames dropped intermittently across the copper switch link under heavy transfer load.",
        ),
        (
            "slow database lookup on large table",
            "Unindexed sequential row scanning degraded query response time once stored entries surpassed fifty thousand.",
        ),
        (
            "credential leak rejected before saving",
            "Pre-write inspection blocked an inbound payload carrying sensitive authentication material and logged a sanitized refusal.",
        ),
        (
            "memory leak growing over long uptime",
            "Resident heap allocation climbed continuously across multi-day execution because stale buffers were never reclaimed.",
        ),
        (
            "TLS certificate expired on internal dashboard",
            "Browser connections failed cryptographic handshake validation after the domain leaf credential passed its renewal window.",
        ),
        (
            "background worker paused while playing video game",
            "Active fullscreen 3D rendering triggered automatic slot drainage until desktop inactivity exceeded three minutes.",
        ),
        (
            "stale outdated fact replaced by newer measurement",
            "Historical calibration readings were closed non-destructively when fresh telemetry established an updated operating bound.",
        ),
    ]

    for idx, (query_text, doc_text) in enumerate(paraphrase_cases, start=1):
        path = f"lex/semantic_{idx:02d}.md"
        vault_pages.append({"path": path, "content": f"# Operational Note {idx:02d}\n\n{doc_text}\n"})
        facts.append(
            {
                "ref": f"lex_sem_{idx:02d}",
                "episode_ref": "ep_lex_semantic",
                "statement": doc_text,
                "confidence": 0.93,
            }
        )
        queries.append(
            {
                "id": f"lex_sem_q{idx:02d}",
                "category": "semantic_paraphrase",
                "subcategory": "paraphrase",
                "query": query_text,
                "expected_vault_path": path,
                "expected_substring": doc_text[:36],
            }
        )

    rerank_queries: list[dict[str, Any]] = []
    rerank_pairs = [
        (
            "rr1",
            "quorum recovery checklist",
            "quorum recovery checklist quorum recovery checklist draft notes pending review",
            "Authoritative procedure for quorum recovery checklist: fence minority partition, verify WAL LSN, re-join follower.",
        ),
        (
            "rr2",
            "cold backup encryption key rotation",
            "cold backup encryption key rotation mentioned briefly in meeting agenda",
            "Runbook for cold backup encryption key rotation: generate new age recipient, re-wrap manifest, archive old key offline.",
        ),
        (
            "rr3",
            "gpu fan curve floor override",
            "gpu fan curve floor override gpu fan curve floor override old scratchpad",
            "Verified gpu fan curve floor override: apply 44 percent minimum duty cycle via persistent systemd tuning unit.",
        ),
        (
            "rr4",
            "sqlite wal checkpoint starvation",
            "sqlite wal checkpoint starvation brainstorming thread without resolution",
            "Root cause fix for sqlite wal checkpoint starvation: bound reader transaction lifetimes and trigger PASSIVE checkpoint.",
        ),
        (
            "rr5",
            "ssrf metadata host blocklist",
            "ssrf metadata host blocklist ssrf metadata host blocklist todo placeholder",
            "Implemented ssrf metadata host blocklist: deny 169.254.0.0/16 and metadata.google.internal in service URL validator.",
        ),
        (
            "rr6",
            "cross encoder fail open behavior",
            "cross encoder fail open behavior old brainstorming draft",
            "Specified cross encoder fail open behavior: preserve Stage-1 RRF ordering and return reranked=false on timeout.",
        ),
    ]
    for rr_id, q_text, noisy_text, gold_text in rerank_pairs:
        noisy_path = f"rerank/{rr_id}_distractor.md"
        gold_path = f"rerank/{rr_id}_authoritative.md"
        vault_pages.append({"path": noisy_path, "content": f"# Scratch {rr_id}\n\n{noisy_text}\n"})
        vault_pages.append({"path": gold_path, "content": f"# Runbook {rr_id}\n\n{gold_text}\n"})
        rerank_queries.append(
            {
                "id": rr_id,
                "query": q_text,
                "gold_path": gold_path,
                "distractor_path": noisy_path,
                "gold_marker": gold_text[:40],
            }
        )

    return {
        "track": "track3_lexical_erasure",
        "description": "Lexical-erasure stress test mixing exact identifiers, semantic paraphrases, and Stage-2 reranker disambiguation.",
        "vault_pages": vault_pages,
        "episodes": episodes,
        "facts": facts,
        "queries": queries,
        "rerank_queries": rerank_queries,
    }


def build_track4_abstention() -> dict[str, Any]:
    """Track 4: Abstention why_empty diagnostic accuracy + scale latency/storage spec."""
    abstention_cases = [
        {
            "id": "abs_01_empty_corpus",
            "scenario": "empty_vault",
            "query": "anything at all",
            "corpus": None,
            "kind": "all",
            "expected_why_empty": "empty_corpus",
        },
        {
            "id": "abs_02_empty_corpus_filtered",
            "scenario": "empty_vault",
            "query": "missing topic",
            "corpus": "nonexistent",
            "kind": "vault",
            "expected_why_empty": "empty_corpus",
        },
        {
            "id": "abs_03_filter_mismatch_corpus",
            "scenario": "populated_lexical",
            "query": "alpha telemetry",
            "corpus": "nonexistent-corpus-xyz",
            "kind": "all",
            "expected_why_empty": "filter_mismatch",
        },
        {
            "id": "abs_04_filter_mismatch_code_kind",
            "scenario": "populated_lexical",
            "query": "alpha telemetry",
            "corpus": None,
            "kind": "code",
            "expected_why_empty": "filter_mismatch",
        },
        {
            "id": "abs_05_lexical_only_no_match_1",
            "scenario": "populated_lexical",
            "query": "xylophone_quasar_unmatched_9911",
            "corpus": None,
            "kind": "all",
            "expected_why_empty": "lexical_only_no_match",
        },
        {
            "id": "abs_06_lexical_only_no_match_2",
            "scenario": "populated_lexical",
            "query": "zephyr_nebula_absent_4422",
            "corpus": "ops",
            "kind": "vault",
            "expected_why_empty": "lexical_only_no_match",
        },
        {
            "id": "abs_07_embedding_offline_1",
            "scenario": "populated_offline_embedder",
            "query": "unmatched_offline_token_7711",
            "corpus": None,
            "kind": "all",
            "expected_why_empty": "embedding_backend_offline",
        },
        {
            "id": "abs_08_embedding_offline_2",
            "scenario": "populated_offline_embedder",
            "query": "missing_offline_phrase_8822",
            "corpus": "ops",
            "kind": "vault",
            "expected_why_empty": "embedding_backend_offline",
        },
        {
            "id": "abs_09_active_embedder_no_match_1",
            "scenario": "populated_orthogonal_embedder",
            "query": "orthogonal_absent_query_omega",
            "corpus": None,
            "kind": "all",
            "expected_why_empty": "no_match",
        },
        {
            "id": "abs_10_active_embedder_no_match_2",
            "scenario": "populated_orthogonal_embedder",
            "query": "orthogonal_absent_query_beta",
            "corpus": "ops",
            "kind": "vault",
            "expected_why_empty": "no_match",
        },
    ]

    return {
        "track": "track4_abstention_and_scale",
        "description": "Deterministic why_empty diagnostic root-cause accuracy and scale latency/storage benchmark.",
        "seed_vault_pages": [
            {
                "path": "ops/baseline.md",
                "content": "# Baseline Operations\n\nAlpha telemetry monitoring is active on loopback ports.\n",
            },
            {
                "path": "ops/storage.md",
                "content": "# Storage Baseline\n\nSQLite WAL mode provides single-file crash-safe persistence.\n",
            },
        ],
        "abstention_cases": abstention_cases,
        "scale_config": {
            "default_scales": [1000, 10000, 50000],
            "quick_scales": [1000],
            "needle_count": 10,
            "latency_probe_count": 30,
            "vector_dim": 384,
        },
    }


def main() -> None:
    generators = [
        ("track1_multihop.json", build_track1_multihop),
        ("track2_bitemporal.json", build_track2_bitemporal),
        ("track3_lexical_erasure.json", build_track3_lexical_erasure),
        ("track4_abstention.json", build_track4_abstention),
    ]
    for filename, fn in generators:
        payload = fn()
        out_path = DATASET_DIR / filename
        text = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote {out_path.name} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
