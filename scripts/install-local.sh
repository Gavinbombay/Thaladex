#!/usr/bin/env bash
# Local user-space installer for thaladex-memory (no root, no Python).
set -euo pipefail

PROG_NAME="${0##*/}"
DEFAULT_PREFIX="${HOME}/.local"
BIN_NAME="thaladex-memory"

usage() {
  cat <<EOF
usage: ${PROG_NAME} [options]

Install or remove the thaladex-memory binary under a user-writable prefix.

Options:
  --bin <path>           Prebuilt thaladex-memory binary to install (required unless --uninstall)
  --prefix <dir>         Install prefix (default: \$HOME/.local)
  --verify-sha256 <hex>  Refuse install unless the binary SHA-256 matches
  --init-config          Write a loopback starter config to \$prefix/share/thaladex-memory/config.toml
  --dry-run              Print actions without changing the filesystem
  --uninstall            Remove \${prefix}/bin/${BIN_NAME}
  -h, --help             Show this help

Examples:
  ${PROG_NAME} --bin ./target/release/${BIN_NAME}
  ${PROG_NAME} --bin ./${BIN_NAME} --prefix "\$HOME/.local" --verify-sha256 <sha256>
  ${PROG_NAME} --prefix "\$HOME/.local" --uninstall
EOF
}

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "${PROG_NAME}: sha256sum or shasum required for --verify-sha256" >&2
    exit 1
  fi
}

BIN_SRC=""
PREFIX="${DEFAULT_PREFIX}"
VERIFY_SHA=""
DRY_RUN=0
UNINSTALL=0
INIT_CONFIG=0

while [ $# -gt 0 ]; do
  case "$1" in
    --bin)
      BIN_SRC="${2:-}"
      shift 2
      ;;
    --prefix)
      PREFIX="${2:-}"
      shift 2
      ;;
    --verify-sha256)
      VERIFY_SHA="${2:-}"
      shift 2
      ;;
    --init-config)
      INIT_CONFIG=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --uninstall)
      UNINSTALL=1
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      echo "${PROG_NAME}: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ -n "${VERIFY_SHA}" ]; then
  VERIFY_SHA="$(printf '%s' "${VERIFY_SHA}" | tr '[:upper:]' '[:lower:]')"
fi

DEST_BIN="${PREFIX%/}/bin/${BIN_NAME}"
CFG_DIR="${PREFIX%/}/share/thaladex-memory"
CFG_PATH="${CFG_DIR}/config.toml"

run() {
  if [ "${DRY_RUN}" -eq 1 ]; then
    printf '[dry-run]'; printf ' %q' "$@"; printf '\n'
  else
    "$@"
  fi
}

if [ "${UNINSTALL}" -eq 1 ]; then
  if [ "${DRY_RUN}" -eq 1 ]; then
    if [ -e "${DEST_BIN}" ]; then
      echo "[dry-run] would remove ${DEST_BIN}"
    else
      echo "not installed: ${DEST_BIN}"
    fi
    exit 0
  fi
  if [ -e "${DEST_BIN}" ]; then
    run rm -f "${DEST_BIN}"
    echo "removed ${DEST_BIN}"
  else
    echo "not installed: ${DEST_BIN}"
  fi
  exit 0
fi

if [ -z "${BIN_SRC}" ]; then
  echo "${PROG_NAME}: --bin is required (or pass --uninstall)" >&2
  usage >&2
  exit 2
fi
if [ ! -f "${BIN_SRC}" ]; then
  echo "${PROG_NAME}: binary not found: ${BIN_SRC}" >&2
  exit 1
fi
if [ ! -x "${BIN_SRC}" ]; then
  echo "${PROG_NAME}: binary is not executable: ${BIN_SRC}" >&2
  exit 1
fi

if [ -n "${VERIFY_SHA}" ]; then
  ACTUAL="$(sha256_file "${BIN_SRC}")"
  if [ "${ACTUAL}" != "${VERIFY_SHA}" ]; then
    echo "${PROG_NAME}: SHA-256 mismatch (expected ${VERIFY_SHA}, got ${ACTUAL})" >&2
    exit 1
  fi
  echo "SHA-256 ok: ${ACTUAL}"
fi

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "[dry-run] would install ${BIN_SRC} -> ${DEST_BIN}"
  if [ "${INIT_CONFIG}" -eq 1 ]; then
    if [ -f "${CFG_PATH}" ]; then
      echo "keeping existing config intact: ${CFG_PATH}"
    else
      echo "[dry-run] would write starter config to ${CFG_PATH}"
    fi
  fi
  exit 0
fi

mkdir -p "${PREFIX%/}/bin"
TMP="$(mktemp "${PREFIX%/}/bin/.${BIN_NAME}.XXXXXX")"
cleanup() {
  rm -f "${TMP}" 2>/dev/null || true
}
trap cleanup EXIT

install -m 0755 "${BIN_SRC}" "${TMP}"
mv -f "${TMP}" "${DEST_BIN}"

if [ "${INIT_CONFIG}" -eq 1 ]; then
  if [ -f "${CFG_PATH}" ]; then
    echo "keeping existing config intact: ${CFG_PATH}"
  else
    mkdir -p "${CFG_DIR}"
    cat >"${CFG_PATH}" <<'TOML'
# Starter loopback profile (pure-Rust Stage-2 reranker, local embeddings optional).
vault_root = "./vault"
state_root = "./state"
endpoints = []
model = "bge-small-en-v1.5"
rerank_mode = "rust_heuristic"
length_penalty_mode = "legacy_v032"
default_pack_format = "compact"
compile_cache_entries = 64
bind = "127.0.0.1:18640"
timeout_ms = 30000
hourly_seconds = 3600
TOML
    chmod 0644 "${CFG_PATH}"
    echo "wrote ${CFG_PATH}"
  fi
fi

echo "installed ${DEST_BIN}"
echo
echo "Next steps:"
echo "  ${DEST_BIN} --version"
echo "  ${DEST_BIN} init ./thaladex-workspace"
echo "  ${DEST_BIN} ./thaladex-workspace/config.toml index"
echo "  ${DEST_BIN} ./thaladex-workspace/config.toml serve-http"
echo "  ${DEST_BIN} ./thaladex-workspace/config.toml serve-proxy   # requires [proxy] in config"