#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-polus}"
REMOTE_DIR="${REMOTE_DIR:-cuda_hw_2}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

ssh "$HOST" "mkdir -p -- $(printf '%q' "$REMOTE_DIR")"
scp "$SCRIPT_DIR/adi3d.c" "$SCRIPT_DIR/adi3d.cu" "$SCRIPT_DIR/Makefile" "$HOST:$REMOTE_DIR/"
