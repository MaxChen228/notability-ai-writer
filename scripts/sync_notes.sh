#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW_DIR="$ROOT/data/raw_ntb"
mkdir -p "$RAW_DIR"

echo "==> Syncing incremental .ntb backups from gdrive:Notability -> $RAW_DIR"
rclone copy "gdrive:Notability" "$RAW_DIR" --transfers=8 --stats=10s -v
echo "==> Local .ntb count: $(find "$RAW_DIR" -name '*.ntb' | wc -l | tr -d ' ')"
