#!/usr/bin/env bash
set -euo pipefail

ROOT="${MOZHI_LIB_DIR:-$HOME/.mozhi/libs}"
DEST="$ROOT/mznn/mznn.mz"
URL="https://raw.githubusercontent.com/crossberry-in/mznn/main/mz/mznn.mz"

mkdir -p "$(dirname "$DEST")"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT

echo "[mznn] Downloading pure-Mozhi library..."
curl -fsSL "$URL" -o "$tmp"
test -s "$tmp"
install -m 0644 "$tmp" "$DEST"
echo "[mznn] Installed: $DEST"
echo "[mznn] Import with: import mznn from \"mznn\""
