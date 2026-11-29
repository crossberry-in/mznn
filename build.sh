#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
echo "[mznn] Building C++ engine..."
make -C "$ROOT/core"
echo "[mznn] Build complete."
echo "CLI: $ROOT/core/build/mznn"
echo "Shared library: $ROOT/core/build/libmznn.so"
