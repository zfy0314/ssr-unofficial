#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export UV_CACHE_DIR="$PWD/cache/uv"
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
uv sync --locked --python 3.12 --reinstall-package verl
PYTHONPATH=../src:. uv run --locked python -m ssr_mars.sglang_compat
uv sync --project retriever --locked --python 3.10
python3 scripts/build_faiss.py "$@"
