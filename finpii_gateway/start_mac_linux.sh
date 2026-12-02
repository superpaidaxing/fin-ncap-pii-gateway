#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v uv >/dev/null 2>&1; then
  exec uv run finpii-gateway --host "${FINPII_HOST:-127.0.0.1}" --port "${FINPII_PORT:-8788}" "$@"
fi

if [ ! -x ".venv/bin/python" ]; then
  python3 -m venv .venv
  .venv/bin/pip install -e .
fi
exec .venv/bin/finpii-gateway --host "${FINPII_HOST:-127.0.0.1}" --port "${FINPII_PORT:-8788}" "$@"
