#!/usr/bin/env bash
set -euo pipefail

echo "=== Storyboard-to-Video Pipeline Setup (Linux/macOS) ==="

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 (3.10+) is required." >&2
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[1/3] Creating virtual environment (.venv)..."
  python3 -m venv .venv
fi

echo "[2/3] Installing package and dependencies..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"

echo "[3/3] Running environment check (s2v doctor)..."
.venv/bin/s2v doctor

echo ""
echo "Setup complete! Next steps:"
echo "  1) Activate venv : source .venv/bin/activate"
echo "  2) Run quick demo: s2v demo"
echo "  3) Start project : s2v init my_video"
