#!/usr/bin/env bash
set -e
python -m venv .venv 2>/dev/null || true
source .venv/bin/activate
pip install -q -r requirements.txt
echo "Glass Onion on http://localhost:8000   (docs: /docs)"
uvicorn app.main:app --reload --port 8000
