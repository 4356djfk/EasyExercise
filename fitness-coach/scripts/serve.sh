#!/bin/bash
cd "$(dirname "$0")/.."
source venv/bin/activate 2>/dev/null || source venv/Scripts/activate
export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-}"
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
