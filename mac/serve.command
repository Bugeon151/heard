#!/bin/bash
# Heard web app at http://localhost:8000 with speaker M02's 50-sentence adapter and four of M02's held-out test clips.
set -eo pipefail
export PATH="$HOME/.homebrew/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CACHE="$HOME/.cache/heard"
PYV="$CACHE/venv/bin/python"
cd "$REPO"
export HEARD_ADAPTER="$CACHE/adapters/whisper-small/M02/k50"
export HEARD_DEMO_DIR="$(cd "$REPO/.." && pwd)/demo_clips"
[ -d "$HEARD_ADAPTER" ] || { echo "No adapter at $HEARD_ADAPTER. Run mac/run_all.command first."; exit 1; }
"$PYV" -m heard.demo --manifest "$CACHE/manifest.csv" --splits results/splits.json --out "$HEARD_DEMO_DIR" \
  M02_Session1_0023 M02_Session1_0080 M02_Session1_0068 M02_Session1_0036
caffeinate -dimsu -w $$ &
echo "Open http://localhost:8000"
"$PYV" -m uvicorn heard.app:app --host 127.0.0.1 --port 8000
