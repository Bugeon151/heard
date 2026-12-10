#!/bin/bash
# Speed/memory check for decoding and LoRA steps on this Mac. Writes results/logs/diag.log.
set -o pipefail
export PATH="$HOME/.homebrew/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CACHE="$HOME/.cache/heard"
cd "$REPO" && mkdir -p results/logs
caffeinate -dimsu -w $$ &
"$CACHE/venv/bin/python" -m heard.diag --manifest "$CACHE/manifest.csv" 2>&1 | tee results/logs/diag.log
echo "== diag done" | tee -a results/logs/diag.log
