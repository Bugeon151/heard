#!/bin/bash
# Heard G1: 파이썬 환경 → 테스트 → TORGO 내려받기 → 분할 → Whisper 기준선 측정.
# 다시 실행하면 끝난 단계는 건너뛰고, 끊긴 다운로드·측정은 이어서 한다.
# 큰 파일(가상환경·데이터·모델)은 ~/.cache 아래에 두고, 코드와 결과만 이 폴더에 둔다.
set -eo pipefail
export PATH="$HOME/.homebrew/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CACHE="$HOME/.cache/heard"; DATA="$CACHE/data"; VENV="$CACHE/venv"
mkdir -p "$REPO/results/logs" "$DATA"
exec > >(tee -a "$REPO/results/logs/run_g1.log") 2>&1
step() { echo; echo "== [$(date '+%F %T')] $*"; }
caffeinate -dimsu -w $$ &
cd "$REPO"

commit() {  # $1 = message
  git --version >/dev/null 2>&1 || { echo "git 없음(Xcode 명령줄 도구 필요): 커밋 건너뜀"; return 0; }
  [ -d .git ] || git init -q -b main
  git config user.name "Bugeon Park"; git config user.email "bugeon.pk@gmail.com"
  git add -A
  git diff --cached --quiet && echo "커밋할 변경 없음" || git commit -q -m "$1"
}

step "0/6 코드 기록"
commit "Add TORGO pipeline, prompt-disjoint folds and ask-before-guess metrics"

step "1/6 파이썬 환경"
if [ ! -x "$VENV/bin/python" ]; then
  PY=""
  for c in python3.12 python3.13 python3.11; do
    if command -v "$c" >/dev/null 2>&1; then PY="$(command -v "$c")"; break; fi
  done
  if [ -z "$PY" ] && command -v brew >/dev/null 2>&1; then
    brew install python@3.12 && PY="$(brew --prefix)/bin/python3.12"
  fi
  [ -n "$PY" ] || { echo "Python 3.11 이상이 필요합니다 (brew install python@3.12)."; exit 1; }
  "$PY" -m venv "$VENV"
fi
PYV="$VENV/bin/python"
"$PYV" -m pip install -q --upgrade pip
"$PYV" -m pip install -q -r requirements.txt

step "2/6 장비 확인"
"$PYV" - > results/env.json <<'PY'
import json, platform, subprocess, sys
import torch, transformers
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
print(json.dumps({
    "chip": sh("sysctl -n machdep.cpu.brand_string"),
    "memory_gb": round(int(sh("sysctl -n hw.memsize")) / 2**30, 1),
    "macos": platform.mac_ver()[0], "python": sys.version.split()[0],
    "torch": torch.__version__, "transformers": transformers.__version__,
    "mps": torch.backends.mps.is_available()}, indent=1))
PY
cat results/env.json

step "3/6 테스트"
"$PYV" -m pytest -q

step "4/6 TORGO 내려받기·풀기 (처음 한 번만)"
for a in F M FC MC; do
  if [ -f "$DATA/$a.done" ]; then echo "$a: 이미 완료"; continue; fi
  if [ ! -f "$DATA/$a.tar.bz2" ]; then
    curl -fL --retry 5 -C - -o "$DATA/$a.tar.bz2.part" "https://www.cs.toronto.edu/~complingweb/data/TORGO/$a.tar.bz2"
    mv "$DATA/$a.tar.bz2.part" "$DATA/$a.tar.bz2"
  fi
  mkdir -p "$DATA/TORGO"
  tar -xjf "$DATA/$a.tar.bz2" -C "$DATA/TORGO"
  touch "$DATA/$a.done"
done

step "5/6 목록·분할"
"$PYV" -m heard.prepare --root "$DATA/TORGO" --manifest "$CACHE/manifest.csv" --splits results/splits.json

step "6/6 기준선 측정"
"$PYV" -m heard.evaluate --manifest "$CACHE/manifest.csv" --model openai/whisper-small \
  --out results/g1/_smoke --max-per-speaker 4 --batch 4
"$PYV" -m heard.evaluate --manifest "$CACHE/manifest.csv" --model openai/whisper-small --out results/g1/whisper-small --batch 8
"$PYV" -m heard.evaluate --manifest "$CACHE/manifest.csv" --model openai/whisper-large-v3-turbo --out results/g1/whisper-large-v3-turbo --batch 4

step "결과 기록"
commit "G1: zero-shot Whisper baseline on prompt-disjoint TORGO folds"
echo
echo "G1 완료. 결과: $REPO/results/g1/*/summary.md"
