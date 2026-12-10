#!/bin/bash
# Heard G1~G3 한 번에: 환경 → 테스트 → TORGO → 분할 → 기준선(G1) → 스모크 → 기반 적응(G2) → 3분 개인화(G3) → 기록.
# 다시 실행하면 끝난 단계는 건너뛰고, 끊긴 학습·측정은 이어서 한다. 큰 파일은 ~/.cache/heard 아래에 둔다.
set -eo pipefail
export PATH="$HOME/.homebrew/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CACHE="$HOME/.cache/heard"; DATA="$CACHE/data"; VENV="$CACHE/venv"
mkdir -p "$REPO/results/logs" "$DATA"
exec > >(tee -a "$REPO/results/logs/run_all.log") 2>&1
step() { echo; echo "== [$(date '+%F %T')] $*"; }
caffeinate -dimsu -w $$ &
cd "$REPO"

while pgrep -f "mac/run_g1.command" >/dev/null 2>&1; do
  echo "run_g1이 아직 실행 중이라 끝날 때까지 기다립니다..."; sleep 60
done

commit() {
  git --version >/dev/null 2>&1 || { echo "git 없음(Xcode 명령줄 도구 필요): 커밋 건너뜀"; return 0; }
  [ -d .git ] || git init -q -b main
  git config user.name "Bugeon Park"; git config user.email "bugeon.pk@gmail.com"
  git add -A
  git diff --cached --quiet && echo "커밋할 변경 없음" || git commit -q -m "$1"
}

step "0/9 코드 기록"
commit "Add LoRA base adaptation and K-utterance enrollment (G2/G3)"

step "1/9 파이썬 환경"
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

step "2/9 장비 확인"
"$PYV" - > results/env.json <<'PY'
import json, platform, subprocess, sys
import torch, transformers, peft
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
print(json.dumps({
    "chip": sh("sysctl -n machdep.cpu.brand_string"),
    "memory_gb": round(int(sh("sysctl -n hw.memsize")) / 2**30, 1),
    "macos": platform.mac_ver()[0], "python": sys.version.split()[0],
    "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
    "mps": torch.backends.mps.is_available()}, indent=1))
PY
cat results/env.json

step "3/9 테스트"
"$PYV" -m pytest -q

step "4/9 TORGO 내려받기·풀기 (처음 한 번만)"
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

step "5/9 목록·분할"
"$PYV" -m heard.prepare --root "$DATA/TORGO" --manifest "$CACHE/manifest.csv" --splits results/splits.json

M="$CACHE/manifest.csv"
step "6/9 G1 기준선 (whisper-small)"
# 디코더가 바뀌면(후보가 모두 같은 문장으로 나오던 Whisper 내장 generate → 일반 빔 탐색) 이전 결과는 버린다
DEC="beam_search_v2"
if [ "$(cat results/DECODER 2>/dev/null)" != "$DEC" ]; then rm -rf results/g1 results/g2; echo "$DEC" > results/DECODER; fi
rm -rf results/g1/_smoke
"$PYV" -m heard.evaluate --manifest "$M" --model openai/whisper-small --out results/g1/_smoke --max-per-speaker 4 --batch 4
"$PYV" - <<'PY'
import json
rows = [json.loads(line) for line in open("results/g1/_smoke/predictions.jsonl")]
multi = sum(len(r["nbest"]) > 1 for r in rows) / len(rows)
print(f"n-best check: {multi:.0%} of {len(rows)} smoke utterances have 2+ distinct candidates")
raise SystemExit(0 if multi >= 0.5 else "n-best collapsed: stop and fix decoding")
PY
"$PYV" -m heard.evaluate --manifest "$M" --model openai/whisper-small --out results/g1/whisper-small --batch 8
commit "G1: zero-shot whisper-small on prompt-disjoint TORGO folds"

step "7/9 G2·G3 스모크 (한 화자, 몇 스텝)"
"$PYV" -m heard.g2 --manifest "$M" --model openai/whisper-small --adapters "$CACHE/adapters_smoke" \
  --out results/g2/_smoke --folds F01 --ks 10 --max-steps 3 --max-test 4

step "8/9 G2 기반 적응 + G3 개인화 (8개 화자, K=10/25/50)"
"$PYV" -m heard.g2 --manifest "$M" --model openai/whisper-small --adapters "$CACHE/adapters" \
  --out results/g2/whisper-small --zero-shot results/g1/whisper-small
commit "G2/G3: per-fold LoRA adaptation and enrollment results"

step "9/9 G1 기준선 (whisper-large-v3-turbo, 비교용)"
"$PYV" -m heard.evaluate --manifest "$M" --model openai/whisper-large-v3-turbo --out results/g1/whisper-large-v3-turbo --batch 4
commit "G1: zero-shot whisper-large-v3-turbo baseline"

echo
echo "전체 완료. 비교표: $REPO/results/g2/whisper-small/compare.md"
