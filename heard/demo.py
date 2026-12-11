"""Copy chosen held-out test clips for the live demo, next to a clips.json the web app reads.

python -m heard.demo --manifest ~/.cache/heard/manifest.csv --splits results/splits.json \
    --out ../demo_clips M02_Session1_0023 M02_Session1_0080
"""
import argparse
import json
import shutil
from pathlib import Path

from .torgo import read_manifest


def build(manifest: Path, uids: list[str], out: Path, splits: Path | None = None) -> list[dict]:
    """Only test-set utterances are allowed, so the demo never shows a sentence the model trained on."""
    by = {u.uid: u for u in read_manifest(manifest)}
    missing = [x for x in uids if x not in by]
    if missing:
        raise SystemExit(f"unknown utterances: {missing}")
    if splits is not None:
        folds = json.loads(Path(splits).read_text())["folds"]
        test = {uid for f in folds.values() for uid in f["test_uids"]}
        leaked = [x for x in uids if x not in test]
        if leaked:
            raise SystemExit(f"not in any test set: {leaked}")
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for i, uid in enumerate(uids, 1):
        u = by[uid]
        name = f"clip{i}.wav"
        shutil.copyfile(u.wav, out / name)
        clips.append({"file": name, "uid": uid, "speaker": u.speaker, "said": u.prompt})
    (out / "clips.json").write_text(json.dumps(clips, indent=1))
    return clips


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("uids", nargs="+")
    a = ap.parse_args(argv)
    for c in build(a.manifest, a.uids, a.out, a.splits):
        print(f"{c['file']}  {c['uid']}  {c['said']}")


if __name__ == "__main__":
    main()
