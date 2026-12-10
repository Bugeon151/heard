"""Scan an extracted TORGO tree into a manifest CSV and record the fold split.

python -m heard.prepare --root ~/.cache/heard/data/TORGO --manifest ~/.cache/heard/manifest.csv --splits results/splits.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .split import check, folds
from .torgo import scan, write_manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--test-frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    utts = scan(a.root.expanduser())
    if not utts:
        raise SystemExit(f"no usable utterances under {a.root}")
    write_manifest(utts, a.manifest.expanduser())
    fs = folds(utts, test_frac=a.test_frac, seed=a.seed)
    for f in fs:
        check(f)
    hours = Counter()
    for u in utts:
        hours[u.speaker] += u.duration / 3600
    report = {
        "test_frac": a.test_frac, "seed": a.seed, "n_utts": len(utts),
        "speakers": {s: {"utts": sum(u.speaker == s for u in utts), "hours": round(h, 3)} for s, h in sorted(hours.items())},
        "folds": {f.speaker: {"n_train": len(f.train), "n_enroll": len(f.enroll), "n_test": len(f.test),
                              "n_test_prompts": len(f.test_prompts), "test_uids": sorted(u.uid for u in f.test)}
                  for f in fs},
    }
    a.splits.parent.mkdir(parents=True, exist_ok=True)
    a.splits.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "folds"}, indent=1))
    for f in fs:
        print(f"{f.speaker}: train {len(f.train)}  enroll {len(f.enroll)}  test {len(f.test)} ({len(f.test_prompts)} prompts)")


if __name__ == "__main__":
    main()
