"""G1: zero-shot Whisper on the prompt-disjoint TORGO test sets.

Writes predictions.jsonl (resumable), summary.json and summary.md.
The auto-send threshold for each speaker is calibrated on the *other*
speakers only, so no speaker's own results pick its threshold.

python -m heard.evaluate --manifest ~/.cache/heard/manifest.csv --model openai/whisper-small --out results/g1/whisper-small
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .metrics import at_threshold, auroc, bootstrap_ci, error_rates, risk_coverage, threshold_for_precision
from .split import check, folds
from .torgo import read_manifest

CONF_FEATURES = ("posterior", "margin", "logprob")


def load_audio(path: str) -> np.ndarray:
    import soundfile as sf
    a, sr = sf.read(path, dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz, got {sr}")
    return a


def predict(asr, utts: list, pred: Path, batch: int = 8, beams: int = 5, log=print) -> dict:
    """Append n-best predictions for utterances not yet in `pred` (resumable). Returns timing."""
    done = {json.loads(line)["uid"] for line in pred.open()} if pred.exists() else set()
    todo = [u for u in utts if u.uid not in done]
    log(f"{len(utts)} utterances, {len(todo)} to run")
    t0, audio_s = time.time(), 0.0
    pred.parent.mkdir(parents=True, exist_ok=True)
    with pred.open("a") as fp:
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            audios = [load_audio(u.wav) for u in chunk]
            for u, nb in zip(chunk, asr.nbest(audios, beams=beams)):
                fp.write(json.dumps({"uid": u.uid, "speaker": u.speaker, "ref": u.text,
                                     "n_words": u.n_words, "nbest": nb}) + "\n")
            fp.flush()
            audio_s += sum(len(x) for x in audios) / 16000
            el = time.time() - t0
            log(f"{i + len(chunk)}/{len(todo)}  rtf {el / max(audio_s, 1e-9):.3f}  {el:.0f}s")
    return {"device": getattr(asr, "device", "?"), "audio_s": audio_s, "wall_s": time.time() - t0, "n": len(todo)}


def read_rows(pred: Path, keep: set) -> list[dict]:
    return [r for r in (json.loads(line) for line in pred.open()) if r["uid"] in keep]


def features(nbest: list[dict]) -> dict:
    p = [h["p"] for h in nbest] + [0.0, 0.0]
    return {"posterior": p[0], "margin": p[0] - p[1], "logprob": nbest[0]["logp"] if nbest else -1e9}


def summarize(rows: list[dict], k: int = 3, target: float = 0.95) -> dict:
    refs = [r["ref"] for r in rows]
    top = [r["nbest"][0]["norm"] if r["nbest"] else "" for r in rows]
    top1 = np.array([h == ref for h, ref in zip(top, refs)])
    topk = np.array([r["ref"] in [h["norm"] for h in r["nbest"][:k]] for r in rows])
    feats = {f: np.array([features(r["nbest"])[f] for r in rows]) for f in CONF_FEATURES}
    conf = feats["posterior"]  # fixed in advance; the others are reported for comparison
    spk = np.array([r["speaker"] for r in rows])

    auto = np.zeros(len(rows), bool)
    thresholds = {}
    for s in sorted(set(spk)):
        t = threshold_for_precision(conf[spk != s], top1[spk != s], target)
        thresholds[s] = t
        auto[spk == s] = conf[spk == s] >= t
    sent_wrong = auto & ~top1
    success = (auto & top1) | (~auto & topk)

    def block(m: np.ndarray) -> dict:
        idx = np.flatnonzero(m)
        er = error_rates([refs[i] for i in idx], [top[i] for i in idx])
        return {
            "n": int(m.sum()), **{key: round(v, 4) for key, v in er.items()},
            f"top{k}_acc": round(float(topk[m].mean()), 4),
            "plain_wrong_message_rate": round(float((~top1[m]).mean()), 4),
            "heard_coverage": round(float(auto[m].mean()), 4),
            "heard_wrong_message_rate": round(float(sent_wrong[m].mean()), 4),
            "heard_communication_success": round(float(success[m].mean()), 4),
        }

    words = np.array([r["n_words"] == 1 for r in rows])
    return {
        "n": len(rows), "k": k, "target_precision": target, "confidence_feature": "posterior",
        "overall": block(np.ones(len(rows), bool)),
        "single_words": block(words) if words.any() else None,
        "phrases": block(~words) if (~words).any() else None,
        "per_speaker": {s: {**block(spk == s), "threshold": thresholds[s]} for s in sorted(set(spk))},
        "auroc": {f: round(auroc(v, top1), 4) for f, v in feats.items()},
        "ci95": {"plain_wrong_message_rate": bootstrap_ci(~top1), "heard_wrong_message_rate": bootstrap_ci(sent_wrong),
                 "heard_communication_success": bootstrap_ci(success)},
        "risk_coverage_pooled": risk_coverage(conf, top1, topk),
        "at_pooled_threshold": at_threshold(conf, top1, topk, threshold_for_precision(conf, top1, target)),
    }


def to_markdown(model: str, s: dict) -> str:
    cols = ["n", "wer", "cer", "sentence_acc", f"top{s['k']}_acc", "plain_wrong_message_rate",
            "heard_coverage", "heard_wrong_message_rate", "heard_communication_success"]
    lines = [f"# G1 baseline: {model}", "", f"Utterances: {s['n']}, confidence AUROC: {s['auroc']}", "",
             "| speaker | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, b in [*s["per_speaker"].items(), ("all", s["overall"])]:
        lines.append(f"| {name} | " + " | ".join(str(b[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--test-frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-per-speaker", type=int, default=0, help="smoke test: cap utterances per speaker")
    a = ap.parse_args(argv)

    utts = read_manifest(a.manifest.expanduser())
    fs = folds(utts, test_frac=a.test_frac, seed=a.seed)
    for f in fs:
        check(f)
    test = [u for f in fs for u in f.test if 0.2 <= u.duration <= 30]
    if a.max_per_speaker:
        test = [u for s in sorted({u.speaker for u in test}) for u in [x for x in test if x.speaker == s][:a.max_per_speaker]]

    a.out.mkdir(parents=True, exist_ok=True)
    pred = a.out / "predictions.jsonl"
    done = {json.loads(line)["uid"] for line in pred.open()} if pred.exists() else set()
    if any(u.uid not in done for u in test):
        from .asr import NBestWhisper
        timing = predict(NBestWhisper.from_pretrained(a.model), test, pred, a.batch, a.beams,
                         log=lambda m: print(m, flush=True))
        (a.out / "timing.json").write_text(json.dumps(timing))

    s = summarize(read_rows(pred, {u.uid for u in test}))
    (a.out / "summary.json").write_text(json.dumps(s, indent=1))
    (a.out / "summary.md").write_text(to_markdown(a.model, s))
    print(to_markdown(a.model, s))


if __name__ == "__main__":
    main()
