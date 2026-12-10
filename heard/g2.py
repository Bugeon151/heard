"""G2/G3: per-fold base LoRA (other speakers) and K-utterance enrollment, scored like G1.

Each fold's base adapter never sees the held-out speaker or any test prompt.
Enrollment uses only that speaker's non-test prompts. Every condition is
evaluated on the same prompt-disjoint test sets as the zero-shot baseline.

python -m heard.g2 --manifest ~/.cache/heard/manifest.csv --model openai/whisper-small \
    --adapters ~/.cache/heard/adapters --out results/g2
"""
import argparse
import gc
import json
import random
from pathlib import Path

from .asr import pick_device
from .evaluate import load_audio, predict, read_rows, summarize, to_markdown
from .split import check, folds
from .torgo import read_manifest
from .train import attach_lora, fit

COLS = ["n", "wer", "cer", "sentence_acc", "top3_acc", "plain_wrong_message_rate",
        "heard_coverage", "heard_wrong_message_rate", "heard_communication_success"]


def _load_model(model_id):
    import torch
    from transformers import WhisperForConditionalGeneration
    return WhisperForConditionalGeneration.from_pretrained(model_id, dtype=torch.float32)


def _load_proc(model_id):
    from transformers import WhisperProcessor
    return WhisperProcessor.from_pretrained(model_id)


def _make_asr(model_id, adapter):
    from .asr import NBestWhisper
    return NBestWhisper.from_pretrained(model_id, adapter=str(adapter))


def _free():
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001 - cache release is best-effort
        pass


def usable_dur(u) -> bool:
    return 0.2 <= u.duration <= 30


def base_items(fold, controls_ratio: float, seed: int) -> list[tuple]:
    dys = [u for u in fold.train if u.dysarthric and usable_dur(u)]
    ctl = [u for u in fold.train if not u.dysarthric and usable_dur(u)]
    ctl = random.Random(f"ctl:{seed}:{fold.speaker}").sample(ctl, min(len(ctl), int(len(dys) * controls_ratio)))
    return [(u.wav, u.prompt) for u in dys + ctl]


def enroll_items(fold, k: int, seed: int) -> list[tuple]:
    """k enrollment utterances, distinct prompts first, deterministic; nested (k10 within k25 within k50)."""
    pool = [u for u in fold.enroll if usable_dur(u)]
    random.Random(f"enroll:{seed}:{fold.speaker}").shuffle(pool)
    seen, first, rest = set(), [], []
    for u in pool:
        (rest if u.text in seen else first).append(u)
        seen.add(u.text)
    return [(u.wav, u.prompt) for u in (first + rest)[:k]]


def _has_adapter(d: Path) -> bool:
    return (d / "adapter_config.json").exists()


def run(a) -> dict:
    utts = read_manifest(a.manifest.expanduser())
    fs = [f for f in folds(utts, test_frac=a.test_frac, seed=a.seed) if not a.folds or f.speaker in a.folds]
    tag = a.model.split("/")[-1]
    root = a.adapters.expanduser() / tag
    proc = _load_proc(a.model)
    device = a.device or pick_device()
    conds = ["base", *[f"k{k}" for k in a.ks]]
    test_uids = set()
    for f in fs:
        check(f)
        test = [u for u in f.test if usable_dur(u)][: a.max_test or None]
        test_uids |= {u.uid for u in test}
        for cond in conds:
            adir = root / f.speaker / cond
            if not _has_adapter(adir):
                print(f"== train {f.speaker}/{cond}", flush=True)
                model = _load_model(a.model)
                if cond == "base":
                    model = attach_lora(model)
                    items, epochs, lr = base_items(f, a.controls_ratio, a.seed), a.base_epochs, a.base_lr
                else:
                    model = attach_lora(model, init_adapter=str(root / f.speaker / "base"))
                    items, epochs, lr = enroll_items(f, int(cond[1:]), a.seed), a.k_epochs, a.k_lr
                fit(model, proc, items, adir, epochs=epochs, lr=lr, batch=a.batch, accum=a.accum, seed=a.seed,
                    device=device, load_audio=load_audio, max_steps=a.max_steps,
                    log=lambda m: print(m, flush=True))
                del model
                _free()
            pred = a.out / cond / "predictions.jsonl"
            have = {json.loads(line)["uid"] for line in pred.open()} if pred.exists() else set()
            if any(u.uid not in have for u in test):
                print(f"== eval {f.speaker}/{cond}", flush=True)
                predict(_make_asr(a.model, adir), test, pred, a.eval_batch, a.beams, log=lambda m: print(m, flush=True))
                _free()

    summaries = {}
    zero = Path(a.zero_shot) / "predictions.jsonl" if a.zero_shot else None
    if zero and zero.exists():
        summaries["zero-shot"] = summarize(read_rows(zero, test_uids))
    for cond in conds:
        s = summarize(read_rows(a.out / cond / "predictions.jsonl", test_uids))
        summaries[cond] = s
        (a.out / cond / "summary.json").write_text(json.dumps(s, indent=1))
        (a.out / cond / "summary.md").write_text(to_markdown(f"{a.model} / {cond}", s))
    lines = [f"# G2/G3 comparison: {a.model}", "", "| condition | " + " | ".join(COLS) + " |", "|" + "---|" * (len(COLS) + 1)]
    lines += [f"| {c} | " + " | ".join(str(s["overall"][k]) for k in COLS) + " |" for c, s in summaries.items()]
    (a.out / "compare.md").write_text("\n".join(lines) + "\n")
    (a.out / "compare.json").write_text(json.dumps({c: s["overall"] for c, s in summaries.items()}, indent=1))
    print("\n".join(lines), flush=True)
    return summaries


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--adapters", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--zero-shot", default="", help="G1 output dir of the same model, for the comparison table")
    ap.add_argument("--folds", nargs="*", default=[])
    ap.add_argument("--ks", nargs="*", type=int, default=[10, 25, 50])
    ap.add_argument("--base-epochs", type=float, default=2.0)
    ap.add_argument("--base-lr", type=float, default=5e-4)
    ap.add_argument("--k-epochs", type=float, default=10.0)
    ap.add_argument("--k-lr", type=float, default=3e-4)
    ap.add_argument("--controls-ratio", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--test-frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: cap optimizer steps per training")
    ap.add_argument("--max-test", type=int, default=0, help="smoke test: cap test utterances per fold")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
