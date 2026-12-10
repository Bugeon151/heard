"""Error rates and ask-before-guess (selective prediction) metrics.

A plain recognizer always sends its top hypothesis, so its wrong-message rate
equals its sentence error rate. Heard sends automatically only above a
confidence threshold and otherwise shows the top-k candidates.
"""
import math

import jiwer
import numpy as np


def error_rates(refs: list[str], hyps: list[str]) -> dict:
    hyps = [h if h.strip() else "<empty>" for h in hyps]
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps),
            "sentence_acc": float(np.mean([r == h for r, h in zip(refs, hyps)]))}


def auroc(conf, correct) -> float:
    """P(conf of a correct item > conf of a wrong item), ties counted half."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    pos, neg = conf[correct], conf[~correct]
    if not len(pos) or not len(neg):
        return math.nan
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    vals = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(vals):  # average ranks over ties
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def at_threshold(conf, top1_ok, topk_ok, t: float) -> dict:
    conf = np.asarray(conf, float)
    top1_ok, topk_ok = np.asarray(top1_ok, bool), np.asarray(topk_ok, bool)
    auto = conf >= t
    return {
        "threshold": float(t),
        "coverage": float(auto.mean()),  # share sent without asking
        "auto_precision": float(top1_ok[auto].mean()) if auto.any() else math.nan,
        "wrong_message_rate": float((auto & ~top1_ok).mean()),  # wrong sentence sent without asking
        "communication_success": float(((auto & top1_ok) | (~auto & topk_ok)).mean()),
    }


def threshold_for_precision(conf, top1_ok, target: float = 0.95) -> float:
    """Lowest threshold whose auto-sent set reaches the target precision (inf if none)."""
    conf, top1_ok = np.asarray(conf, float), np.asarray(top1_ok, bool)
    best = math.inf
    for t in np.unique(conf)[::-1]:
        auto = conf >= t
        if top1_ok[auto].mean() >= target:
            best = float(t)
    return best


def risk_coverage(conf, top1_ok, topk_ok, n: int = 21) -> list[dict]:
    qs = np.quantile(np.asarray(conf, float), np.linspace(0, 1, n))
    return [at_threshold(conf, top1_ok, topk_ok, t) for t in sorted(set(qs.tolist()))]


def bootstrap_ci(values, stat=np.mean, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple:
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    s = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)])
    return float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))
