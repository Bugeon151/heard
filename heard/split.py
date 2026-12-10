"""Leave-one-speaker-out folds with prompt-disjoint test sets.

TORGO speakers read the same prompts, so a random split leaks test sentences
into training (Hui et al., 2024, arXiv:2411.00980). For each held-out
dysarthric speaker we reserve a seeded share of that speaker's prompts as
test prompts and remove every recording of those prompts, by any speaker,
from training and enrollment.
"""
import random
from dataclasses import dataclass

from .torgo import Utt


@dataclass
class Fold:
    speaker: str
    test_prompts: frozenset
    train: list  # other speakers, test prompts removed
    enroll: list  # held-out speaker, test prompts removed (personalization pool)
    test: list  # held-out speaker, test prompts only


def _pick(items: list, frac: float, rng: random.Random) -> list:
    k = round(len(items) * frac)
    return rng.sample(items, k) if k else []


def make_fold(utts: list[Utt], speaker: str, test_frac: float = 0.4, seed: int = 0,
              include_controls: bool = True) -> Fold:
    mine = [u for u in utts if u.speaker == speaker]
    prompts = sorted({u.text for u in mine})
    rng = random.Random(f"{seed}:{speaker}")
    words = [p for p in prompts if " " not in p]
    phrases = [p for p in prompts if " " in p]
    test_p = frozenset(_pick(words, test_frac, rng) + _pick(phrases, test_frac, rng))
    return Fold(
        speaker=speaker,
        test_prompts=test_p,
        train=[u for u in utts if u.speaker != speaker and u.text not in test_p
               and (include_controls or u.dysarthric)],
        enroll=[u for u in mine if u.text not in test_p],
        test=[u for u in mine if u.text in test_p],
    )


def folds(utts: list[Utt], **kw) -> list[Fold]:
    return [make_fold(utts, s, **kw) for s in sorted({u.speaker for u in utts if u.dysarthric})]


def check(fold: Fold) -> None:
    """Raise ValueError if any test prompt or the test speaker leaks into training/enrollment."""
    problems = []
    if not fold.test:
        problems.append("empty test set")
    if any(u.speaker == fold.speaker for u in fold.train):
        problems.append("test speaker in train")
    if {u.text for u in fold.train} & fold.test_prompts:
        problems.append("test prompt in train")
    if {u.text for u in fold.enroll} & fold.test_prompts:
        problems.append("test prompt in enroll")
    if not {u.text for u in fold.test} <= fold.test_prompts:
        problems.append("non-test prompt in test")
    if problems:
        raise ValueError(f"{fold.speaker}: " + ", ".join(problems))
