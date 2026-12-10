import itertools
import math
import random

import numpy as np
import pytest

from heard.asr import merge
from heard.metrics import at_threshold, auroc, error_rates, threshold_for_precision
from heard.split import check, folds, make_fold
from heard.text import normalize
from heard.torgo import Utt, read_manifest, scan, usable, write_manifest


@pytest.mark.parametrize("raw,want", [
    ("Hello, World!", "hello world"),
    ("I have 2 dogs.", "i have two dogs"),
    ("21 apples", "twenty one apples"),
    ("Don't 'quote' me", "don't quote me"),
    ("  Yes  ", "yes"),
    ("’Tis fine", "tis fine"),
])
def test_normalize(raw, want):
    assert normalize(raw) == want


@pytest.mark.parametrize("prompt,ok", [
    ("yes", True), ("xxx", False), ("input/images/boy.jpg", False),
    ("[relax your mouth]", False), ("", False), ("...", False), ("The quick fox.", True),
])
def test_usable(prompt, ok):
    assert usable(prompt) is ok


def _wav(path, seconds=0.5):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(int(16000 * seconds), dtype="float32"), 16000)


def _prompt(ses, stem, text):
    (ses / "prompts").mkdir(parents=True, exist_ok=True)
    (ses / "prompts" / f"{stem}.txt").write_text(text)


def test_scan_prefers_head_mic_and_filters(tmp_path):
    ses = tmp_path / "F" / "F01" / "Session1"
    _prompt(ses, "0001", "Yes"); _wav(ses / "wav_headMic" / "0001.wav"); _wav(ses / "wav_arrayMic" / "0001.wav")
    _prompt(ses, "0002", "xxx"); _wav(ses / "wav_headMic" / "0002.wav")
    _prompt(ses, "0003", "[say ah]"); _wav(ses / "wav_headMic" / "0003.wav")
    _prompt(ses, "0004", "No."); _wav(ses / "wav_arrayMic" / "0004.wav", 1.0)
    _prompt(ses, "0005", "orphan prompt")  # no audio
    ctl = tmp_path / "FC" / "FC01" / "Session1"
    _prompt(ctl, "0001", "Yes"); _wav(ctl / "wav_headMic" / "0001.wav")

    utts = scan(tmp_path)
    by = {u.uid: u for u in utts}
    assert set(by) == {"F01_Session1_0001", "F01_Session1_0004", "FC01_Session1_0001"}
    assert by["F01_Session1_0001"].mic == "wav_headMic"
    assert by["F01_Session1_0004"].mic == "wav_arrayMic" and by["F01_Session1_0004"].duration == 1.0
    assert by["F01_Session1_0001"].dysarthric and not by["FC01_Session1_0001"].dysarthric

    write_manifest(utts, tmp_path / "m.csv")
    assert read_manifest(tmp_path / "m.csv") == utts


def _corpus(seed=0):
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(40)]
    phrases = [f"p{i} a b" for i in range(20)]
    utts = []
    for spk in ["F01", "F03", "M01", "FC01"]:
        for j, t in enumerate(rng.sample(words, 30) + rng.sample(phrases, 15)):
            for rep in range(2):
                utts.append(Utt(f"{spk}_S_{j}_{rep}", spk, "S", "wav_headMic", "x.wav", t, t, not spk.startswith("FC"), 1.0))
    return utts


def test_folds_are_prompt_disjoint_and_deterministic():
    utts = _corpus()
    fs = folds(utts)
    assert [f.speaker for f in fs] == ["F01", "F03", "M01"]
    for f in fs:
        check(f)
        assert all(u.speaker == f.speaker for u in f.test + f.enroll)
        frac = len(f.test_prompts) / len({u.text for u in utts if u.speaker == f.speaker})
        assert 0.35 <= frac <= 0.45
    again = folds(utts)
    assert [f.test_prompts for f in fs] == [f.test_prompts for f in again]
    assert make_fold(utts, "F01", seed=1).test_prompts != fs[0].test_prompts


def test_check_catches_leak():
    f = make_fold(_corpus(), "F01")
    leaked = next(u for u in f.test)
    f.train.append(Utt("x", "M01", "S", "wav_headMic", "x.wav", leaked.text, leaked.text, True, 1.0))
    with pytest.raises(ValueError, match="test prompt in train"):
        check(f)


def test_auroc_matches_brute_force():
    rng = np.random.default_rng(0)
    conf = rng.integers(0, 5, 60).astype(float)  # many ties
    ok = rng.random(60) < 0.5
    pairs = [(a, b) for a, b in itertools.product(conf[ok], conf[~ok])]
    brute = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs])
    assert math.isclose(auroc(conf, ok), brute, rel_tol=1e-12)
    assert auroc([0.9, 0.8, 0.1], [True, True, False]) == 1.0
    assert math.isnan(auroc([0.5], [True]))


def test_selective_metrics():
    conf = [0.9, 0.8, 0.6, 0.3]
    top1 = [True, False, True, False]
    topk = [True, True, True, False]
    m = at_threshold(conf, top1, topk, 0.7)
    assert m["coverage"] == 0.5 and m["auto_precision"] == 0.5
    assert m["wrong_message_rate"] == 0.25  # item 2 sent wrong without asking
    assert m["communication_success"] == 0.5  # item 1 auto-correct, item 3 via chips
    assert threshold_for_precision(conf, top1, 1.0) == 0.9
    assert threshold_for_precision([0.5, 0.4], [False, False], 0.9) == math.inf


def test_error_rates_handle_empty_hypothesis():
    er = error_rates(["yes", "the cat sat"], ["", "the cat sat"])
    assert er["sentence_acc"] == 0.5 and 0 < er["wer"] <= 1


def test_merge_groups_by_normalized_text():
    nb = merge([("Yes.", -0.1), ("yes", -0.2), ("Yet.", -0.3), ("No!", -2.0)])
    assert [h["norm"] for h in nb] == ["yes", "yet", "no"]
    assert math.isclose(sum(h["p"] for h in nb), 1.0, abs_tol=1e-5)
    assert nb[0]["text"] == "Yes." and nb[0]["p"] > 0.5
    assert merge([]) == []
