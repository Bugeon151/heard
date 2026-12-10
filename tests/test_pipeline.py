"""End-to-end CLI run (prepare -> evaluate -> resume) on a synthetic TORGO tree with a fake recognizer."""
import json

import numpy as np
import pytest

import heard.asr
from heard import evaluate, prepare

PROMPTS = ["yes", "no", "water", "help", "pain", "doctor", "the cat sat", "call my son", "i am cold", "thank you"]


def _tree(root):
    import soundfile as sf
    for group, spk in [("F", "F01"), ("M", "M01"), ("M", "M03"), ("FC", "FC01")]:
        ses = root / group / spk / "Session1"
        (ses / "prompts").mkdir(parents=True)
        (ses / "wav_headMic").mkdir()
        for i, p in enumerate(PROMPTS):
            (ses / "prompts" / f"{i:04d}.txt").write_text(p.capitalize() + ".")
            sf.write(ses / "wav_headMic" / f"{i:04d}.wav", np.zeros(8000, np.float32), 16000)


class FakeASR:
    device = "cpu"

    def __init__(self):
        self.calls = 0

    def nbest(self, audios, beams=5):
        self.calls += 1
        return [[{"text": "Yes.", "norm": "yes", "p": 0.9, "logp": -0.1},
                 {"text": "No.", "norm": "no", "p": 0.1, "logp": -2.0}] for _ in audios]


@pytest.fixture
def fake(monkeypatch):
    f = FakeASR()
    monkeypatch.setattr(heard.asr.NBestWhisper, "from_pretrained", classmethod(lambda cls, *a, **k: f))
    return f


def test_prepare_then_evaluate_then_resume(tmp_path, fake):
    _tree(tmp_path / "TORGO")
    manifest, splits, out = tmp_path / "m.csv", tmp_path / "splits.json", tmp_path / "g1"
    prepare.main(["--root", str(tmp_path / "TORGO"), "--manifest", str(manifest), "--splits", str(splits)])
    sp = json.loads(splits.read_text())
    assert sp["n_utts"] == 40 and set(sp["folds"]) == {"F01", "M01", "M03"}
    assert all(f["n_test"] == 4 for f in sp["folds"].values())  # 40% of 6 words + 40% of 4 phrases

    evaluate.main(["--manifest", str(manifest), "--model", "fake", "--out", str(out), "--batch", "5"])
    rows = [json.loads(line) for line in (out / "predictions.jsonl").open()]
    assert len(rows) == 12 and fake.calls == 3
    s = json.loads((out / "summary.json").read_text())
    assert s["n"] == 12 and set(s["per_speaker"]) == {"F01", "M01", "M03"}
    assert (out / "summary.md").read_text().startswith("# G1 baseline: fake")

    evaluate.main(["--manifest", str(manifest), "--model", "fake", "--out", str(out)])
    assert fake.calls == 3  # resumed: nothing re-run
    assert len((out / "predictions.jsonl").read_text().splitlines()) == 12
