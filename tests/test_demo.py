import json

import numpy as np
import pytest

from heard.demo import build
from heard.torgo import Utt, write_manifest


def make(tmp_path, uids):
    sf = pytest.importorskip("soundfile")
    utts = []
    for uid in uids:
        wav = tmp_path / f"{uid}.wav"
        sf.write(str(wav), np.zeros(16000, np.float32), 16000)
        utts.append(Utt(uid=uid, speaker=uid[:3], session="S1", mic="wav_headMic", wav=str(wav),
                        prompt=f"Prompt {uid}", text=f"prompt {uid.lower()}", dysarthric=True, duration=1.0))
    write_manifest(utts, tmp_path / "manifest.csv")
    (tmp_path / "splits.json").write_text(json.dumps({"folds": {"M02": {"test_uids": [uids[0]]}}}))
    return tmp_path / "manifest.csv", tmp_path / "splits.json"


def test_build_copies_clips_and_writes_index(tmp_path):
    manifest, splits = make(tmp_path, ["M02_a", "M02_b"])
    clips = build(manifest, ["M02_a"], tmp_path / "demo", splits)
    assert clips == [{"file": "clip1.wav", "uid": "M02_a", "speaker": "M02", "said": "Prompt M02_a"}]
    assert (tmp_path / "demo" / "clip1.wav").read_bytes()[:4] == b"RIFF"
    assert json.loads((tmp_path / "demo" / "clips.json").read_text()) == clips


def test_build_refuses_training_and_unknown_utterances(tmp_path):
    manifest, splits = make(tmp_path, ["M02_a", "M02_b"])
    with pytest.raises(SystemExit, match="not in any test set"):
        build(manifest, ["M02_b"], tmp_path / "demo", splits)
    with pytest.raises(SystemExit, match="unknown"):
        build(manifest, ["nope"], tmp_path / "demo", splits)
