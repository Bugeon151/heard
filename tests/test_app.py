import io
import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import heard.app as app_mod  # noqa: E402


def wav_bytes(seconds=1.0, rate=16000):
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(rate * seconds), np.float32), rate, format="WAV")
    return buf.getvalue()


class FakeASR:
    def __init__(self, nbest):
        self.nb = nbest

    def nbest(self, audios, beams=5):
        return [self.nb for _ in audios]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(app_mod, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(app_mod, "DATA", tmp_path / "data")
    monkeypatch.setenv("HEARD_THRESHOLD", "0.8")
    monkeypatch.delenv("HEARD_SAVE_AUDIO", raising=False)
    return TestClient(app_mod.app)


def use(monkeypatch, nbest):
    monkeypatch.setattr(app_mod, "get_asr", lambda: FakeASR(nbest))


def test_decide_sends_only_above_threshold():
    nb = [{"text": " Water please.", "p": 0.85}, {"text": "Waiter please.", "p": 0.15}]
    assert app_mod.decide(nb, 0.8) == {"decision": "send", "text": "Water please.", "choices": [],
                                       "confidence": 0.85, "threshold": 0.8}
    d = app_mod.decide(nb, 0.9)
    assert d["decision"] == "ask" and d["text"] is None and d["choices"] == ["Water please.", "Waiter please."]
    assert app_mod.decide([{"text": "  ", "p": 1.0}], 0.5)["decision"] == "ask"  # never send an empty sentence
    assert app_mod.decide([], 0.5)["decision"] == "ask"


def test_transcribe_send_and_ask(client, monkeypatch):
    use(monkeypatch, [{"text": "Yes.", "p": 0.95}, {"text": "Yet.", "p": 0.05}])
    r = client.post("/api/transcribe", files={"audio": ("a.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 200 and r.json()["decision"] == "send" and r.json()["text"] == "Yes."
    use(monkeypatch, [{"text": "Fifteen.", "p": 0.5}, {"text": "Fifty.", "p": 0.4}, {"text": "Sixteen.", "p": 0.1}])
    body = client.post("/api/transcribe", files={"audio": ("a.wav", wav_bytes(), "audio/wav")}).json()
    assert body["decision"] == "ask" and body["choices"] == ["Fifteen.", "Fifty.", "Sixteen."]


@pytest.mark.parametrize("raw,code", [(b"not audio", 400), (None, 400)])
def test_transcribe_rejects_bad_audio(client, monkeypatch, raw, code):
    use(monkeypatch, [{"text": "x", "p": 1.0}])
    data = raw if raw is not None else wav_bytes(rate=8000)  # wrong sample rate
    assert client.post("/api/transcribe", files={"audio": ("a.wav", data, "audio/wav")}).status_code == code


def test_transcribe_rejects_too_long(client, monkeypatch):
    use(monkeypatch, [{"text": "x", "p": 1.0}])
    r = client.post("/api/transcribe", files={"audio": ("a.wav", wav_bytes(seconds=31), "audio/wav")})
    assert r.status_code == 400


def test_feedback_and_logging(client, monkeypatch, tmp_path):
    monkeypatch.setenv("HEARD_SAVE_AUDIO", "1")
    use(monkeypatch, [{"text": "Fifteen.", "p": 0.5}, {"text": "Fifty.", "p": 0.4}])
    rid = client.post("/api/transcribe", files={"audio": ("a.wav", wav_bytes(), "audio/wav")}).json()["id"]
    assert client.post("/api/feedback", json={"id": rid, "action": "chosen", "text": "Fifty."}).json() == {"ok": True}
    assert client.post("/api/feedback", json={"id": rid, "action": "delete"}).status_code == 400
    events = [json.loads(line) for line in (tmp_path / "data" / "events.jsonl").read_text().splitlines()]
    assert [e["type"] for e in events] == ["transcribe", "feedback"] and events[1]["text"] == "Fifty."
    assert (tmp_path / "data" / "clips" / f"{rid}.wav").exists()


def test_verify_and_threshold_from_results(client, monkeypatch, tmp_path):
    assert client.get("/api/verify").json() == {}
    g2 = tmp_path / "results" / "g2" / "whisper-small"
    (g2 / "base").mkdir(parents=True)
    (g2 / "compare.json").write_text(json.dumps({"base": {"n": 10, "heard_wrong_message_rate": 0.02}}))
    (g2 / "base" / "summary.json").write_text(json.dumps({"at_pooled_threshold": {"threshold": 0.73}}))
    assert client.get("/api/verify").json()["conditions"]["base"]["n"] == 10
    monkeypatch.delenv("HEARD_THRESHOLD")
    assert app_mod.threshold() == 0.73


def test_index_and_static(client):
    assert "Tap to talk" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_demo_is_off_by_default_then_lists_and_serves_clips(client, monkeypatch, tmp_path):
    d = tmp_path / "demo"
    d.mkdir()
    (d / "clip1.wav").write_bytes(wav_bytes())
    (d / "secret.wav").write_bytes(wav_bytes())
    (d / "clips.json").write_text(json.dumps([{"file": "clip1.wav", "uid": "M02_x", "speaker": "M02", "said": "floor"}]))
    monkeypatch.delenv("HEARD_DEMO_DIR", raising=False)
    assert client.get("/api/demo").json() == {"clips": []}
    assert client.get("/api/demo/clip1.wav").status_code == 404
    monkeypatch.setenv("HEARD_DEMO_DIR", str(d))
    assert client.get("/api/demo").json()["clips"][0]["said"] == "floor"
    r = client.get("/api/demo/clip1.wav")
    assert r.status_code == 200 and r.content[:4] == b"RIFF"
    for bad in ("secret.wav", "clips.json", "clip9.wav"):
        assert client.get(f"/api/demo/{bad}").status_code == 404
