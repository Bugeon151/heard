"""Heard web app: transcribe with an n-best list, send only when confident, otherwise ask.

HEARD_MODEL (default openai/whisper-small), HEARD_ADAPTER (optional LoRA dir),
HEARD_THRESHOLD (auto-send posterior; default read from results, else 0.9),
HEARD_SAVE_AUDIO=1 keeps clips and choices under HEARD_DATA for later personalization.
HEARD_DEMO_DIR (optional) serves held-out test clips listed in its clips.json (see heard/demo.py).

uvicorn heard.app:app --port 8000
"""
import io
import json
import os
import re
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
RESULTS = Path(os.environ.get("HEARD_RESULTS", ROOT / "results"))
DATA = Path(os.environ.get("HEARD_DATA", Path.home() / ".cache" / "heard" / "app"))
MAX_SECONDS = 30

app = FastAPI(title="Heard")


@lru_cache(maxsize=1)
def get_asr():
    from .asr import NBestWhisper
    return NBestWhisper.from_pretrained(os.environ.get("HEARD_MODEL", "openai/whisper-small"),
                                        adapter=os.environ.get("HEARD_ADAPTER") or None)


def threshold() -> float:
    if os.environ.get("HEARD_THRESHOLD"):
        return float(os.environ["HEARD_THRESHOLD"])
    for p in (RESULTS / "g2" / "whisper-small" / "base" / "summary.json", RESULTS / "g1" / "whisper-small" / "summary.json"):
        if p.exists():
            t = json.loads(p.read_text()).get("at_pooled_threshold", {}).get("threshold")
            if t is not None and np.isfinite(t):
                return float(t)
    return 0.9


def decode_wav(raw: bytes) -> np.ndarray:
    import soundfile as sf
    try:
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except Exception as e:  # noqa: BLE001 - any decode failure is a client error
        raise HTTPException(400, "Send 16 kHz mono WAV audio.") from e
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise HTTPException(400, f"Expected 16 kHz audio, got {sr} Hz.")
    if not 0.2 <= len(audio) / 16000 <= MAX_SECONDS:
        raise HTTPException(400, f"Speak for between 0.2 and {MAX_SECONDS} seconds.")
    return audio


def decide(nbest: list[dict], t: float, k: int = 3) -> dict:
    top = nbest[0] if nbest else {"text": "", "p": 0.0}
    send = bool(top["text"].strip()) and top["p"] >= t
    choices = [h["text"].strip() for h in nbest if h["text"].strip()][:k]
    return {"decision": "send" if send else "ask", "text": top["text"].strip() if send else None,
            "choices": [] if send else choices, "confidence": round(float(top["p"]), 4), "threshold": t}


def _log(event: dict) -> None:
    if os.environ.get("HEARD_SAVE_AUDIO") != "1":
        return
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "events.jsonl").open("a") as f:
        f.write(json.dumps({"ts": time.time(), **event}) + "\n")


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    raw = await audio.read()
    wav = decode_wav(raw)
    t0 = time.time()
    nbest = get_asr().nbest([wav], beams=5)[0]
    out = {"id": uuid.uuid4().hex, **decide(nbest, threshold()), "latency_ms": round((time.time() - t0) * 1000)}
    if os.environ.get("HEARD_SAVE_AUDIO") == "1":
        (DATA / "clips").mkdir(parents=True, exist_ok=True)
        (DATA / "clips" / f"{out['id']}.wav").write_bytes(raw)
    _log({"type": "transcribe", "id": out["id"], "decision": out["decision"], "nbest": nbest})
    return out


class Feedback(BaseModel):
    id: str
    action: str  # "chosen" | "retry" | "undo"
    text: str | None = None


@app.post("/api/feedback")
def feedback(fb: Feedback):
    if fb.action not in {"chosen", "retry", "undo"}:
        raise HTTPException(400, "action must be chosen, retry or undo")
    _log({"type": "feedback", **fb.model_dump()})
    return {"ok": True}


@app.get("/api/verify")
def verify():
    out = {}
    cmp = RESULTS / "g2" / "whisper-small" / "compare.json"
    if cmp.exists():
        out["conditions"] = json.loads(cmp.read_text())
    for name in ("whisper-small", "whisper-large-v3-turbo"):
        p = RESULTS / "g1" / name / "summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            out.setdefault("zero_shot", {})[name] = {"overall": s["overall"], "auroc": s["auroc"]}
    return out


DEMO_FILE = re.compile(r"clip\d{1,3}\.wav")


def demo_dir() -> Path | None:
    return Path(os.environ["HEARD_DEMO_DIR"]) if os.environ.get("HEARD_DEMO_DIR") else None


@app.get("/api/demo")
def demo():
    d = demo_dir()
    f = d / "clips.json" if d else None
    return {"clips": json.loads(f.read_text()) if f and f.is_file() else []}


@app.get("/api/demo/{name}")
def demo_clip(name: str):
    d = demo_dir()
    if not d or not DEMO_FILE.fullmatch(name) or not (d / name).is_file():
        raise HTTPException(404, "No such demo clip.")
    return FileResponse(d / name, media_type="audio/wav")


@app.get("/api/health")
def health():
    return {"ok": True, "threshold": threshold(), "model": os.environ.get("HEARD_MODEL", "openai/whisper-small")}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
