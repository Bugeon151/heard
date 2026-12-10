"""Speed and memory check for Whisper n-best decoding and LoRA steps on this machine.

python -m heard.diag --manifest ~/.cache/heard/manifest.csv
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np

from .asr import generate_kwargs
from .evaluate import load_audio
from .torgo import read_manifest


def mem():
    import torch
    if torch.backends.mps.is_available():
        return round(torch.mps.driver_allocated_memory() / 2**30, 2)
    return 0.0


def free():
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load(model_id, device, dtype, attn=None):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    kw = {"dtype": dtype}
    if attn:
        kw["attn_implementation"] = attn
    m = WhisperForConditionalGeneration.from_pretrained(model_id, **kw).to(device).eval()
    return m, WhisperProcessor.from_pretrained(model_id)


def decode(model_id, audios, device, dtype_name, beams, batch, clear, attn=None):
    import torch
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[dtype_name]
    m, p = load(model_id, device, dtype, attn)
    times, mems, texts = [], [], []
    for i in range(0, len(audios), batch):
        feats = p.feature_extractor(audios[i:i + batch], sampling_rate=16000, return_tensors="pt").input_features
        t = time.time()
        with torch.inference_mode():
            out = m.generate(feats.to(device, dtype), **generate_kwargs(m, beams))
        if device == "mps":
            torch.mps.synchronize()
        times.append(time.time() - t)
        texts += p.batch_decode(out.sequences[::beams], skip_special_tokens=True)
        del out, feats
        if clear:
            free()
        mems.append(mem())
    del m
    free()
    return {"s_per_utt": round(sum(times) / len(audios), 3), "first_batch_s": round(times[0], 2),
            "last_batch_s": round(times[-1], 2), "mem_gb": mems, "sample": texts[:2]}


def train_steps(model_id, audios, texts, device, dtype_name, steps=6, batch=4):
    import torch
    from .train import attach_lora, collate
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[dtype_name]
    m, p = load(model_id, "cpu", torch.float32)
    m = attach_lora(m).to(device)
    if dtype_name == "fp16":
        m = m.to(dtype)
        for n, prm in m.named_parameters():
            if prm.requires_grad:
                prm.data = prm.data.float()
    m.train()
    opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=1e-4)
    times, losses = [], []
    for s in range(steps):
        j = (s * batch) % len(audios)
        feats, labels = collate(p, audios[j:j + batch], texts[j:j + batch])
        t = time.time()
        loss = m(input_features=feats.to(device, dtype), labels=labels.to(device)).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        if device == "mps":
            torch.mps.synchronize()
        times.append(time.time() - t)
        losses.append(round(float(loss), 3))
    del m, opt
    free()
    return {"s_per_step_after_first": round(float(np.mean(times[1:])), 3), "first_step_s": round(times[0], 2),
            "losses": losses, "mem_gb": mem()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--probe", help=argparse.SUPPRESS)
    a = ap.parse_args()

    utts = [u for u in read_manifest(a.manifest) if u.dysarthric and 1.0 <= u.duration <= 6.0]
    utts = sorted(utts, key=lambda u: u.uid)[: a.n]
    audios = [load_audio(u.wav) for u in utts]
    texts = [u.prompt for u in utts]

    if a.probe:  # run one fp32 beam decode with CPU fallback disabled, to name any op MPS lacks
        print(json.dumps(decode(a.model, audios[:4], "mps", "fp32", 5, 4, True)))
        return

    import torch
    print(json.dumps({"torch": torch.__version__, "n": len(audios),
                      "audio_s": round(sum(len(x) for x in audios) / 16000, 1)}), flush=True)
    env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    r = subprocess.run([sys.executable, "-m", "heard.diag", "--manifest", a.manifest, "--model", a.model,
                        "--n", "4", "--probe", "1"], env=env, capture_output=True, text=True, timeout=900)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    print(json.dumps({"case": "no_cpu_fallback", "rc": r.returncode, "tail": tail}), flush=True)

    cases = [("mps", "fp32", 5, 4, False, None), ("mps", "fp32", 5, 4, True, None),
             ("mps", "fp16", 5, 4, True, None), ("mps", "fp32", 5, 4, True, "eager"),
             ("mps", "fp32", 1, 4, True, None), ("cpu", "fp32", 5, 4, False, None)]
    for dev, dt, beams, batch, clear, attn in cases:
        name = f"decode {dev} {dt} beams{beams} batch{batch} clear={clear} attn={attn or 'default'}"
        try:
            res = decode(a.model, audios, dev, dt, beams, batch, clear, attn)
        except Exception as e:  # noqa: BLE001 - record and move on to the next case
            res = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            free()
        print(json.dumps({"case": name, **res}), flush=True)

    for dev, dt in [("mps", "fp32"), ("mps", "fp16"), ("cpu", "fp32")]:
        try:
            res = train_steps(a.model, audios, texts, dev, dt)
        except Exception as e:  # noqa: BLE001
            res = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            free()
        print(json.dumps({"case": f"train {dev} {dt} batch4", **res}), flush=True)


if __name__ == "__main__":
    main()
