"""Whisper with an n-best list and a posterior over distinct normalized transcripts."""
import os

import numpy as np

from .text import normalize


def merge(items: list[tuple[str, float]]) -> list[dict]:
    """Group beam hypotheses by normalized text; posterior = softmax of beam scores, summed per group."""
    if not items:
        return []
    s = np.array([sc for _, sc in items], dtype=float)
    w = np.exp(s - s.max())
    w /= w.sum()
    groups: dict[str, dict] = {}
    for (raw, sc), p in zip(items, w):
        n = normalize(raw)
        g = groups.setdefault(n, {"text": raw.strip(), "norm": n, "logp": round(float(sc), 6), "p": 0.0})
        g["p"] += float(p)
    for g in groups.values():
        g["p"] = round(g["p"], 6)
    return sorted(groups.values(), key=lambda g: -g["p"])


def pick_device() -> str:
    import torch
    if os.environ.get("HEARD_DEVICE"):
        return os.environ["HEARD_DEVICE"]
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(device: str):
    """fp16 on Apple GPUs (beam decoding is about 2x faster there), fp32 elsewhere; HEARD_DTYPE overrides."""
    import torch
    name = os.environ.get("HEARD_DTYPE") or ("fp16" if device == "mps" else "fp32")
    return {"fp16": torch.float16, "fp32": torch.float32}[name]


def generate_kwargs(model, beams: int, max_new_tokens: int = 64) -> dict:
    kw = dict(num_beams=beams, num_return_sequences=beams, return_dict_in_generate=True,
              output_scores=True, max_new_tokens=max_new_tokens)
    if getattr(model.generation_config, "lang_to_id", None):
        kw.update(language="en", task="transcribe")
    return kw


class NBestWhisper:
    def __init__(self, model, proc, device: str | None = None, dtype=None):
        self.device = device or pick_device()
        self.dtype = dtype or pick_dtype(self.device)
        self.proc = proc
        self.model = model.to(self.device, self.dtype).eval()

    @classmethod
    def from_pretrained(cls, model_id: str, adapter: str | None = None, device: str | None = None):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=torch.float32)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        return cls(model, WhisperProcessor.from_pretrained(model_id), device)

    def nbest(self, audios: list[np.ndarray], beams: int = 5) -> list[list[dict]]:
        import torch
        feats = self.proc.feature_extractor(audios, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            out = self.model.generate(feats.to(self.device, self.dtype), **generate_kwargs(self.model, beams))
        texts = self.proc.batch_decode(out.sequences, skip_special_tokens=True)
        scores = out.sequences_scores.float().cpu().numpy()
        del out
        if self.device == "mps":  # the MPS allocator otherwise keeps ~15 GB of beam-search buffers and runs out
            torch.mps.empty_cache()
        return [merge(list(zip(texts[i * beams:(i + 1) * beams], scores[i * beams:(i + 1) * beams])))
                for i in range(len(audios))]
