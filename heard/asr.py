"""Whisper with an n-best list and a posterior over distinct normalized transcripts."""
import os
import unicodedata

import numpy as np

from .text import normalize

PROMPT_TOKENS = ("<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>")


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
    """Arguments for Whisper's own generate(). Kept for reference: on transformers 5.27 it returned
    `beams` copies of the single best hypothesis, so Heard decodes with beam_search() below instead."""
    kw = dict(num_beams=beams, num_return_sequences=beams, return_dict_in_generate=True,
              output_scores=True, max_new_tokens=max_new_tokens)
    if getattr(model.generation_config, "lang_to_id", None):
        kw.update(language="en", task="transcribe")
    return kw


def is_punctuation(s: str) -> bool:
    s = s.strip()
    return bool(s) and "'" not in s and all(unicodedata.category(c)[0] in "PS" for c in s)


def punctuation_token_ids(tokenizer) -> list[int]:
    """Tokens whose text is only punctuation or symbols. Suppressing them makes the beams differ
    by words instead of by '.' versus '!' (which normalize to the same transcript)."""
    vocab = getattr(tokenizer, "get_vocab", None)
    if vocab is None:
        return []
    return sorted(i for tok, i in vocab().items()
                  if not tok.startswith("<|") and is_punctuation(tokenizer.convert_tokens_to_string([tok])))


def decode_settings(model, tokenizer=None) -> dict:
    """English transcription prompt and suppressed tokens (timestamps, punctuation) for plain beam search."""
    gc = model.generation_config
    out = {"prompt": None, "suppress": list(getattr(gc, "suppress_tokens", None) or [])}
    if getattr(gc, "lang_to_id", None) and tokenizer is not None:
        out["prompt"] = tokenizer.convert_tokens_to_ids(list(PROMPT_TOKENS))
        nts = getattr(gc, "no_timestamps_token_id", None)
        if nts is not None:
            out["suppress"] += list(range(nts + 1, model.config.vocab_size))
        out["suppress"] += punctuation_token_ids(tokenizer)
    out["suppress"] = sorted(set(out["suppress"]))
    return out


def beam_search(model, feats, beams: int, settings: dict | None = None, max_new_tokens: int = 64):
    """Standard beam search from transformers' GenerationMixin, returning `beams` distinct hypotheses
    per input with length-normalized scores (sequences_scores)."""
    import torch
    from transformers import GenerationMixin
    settings = settings or {"prompt": None, "suppress": []}
    kw = dict(num_beams=beams, num_return_sequences=beams, return_dict_in_generate=True, output_scores=True,
              max_new_tokens=max_new_tokens, early_stopping=True, length_penalty=1.0)
    if settings["prompt"] is not None:
        kw["decoder_input_ids"] = torch.tensor([settings["prompt"]] * feats.shape[0], device=feats.device)
    if settings["suppress"]:
        kw["suppress_tokens"] = settings["suppress"]
    return GenerationMixin.generate(model, input_features=feats, **kw)


class NBestWhisper:
    def __init__(self, model, proc, device: str | None = None, dtype=None):
        self.device = device or pick_device()
        self.dtype = dtype or pick_dtype(self.device)
        self.proc = proc
        self.model = model.to(self.device, self.dtype).eval()
        self.settings = decode_settings(self.model, getattr(proc, "tokenizer", None))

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
            out = beam_search(self.model, feats.to(self.device, self.dtype), beams, self.settings)
        texts = self.proc.batch_decode(out.sequences, skip_special_tokens=True)
        scores = out.sequences_scores.float().cpu().numpy()
        del out
        if self.device == "mps":  # the MPS allocator otherwise keeps ~15 GB of beam-search buffers and runs out
            torch.mps.empty_cache()
        return [merge(list(zip(texts[i * beams:(i + 1) * beams], scores[i * beams:(i + 1) * beams])))
                for i in range(len(audios))]
