"""LoRA training and the G2/G3 pipeline on a tiny random Whisper with a stub tokenizer (no downloads)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from heard import g2  # noqa: E402
from heard.asr import NBestWhisper  # noqa: E402
from heard.train import attach_lora, collate, fit, label_ids  # noqa: E402
from tests.test_pipeline import _tree  # noqa: E402

SPECIAL = {"<|en|>": 3, "<|transcribe|>": 4, "<|notimestamps|>": 5, "<|endoftext|>": 2}


class StubTokenizer:
    def convert_tokens_to_ids(self, tokens):
        return [SPECIAL[t] for t in tokens] if isinstance(tokens, list) else SPECIAL[tokens]

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[7 + ord(c) % 40 for c in text])


class StubProc:
    feature_extractor = transformers.WhisperFeatureExtractor()
    tokenizer = StubTokenizer()

    @staticmethod
    def batch_decode(seqs, skip_special_tokens=True):
        return ["Yes." for _ in range(len(seqs))]


def tiny_model():
    cfg = transformers.WhisperConfig(
        vocab_size=60, num_mel_bins=80, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, d_model=16,
        max_source_positions=1500, max_target_positions=128, decoder_start_token_id=1,
        pad_token_id=0, eos_token_id=2, bos_token_id=1)
    torch.manual_seed(0)
    m = transformers.WhisperForConditionalGeneration(cfg)
    # Random init uses std 0.02 for the (tied) output embedding, which keeps logits near-uniform and
    # leaves frozen-base LoRA unable to move them; trained Whisper embeddings are far larger.
    m.model.decoder.embed_tokens.weight.data.normal_(0, 1.0)
    return m


def test_label_ids_and_collate():
    ids = label_ids(StubTokenizer(), "Yes")
    assert ids[:3] == [3, 4, 5] and ids[-1] == 2 and len(ids) == 3 + 4 + 1  # " Yes" = 4 chars
    feats, labels = collate(StubProc(), [np.zeros(8000, np.float32)] * 2, ["Yes", "No way"])
    assert feats.shape == (2, 80, 3000)
    assert labels.shape == (2, 3 + 7 + 1) and (labels[0, 8:] == -100).all() and (labels[1] != -100).all()


def test_fit_reduces_loss_and_adapter_reloads(tmp_path):
    t = np.arange(8000) / 16000  # distinct tones, so each clip is learnably different
    audio = {f"a{i}": (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32) for i, f in enumerate([200, 700, 1800, 4000])}
    items = [("a0", "yes"), ("a1", "no"), ("a2", "help me"), ("a3", "water")]
    model = attach_lora(tiny_model())
    info = fit(model, StubProc(), items, tmp_path / "base", epochs=40, lr=1e-2, batch=2, accum=1,
               load_audio=audio.__getitem__, log=lambda m: None)
    assert info["last_loss"] < 0.5 * info["first_loss"], info
    assert (tmp_path / "base" / "adapter_config.json").exists()

    again = attach_lora(tiny_model(), init_adapter=str(tmp_path / "base"))
    assert any(p.requires_grad for p in again.parameters())
    merged = peft.PeftModel.from_pretrained(tiny_model(), str(tmp_path / "base")).merge_and_unload()
    out = NBestWhisper(merged, StubProc(), device="cpu").nbest([audio["a0"]], beams=2)
    assert out[0][0]["norm"] == "yes"


def test_enroll_items_distinct_first_and_nested():
    from heard.split import make_fold
    from tests.test_core import _corpus
    f = make_fold(_corpus(), "F01")
    k10, k25 = g2.enroll_items(f, 10, 0), g2.enroll_items(f, 25, 0)
    assert k25[:10] == k10
    texts = [t for _, t in k10]
    assert len(set(texts)) == len(texts)
    assert not {t for _, t in k25} & f.test_prompts


def test_g2_pipeline_trains_evaluates_and_resumes(tmp_path, monkeypatch):
    from heard import prepare
    _tree(tmp_path / "TORGO")
    manifest = tmp_path / "m.csv"
    prepare.main(["--root", str(tmp_path / "TORGO"), "--manifest", str(manifest), "--splits", str(tmp_path / "s.json")])

    calls = {"fit": 0}
    real_fit = g2.fit

    def counting_fit(*args, **kw):
        calls["fit"] += 1
        return real_fit(*args, **kw)

    def make_asr(model_id, adapter):
        m = peft.PeftModel.from_pretrained(tiny_model(), str(adapter)).merge_and_unload()
        return NBestWhisper(m, StubProc(), device="cpu")

    monkeypatch.setattr(g2, "fit", counting_fit)
    monkeypatch.setattr(g2, "_load_model", lambda mid: tiny_model())
    monkeypatch.setattr(g2, "_load_proc", lambda mid: StubProc())
    monkeypatch.setattr(g2, "_make_asr", make_asr)
    argv = ["--manifest", str(manifest), "--model", "tiny/whisper", "--adapters", str(tmp_path / "ad"),
            "--out", str(tmp_path / "g2"), "--ks", "2", "--max-steps", "2", "--device", "cpu", "--folds", "F01", "M01"]
    g2.main(argv)
    assert calls["fit"] == 4  # 2 folds x (base, k2)
    for spk in ("F01", "M01"):
        for cond in ("base", "k2"):
            assert (tmp_path / "ad" / "whisper" / spk / cond / "adapter_config.json").exists()
    rows = (tmp_path / "g2" / "k2" / "predictions.jsonl").read_text().splitlines()
    assert len(rows) == 8 and {json.loads(r)["speaker"] for r in rows} == {"F01", "M01"}
    cmp = json.loads((tmp_path / "g2" / "compare.json").read_text())
    assert set(cmp) == {"base", "k2"} and cmp["k2"]["n"] == 8

    g2.main(argv)  # resume: nothing retrained, nothing re-predicted
    assert calls["fit"] == 4
    assert len((tmp_path / "g2" / "k2" / "predictions.jsonl").read_text().splitlines()) == 8
