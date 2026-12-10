"""Checks the transformers generate() contract Heard relies on, using a tiny random Whisper (no download)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from heard.asr import generate_kwargs  # noqa: E402
from heard.evaluate import summarize  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    cfg = transformers.WhisperConfig(
        vocab_size=60, num_mel_bins=80, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, d_model=16,
        max_source_positions=1500, max_target_positions=128, decoder_start_token_id=1,  # real Whisper: 448
        pad_token_id=0, eos_token_id=2, bos_token_id=1)
    torch.manual_seed(0)
    return transformers.WhisperForConditionalGeneration(cfg).eval()


def test_nbest_generate_returns_beam_scores(tiny):
    beams = 4
    feats = torch.randn(3, 80, 3000)
    with torch.inference_mode():
        out = tiny.generate(feats, **generate_kwargs(tiny, beams, max_new_tokens=8))
    assert out.sequences.shape[0] == 3 * beams
    assert out.sequences_scores.shape == (3 * beams,)
    assert torch.isfinite(out.sequences_scores).all()


def test_nbest_whisper_end_to_end_shapes(tiny):
    from heard.asr import NBestWhisper

    class Proc:  # real feature extractor, stub tokenizer (a real one needs downloaded vocab files)
        feature_extractor = transformers.WhisperFeatureExtractor()

        @staticmethod
        def batch_decode(seqs, skip_special_tokens=True):
            return ["Yes." if i % 2 else "yes" for i in range(len(seqs))]

    asr = NBestWhisper(tiny, Proc(), device="cpu")
    audios = [np.zeros(8000, np.float32), np.zeros(16000, np.float32)]
    out = asr.nbest(audios, beams=2)
    assert len(out) == 2
    assert all(len(nb) == 1 and nb[0]["norm"] == "yes" and abs(nb[0]["p"] - 1) < 1e-5 for nb in out)


def test_from_pretrained_accepts_dtype_kwarg(tiny, tmp_path):
    tiny.save_pretrained(tmp_path)
    m = transformers.WhisperForConditionalGeneration.from_pretrained(tmp_path, dtype=torch.float32)
    assert next(m.parameters()).dtype == torch.float32


def test_summarize_on_synthetic_predictions():
    rng = np.random.default_rng(0)
    rows = []
    for s in ["F01", "M01", "M03"]:
        for i in range(40):
            ok = rng.random() < 0.6
            p = float(rng.uniform(0.6, 1.0) if ok else rng.uniform(0.2, 0.8))
            ref = f"w{i}" if i % 2 else f"w{i} b c"
            top = ref if ok else "zzz"
            rows.append({"uid": f"{s}_{i}", "speaker": s, "ref": ref, "n_words": len(ref.split()),
                         "nbest": [{"norm": top, "p": p, "logp": -1.0}, {"norm": ref, "p": 1 - p, "logp": -2.0}]})
    s = summarize(rows, k=3, target=0.9)
    o = s["overall"]
    assert o["n"] == 120 and o["top3_acc"] == 1.0
    assert o["heard_wrong_message_rate"] <= o["plain_wrong_message_rate"]
    assert o["heard_communication_success"] >= o["sentence_acc"]
    assert set(s["per_speaker"]) == {"F01", "M01", "M03"}
    assert s["auroc"]["posterior"] > 0.5


def test_pick_dtype_defaults_and_override(monkeypatch):
    from heard.asr import pick_dtype
    monkeypatch.delenv("HEARD_DTYPE", raising=False)
    assert pick_dtype("cpu") == torch.float32
    assert pick_dtype("mps") == torch.float16
    monkeypatch.setenv("HEARD_DTYPE", "fp32")
    assert pick_dtype("mps") == torch.float32


def test_nbest_whisper_casts_model_to_dtype(tiny):
    from heard.asr import NBestWhisper
    asr = NBestWhisper(tiny, object(), device="cpu", dtype=torch.float32)
    assert asr.dtype == torch.float32 and next(asr.model.parameters()).dtype == torch.float32
