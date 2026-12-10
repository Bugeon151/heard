"""LoRA fine-tuning of Whisper on TORGO utterances (base adaptation and per-speaker enrollment)."""
import json
import math
import random
import time
from pathlib import Path

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]
PREFIX_TOKENS = ("<|en|>", "<|transcribe|>", "<|notimestamps|>")


def label_ids(tokenizer, text: str) -> list[int]:
    """Decoder targets: language/task prefix + text + <|endoftext|> (the start token is added by shift-right)."""
    prefix = tokenizer.convert_tokens_to_ids(list(PREFIX_TOKENS))
    body = tokenizer(" " + text.strip(), add_special_tokens=False).input_ids
    return [*prefix, *body, tokenizer.convert_tokens_to_ids("<|endoftext|>")]


def collate(proc, audios, texts):
    import torch
    feats = proc.feature_extractor(audios, sampling_rate=16000, return_tensors="pt").input_features
    ids = [label_ids(proc.tokenizer, t) for t in texts]
    n = max(map(len, ids))
    labels = torch.full((len(ids), n), -100, dtype=torch.long)
    for i, seq in enumerate(ids):
        labels[i, :len(seq)] = torch.tensor(seq)
    return feats, labels


def attach_lora(model, init_adapter: str | None = None, r: int = 16):
    from peft import LoraConfig, PeftModel, get_peft_model
    if init_adapter:
        return PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    return get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=LORA_TARGETS))


def fit(model, proc, items: list[tuple], out_dir: Path, *, epochs: float = 2.0, lr: float = 5e-4,
        batch: int = 4, accum: int = 2, seed: int = 0, device: str = "cpu", load_audio=None,
        max_steps: int = 0, log=print) -> dict:
    """Train an already LoRA-wrapped model on (wav_path, text) items; save the adapter to out_dir."""
    import torch
    if not items:
        raise ValueError("no training items")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    per_epoch = math.ceil(len(items) / (batch * accum))
    total = max(1, min(max_steps or 10**9, math.ceil(per_epoch * epochs)))
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    order, losses, step, t0 = [], [], 0, time.time()
    while step < total:
        while len(order) < batch * accum:  # fewer items than one optimizer step: cycle reshuffled copies
            order += rng.sample(items, len(items))
        opt.zero_grad()
        acc = 0.0
        for _ in range(accum):
            chunk, order = order[:batch], order[batch:]
            feats, labels = collate(proc, [load_audio(p) for p, _ in chunk], [t for _, t in chunk])
            loss = model(input_features=feats.to(device), labels=labels.to(device)).loss / accum
            loss.backward()
            acc += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        losses.append(acc)
        if device == "mps" and step % 10 == 0:  # release cached buffers so long runs do not exhaust memory
            torch.mps.empty_cache()
        if step == 1 or step % 20 == 0 or step == total:
            log(f"step {step}/{total}  loss {acc:.4f}  {time.time() - t0:.0f}s")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    info = {"n_items": len(items), "steps": total, "epochs": epochs, "lr": lr, "batch": batch, "accum": accum,
            "seed": seed, "first_loss": losses[0], "last_loss": sum(losses[-10:]) / len(losses[-10:]),
            "wall_s": time.time() - t0, "device": device}
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=1))
    return info
