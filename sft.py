"""Supervised fine-tuning on HuggingFaceTB/smol-smoltalk (full train split, one pass).

Starts from the pretrained checkpoint, trains only on assistant tokens, and writes
a checkpoint in the same format as train_moe.py so infer.py can load it.

  python sft.py                       # full run, settings from config.yaml [sft]
  python sft.py --max-examples 200    # quick test on a few conversations
"""
import argparse
import json
import os
from dataclasses import asdict, replace

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from configs.moe_config import MoEModelConfig, load_settings
from models.moe_llm import MoEMinimalLLM
from training.trainer import save_checkpoint, setup_muon_optimizer
from utils.helpers import set_seed


def encode_conversation(messages, tokenizer, eos_id):
    """Return (ids, mask) for one conversation. mask is 1 only on assistant content and its end token."""
    ids, mask = [], []

    def add(text, train):
        piece = tokenizer.encode(text, add_special_tokens=False)
        ids.extend(piece)
        mask.extend([1 if train else 0] * len(piece))

    for m in messages:
        role, content = m["role"], m["content"]
        if role == "assistant":
            add("Assistant: ", False)
            add(content, True)
            ids.append(eos_id)
            mask.append(1)
        else:
            label = "System" if role == "system" else "User"
            add(f"{label}: {content}\n", False)
    ids.append(eos_id)  # separates conversations
    mask.append(0)
    return ids, mask


def build_cache(config, tokenizer, sft, max_examples, cache_dir):
    """Stream conversations, pack them into one token stream on disk: uint16 ids and uint8 mask."""
    os.makedirs(cache_dir, exist_ok=True)
    tag = f"{sft['dataset_name'].replace('/', '_')}_{max_examples or 'all'}_{config.max_seq_len}"
    ids_path = os.path.join(cache_dir, f"sft_{tag}.ids.bin")
    mask_path = os.path.join(cache_dir, f"sft_{tag}.mask.bin")
    meta_path = ids_path + ".json"
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        print(f"Using cached SFT tokens: {meta['num_tokens']:,} tokens from {meta['num_conversations']:,} conversations")
        return ids_path, mask_path, meta["num_tokens"]

    dataset = load_dataset(sft["dataset_name"], split=sft["dataset_split"], streaming=True, token=False)
    eos_id = tokenizer.eos_token_id
    written, convs = 0, 0
    with open(ids_path, "wb") as fi, open(mask_path, "wb") as fm:
        for row in tqdm(dataset, desc="Tokenizing SFT", unit="conv", total=max_examples):
            if max_examples and convs >= max_examples:
                break
            ids, mask = encode_conversation(row["messages"], tokenizer, eos_id)
            np.asarray(ids, dtype=np.uint16).tofile(fi)
            np.asarray(mask, dtype=np.uint8).tofile(fm)
            written += len(ids)
            convs += 1
    with open(meta_path, "w") as f:
        json.dump({"num_tokens": written, "num_conversations": convs}, f)
    print(f"Cached {written:,} tokens from {convs:,} conversations")
    return ids_path, mask_path, written


class SFTWindows(Dataset):
    """Non-overlapping windows of seq_len tokens. Yields (x, y, loss_mask) where loss_mask marks targets to score."""

    def __init__(self, ids, mask, seq_len, start, end):
        self.ids, self.mask, self.seq_len = ids, mask, seq_len
        self.start = start
        self.n = (end - start - 1) // seq_len

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        s = self.start + i * self.seq_len
        x = self.ids[s:s + self.seq_len + 1].astype(np.int64)
        m = self.mask[s + 1:s + self.seq_len + 1].astype(np.float32)
        return torch.from_numpy(x[:-1]), torch.from_numpy(x[1:]), torch.from_numpy(m)


def masked_loss(model, x, y, m, config, device):
    """Mean cross-entropy over masked (assistant) tokens, plus the MoE auxiliary loss."""
    with autocast("cuda", dtype=torch.float16, enabled=config.use_amp and device.type == "cuda"):
        logits, aux = model(x, return_aux_loss=True)
        ce = F.cross_entropy(logits.float().view(-1, config.vocab_size), y.view(-1), reduction="none")
    denom = m.sum().clamp(min=1.0)
    loss = (ce * m.view(-1)).sum() / denom
    if aux is not None:
        loss = loss + aux
    return loss


@torch.no_grad()
def evaluate(model, loader, config, device, max_batches):
    model.eval()
    total, count, correct = 0.0, 0.0, 0.0
    for i, (x, y, m) in enumerate(loader):
        if i >= max_batches:
            break
        x, y, m = x.to(device), y.to(device), m.to(device)
        with autocast("cuda", dtype=torch.float16, enabled=config.use_amp and device.type == "cuda"):
            logits = model(x, return_aux_loss=False)
        ce = F.cross_entropy(logits.float().view(-1, config.vocab_size), y.view(-1), reduction="none")
        total += (ce * m.view(-1)).sum().item()
        correct += ((logits.argmax(-1) == y).float().view(-1) * m.view(-1)).sum().item()
        count += m.sum().item()
    model.train()
    count = max(count, 1.0)
    loss = total / count
    return loss, correct / count


def main():
    settings = load_settings()
    sft = settings["sft"]
    parser = argparse.ArgumentParser(description="SFT Lumen on smol-smoltalk. Defaults come from config.yaml [sft].")
    parser.add_argument("--checkpoint", default=os.path.join(settings["paths"]["out_dir"], settings["paths"]["checkpoint_name"]))
    parser.add_argument("--max-examples", type=int, help="only use this many conversations (for testing)")
    parser.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (for testing)")
    parser.add_argument("--out-dir", default=settings["paths"]["out_dir"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    base = MoEModelConfig(**ckpt["config"])
    config = replace(base,
                     dataset_name=sft["dataset_name"], dataset_split=sft["dataset_split"],
                     muon_lr=sft["muon_lr"], adamw_lr=sft["adamw_lr"], weight_decay=sft["weight_decay"],
                     grad_clip=sft["grad_clip"], warmup_fraction=sft["warmup_fraction"],
                     min_lr_fraction=sft["min_lr_fraction"], dropout=sft["dropout"],
                     gradient_accumulation_steps=sft["gradient_accumulation_steps"],
                     batch_size=sft["batch_size"], eval_every=sft["eval_every"],
                     eval_steps=sft["eval_steps"], checkpoint_every=sft["checkpoint_every"])
    set_seed(config.seed)

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, token=False)
    assert tokenizer.eos_token_id < config.vocab_size <= 65536

    ids_path, mask_path, total = build_cache(config, tokenizer, sft, args.max_examples,
                                             config.data_cache_dir)
    ids = np.memmap(ids_path, dtype=np.uint16, mode="r")
    mask = np.memmap(mask_path, dtype=np.uint8, mode="r")
    split = int(total * (1 - sft["val_fraction"]))
    train_ds = SFTWindows(ids, mask, config.max_seq_len, 0, split)
    val_ds = SFTWindows(ids, mask, config.max_seq_len, split, total)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0)
    print(f"Windows: {len(train_ds):,} train, {len(val_ds):,} val ({config.max_seq_len} tokens each)")

    model = MoEMinimalLLM(config).to(device)
    model.load_state_dict(ckpt["model"])
    optimizers = setup_muon_optimizer(model, config)
    scaler = GradScaler() if config.use_amp and device.type == "cuda" else None

    accum = config.gradient_accumulation_steps
    total_steps = len(train_loader) // accum
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * config.warmup_fraction))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        floor = config.min_lr_fraction
        return floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * progress))

    schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda) for o in optimizers]
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "sft_checkpoint.pt")
    print(f"Optimizer steps: {total_steps} ({accum} micro-batches each)")

    model.train()
    opt_step, micro = 0, 0
    running = 0.0
    pbar = tqdm(total=total_steps, desc="SFT")
    done = False
    while not done:
        for x, y, m in train_loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            loss = masked_loss(model, x, y, m, config, device) / accum
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += loss.item()
            micro += 1
            if micro % accum:
                continue
            if scaler:
                for o in optimizers:
                    scaler.unscale_(o)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            for o in optimizers:
                if scaler:
                    scaler.step(o)
                else:
                    o.step()
                o.zero_grad()
            if scaler:
                scaler.update()
            for s in schedulers:
                s.step()
            opt_step += 1
            pbar.update(1)
            if opt_step % 100 == 0:
                pbar.set_postfix(loss=f"{running / 100:.4f}")
                running = 0.0
            if opt_step % config.eval_every == 0:
                vl, va = evaluate(model, val_loader, config, device, config.eval_steps)
                print(f"\nStep {opt_step}: val loss {vl:.4f}, token acc {va:.4f}")
            if opt_step % config.checkpoint_every == 0:
                save_checkpoint(model, config, ckpt_path)
            if opt_step >= total_steps:
                done = True
                break
    pbar.close()

    vl, va = evaluate(model, val_loader, config, device, max(len(val_loader), 1))
    print(f"Final val loss {vl:.4f}, token acc {va:.4f} (assistant tokens only)")
    save_checkpoint(model, config, ckpt_path)
    print(f"Saved {ckpt_path}")


if __name__ == "__main__":
    main()
