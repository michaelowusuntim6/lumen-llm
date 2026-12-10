import argparse
import json
import os
from dataclasses import asdict

import torch
import time
from torch.utils.data import DataLoader

from configs.moe_config import load_settings, make_model_config
from data.loader import load_and_cache_data
from data.dataset import TextTokenDataset
from training.trainer import train_moe_model
from utils.helpers import set_seed


def resolve_out_dir(cli_value, settings):
    """--out-dir wins, then the Kaggle output folder when running on Kaggle, then paths.out_dir."""
    if cli_value:
        return cli_value
    if os.path.isdir("/kaggle/working"):
        return settings["kaggle"]["output_dir"]
    return settings["paths"]["out_dir"]


def main():
    """Train the MoE model. Every default comes from config.yaml."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Train Lumen. Defaults come from config.yaml.")
    parser.add_argument("--num-documents", type=int, help="override data.num_documents")
    parser.add_argument("--max-tokens", type=int, help="override data.max_tokens")
    parser.add_argument("--max-steps", type=int, help="override training.max_steps")
    parser.add_argument("--out-dir", help="override where checkpoint and results are written")
    args = parser.parse_args()
    overrides = {k: v for k, v in dict(num_documents=args.num_documents,
                                       max_tokens=args.max_tokens,
                                       max_steps=args.max_steps).items() if v is not None}
    out_dir = resolve_out_dir(args.out_dir, settings)
    paths = settings["paths"]

    # Check system
    print(f"🔍 Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    config = make_model_config(**overrides)
    set_seed(config.seed)

    # Loading data sets config.vocab_size from the tokenizer
    tokenizer, tokens = load_and_cache_data(config)

    # Train/val split
    val_token_start = int(len(tokens) * (1 - config.val_fraction))
    train_token = tokens[:val_token_start]
    val_token = tokens[val_token_start:]

    train_dataset = TextTokenDataset(train_token, config.max_seq_len)
    val_dataset = TextTokenDataset(val_token, config.max_seq_len)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True,
                              num_workers=config.dataloader_workers)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False,
                            num_workers=config.dataloader_workers)

    print(f"📊 Dataset: {len(train_dataset)} train, {len(val_dataset)} val samples")

    # Train MoE model
    print(f"\n{'='*60}")
    print(f"🧪 TRAINING: Mixture of Experts Model")
    print(f"{'='*60}")

    print(f"\n📋 MoE Model Configuration:")
    print(f"   Architecture: {config.d_model}d, {config.n_layers}L, {config.n_heads}H, {config.d_ff}ff")
    print(f"   MoE: {config.num_experts} experts, top-{config.expert_top_k} routing, "
          f"{config.num_shared_experts} shared")
    print(f"   Training: {config.max_steps} steps, batch size {config.batch_size}")
    print(f"   Data: {config.max_tokens:,} tokens, seq_len {config.max_seq_len}")
    print(f"   Output: {out_dir}")

    # Train model
    os.makedirs(out_dir, exist_ok=True)
    start_time = time.time()
    model, final_metrics = train_moe_model(config, train_loader, val_loader,
                                           plot_path=os.path.join(out_dir, paths["plot_name"]),
                                           checkpoint_path=os.path.join(out_dir, paths["checkpoint_name"]))
    total_time = time.time() - start_time

    print(f"\n🎯 MoE Model Results:")
    print(f"⏱️ Training time: {total_time/60:.1f} minutes")
    print(f"🏆 Final Results:")
    print(f"   Validation Loss: {final_metrics['val_loss']:.4f}")
    print(f"   Validation Accuracy: {final_metrics['val_accuracy']:.4f}")
    print(f"   Validation Perplexity: {final_metrics['val_perplexity']:.2f}")
    print(f"{'='*60}")

    # Save checkpoint and a machine-readable report
    torch.save({"model": model.state_dict(), "config": asdict(config)},
               os.path.join(out_dir, paths["checkpoint_name"]))
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    tokens_seen = config.max_steps * config.batch_size * config.max_seq_len
    report = {
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "train_minutes": total_time / 60,
        "micro_batches": config.max_steps,
        "train_tokens_processed": tokens_seen,
        "tokens_per_sec": tokens_seen / total_time,
        "peak_gpu_mem_gb": peak_gb,
        "data_tokens": len(tokens),
        "final": final_metrics,
        "config": asdict(config),
    }
    with open(os.path.join(out_dir, paths["results_name"]), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"💾 Saved {out_dir}/{paths['checkpoint_name']} and {paths['results_name']}")
    print(f"⚡ {report['tokens_per_sec']:,.0f} tokens/s, peak GPU mem {peak_gb}")


if __name__ == "__main__":
    main()
