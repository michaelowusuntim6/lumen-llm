"""Generate text from a trained Lumen checkpoint.

Defaults come from config.yaml. Example:
  python infer.py --checkpoint kaggle_outputs/out/moe_checkpoint.pt --prompt "The water cycle"
"""
import argparse
import os

import torch
from transformers import AutoTokenizer

from configs.moe_config import MoEModelConfig, load_settings
from models.moe_llm import MoEMinimalLLM


def main():
    settings = load_settings()
    inf = settings["inference"]
    default_ckpt = os.path.join(settings["paths"]["out_dir"], settings["paths"]["checkpoint_name"])
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=default_ckpt)
    parser.add_argument("--prompt", default=inf["prompt"])
    parser.add_argument("--max-new-tokens", type=int, default=inf["max_new_tokens"])
    parser.add_argument("--temperature", type=float, default=inf["temperature"], help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=inf["top_k"], help="0 = disable")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = MoEModelConfig(**ckpt["config"])
    model = MoEMinimalLLM(config)
    model.load_state_dict(ckpt["model"])
    model.to(args.device).eval()

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, token=False)
    ids = torch.tensor([tokenizer.encode(args.prompt, add_special_tokens=False)], device=args.device)
    out = model.generate(ids, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
    print(tokenizer.decode(out[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
