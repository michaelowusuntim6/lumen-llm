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
    parser.add_argument("--repetition-penalty", type=float, default=inf["repetition_penalty"], help="1.0 = off")
    parser.add_argument("--no-repeat-ngram", type=int, default=inf["no_repeat_ngram"], help="0 = off")
    parser.add_argument("--chat", action="store_true", help="wrap prompt as 'User: ...' and stop at end token (SFT format)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = MoEModelConfig(**ckpt["config"])
    model = MoEMinimalLLM(config)
    model.load_state_dict(ckpt["model"])
    model.to(args.device).eval()

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, token=False)
    text = f"User: {args.prompt}\nAssistant: " if args.chat else args.prompt
    ids = torch.tensor([tokenizer.encode(text, add_special_tokens=False)], device=args.device)
    eos = tokenizer.eos_token_id if args.chat else None
    out = model.generate(ids, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k,
                         repetition_penalty=args.repetition_penalty, no_repeat_ngram=args.no_repeat_ngram,
                         eos_id=eos)
    new = out[0, ids.shape[1]:].tolist()
    if eos is not None and eos in new:
        new = new[:new.index(eos)]
    print(tokenizer.decode(new, skip_special_tokens=True).strip() if args.chat
          else tokenizer.decode(out[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
