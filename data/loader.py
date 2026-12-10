import os
import json
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer
from datasets import load_dataset
from configs.moe_config import MoEModelConfig


def _stream_tokens_to_disk(config, tokenizer, bin_path):
    """Stream documents, tokenize one at a time, append uint16 ids to bin_path.

    Nothing is held in RAM beyond one document, so memory does not grow with
    max_tokens. Stops at num_documents or max_tokens, whichever comes first.
    """
    dataset = load_dataset(config.dataset_name, config.dataset_config, split=config.dataset_split,
                            streaming=True, token=False)
    written = 0
    docs = 0
    with open(bin_path, "wb") as f, tqdm(total=config.max_tokens, desc="Tokenizing", unit="tok") as pbar:
        for item in dataset:
            if docs >= config.num_documents or written >= config.max_tokens:
                break
            ids = tokenizer.encode(item["text"][:config.max_doc_chars], add_special_tokens=False)
            ids = ids[:config.max_tokens - written]
            np.asarray(ids, dtype=np.uint16).tofile(f)
            written += len(ids)
            docs += 1
            pbar.update(len(ids))
    return docs, written


def load_and_cache_data(config: MoEModelConfig):
    """Return (tokenizer, tokens) where tokens is a read-only uint16 memmap on disk.

    The cache is a raw .bin file plus a .json sidecar written last, so an
    interrupted build is rebuilt rather than read.
    """
    cache_dir = config.data_cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    tag = f"{config.num_documents}_{config.max_tokens}_{config.max_doc_chars}"
    bin_path = f"{cache_dir}/tokens_{tag}.bin"
    meta_path = f"{cache_dir}/tokens_{tag}.json"

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, token=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.vocab_size <= 2**16, "uint16 token cache needs vocab <= 65536"
    config.vocab_size = tokenizer.vocab_size

    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        print(f"📦 Loading cached tokens: {meta['num_tokens']:,} tokens from {bin_path}")
    else:
        print("🔄 Streaming and tokenizing new data (cached to disk)")
        docs, num_tokens = _stream_tokens_to_disk(config, tokenizer, bin_path)
        meta = {"num_documents": docs, "num_tokens": num_tokens}
        with open(meta_path, "w") as f:
            json.dump(meta, f)
        print(f"💾 Cached {num_tokens:,} tokens from {docs:,} documents to {bin_path}")

    tokens = np.memmap(bin_path, dtype=np.uint16, mode="r", shape=(meta["num_tokens"],))
    return tokenizer, tokens
