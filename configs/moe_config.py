from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_settings(path=CONFIG_PATH) -> dict:
    """Return every section of config.yaml as a dict."""
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class MoEModelConfig:
    """Flat view of the data, model and training sections of config.yaml.

    No defaults live here. Values come from config.yaml via make_model_config().
    The only exception is vocab_size, which is filled in from the tokenizer.
    """
    # data
    dataset_name: str
    dataset_config: str
    dataset_split: str
    tokenizer_name: str
    data_cache_dir: str
    num_documents: int
    max_tokens: int
    max_doc_chars: int
    max_seq_len: int
    val_fraction: float
    dataloader_workers: int

    # model
    d_model: int
    n_heads: int
    kv_heads: int
    n_layers: int
    d_ff: int
    kv_latent: int
    num_experts: int
    expert_top_k: int
    num_shared_experts: int
    load_balancing_weight: float
    dropout: float
    use_mem_efficient_attention: bool
    use_amp: bool

    # training
    seed: int
    batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    muon_lr: float
    muon_momentum: float
    adamw_lr: float
    weight_decay: float
    grad_clip: float
    warmup_fraction: float
    min_lr_fraction: float
    eval_every: int
    eval_steps: int
    checkpoint_every: int
    log_milestones: Tuple[int, ...]

    vocab_size: Optional[int] = None

    def __post_init__(self):
        self.d_k = self.d_model // self.n_heads
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"


def make_model_config(**overrides) -> MoEModelConfig:
    """Build the model config from config.yaml, with optional keyword overrides."""
    settings = load_settings()
    flat = {}
    for section in ("data", "model", "training"):
        flat.update(settings[section])
    flat.update(overrides)
    flat["log_milestones"] = tuple(flat["log_milestones"])
    return MoEModelConfig(**flat)
