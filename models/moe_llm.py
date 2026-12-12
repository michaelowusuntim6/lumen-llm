import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from configs.moe_config import MoEModelConfig
from models.layers import MoETransformerBlock


class MoEMinimalLLM(nn.Module):
    """Minimal LLM with Mixture of Experts"""

    def __init__(self, config: MoEModelConfig):
        super().__init__()
        self.config = config

        # Token embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_dropout = nn.Dropout(config.dropout)

        # Shared per-token KV latent (the only thing the decode cache stores)
        self.kv_norm = nn.RMSNorm(config.d_model, elementwise_affine=False)
        self.kv_down = nn.Linear(config.d_model, config.kv_latent, bias=False)

        # Transformer blocks with MoE
        self.transformer_blocks = nn.ModuleList(
            [
                MoETransformerBlock(
                    config.d_model,
                    config.n_heads,
                    config.kv_heads,
                    config.d_ff,
                    config.max_seq_len,
                    config.num_experts,
                    config.expert_top_k,
                    config.dropout,
                    config.use_mem_efficient_attention,
                    config.kv_latent,
                    config.num_shared_experts,
                )
                for i in range(config.n_layers)
            ]
        )

        # Output layers
        self.norm = nn.RMSNorm(config.d_model)
        self.output_dropout = nn.Dropout(config.dropout)

        # Language modeling head (tied with embeddings)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _embed(self, tokens):
        return self.token_embedding(tokens) * math.sqrt(self.config.d_model)

    def forward(self, x, return_aux_loss=True):
        # Token embeddings
        emb = self._embed(x)
        latent = self.kv_down(self.kv_norm(emb))
        x = self.position_dropout(emb)

        # Collect auxiliary losses from MoE layers
        aux_losses = []

        # Pass through transformer blocks
        for block in self.transformer_blocks:
            x, aux_loss = block(x, latent)
            if aux_loss is not None and return_aux_loss:
                aux_losses.append(aux_loss)

        # Output projection
        x = self.norm(x)
        x = self.output_dropout(x)
        logits = self.lm_head(x)

        # Combine auxiliary losses
        total_aux_loss = sum(aux_losses) if aux_losses else None

        if return_aux_loss:
            return logits, total_aux_loss
        return logits

    def init_latent_cache(self, batch_size: int, device=None):
        """Empty latent KV cache: [B, 0, kv_latent]. Use in eval mode."""
        return torch.empty(
            batch_size, 0, self.config.kv_latent,
            device=device, dtype=self.kv_down.weight.dtype,
        )

    @torch.no_grad()
    def decode_step(self, tokens, latent_cache):
        """Run new tokens [B, T_new] against the cached latent. Returns (logits, cache)."""
        emb = self._embed(tokens)
        latent_cache = torch.cat([latent_cache, self.kv_down(self.kv_norm(emb))], dim=1)
        x = emb
        for block in self.transformer_blocks:
            x, _ = block(x, latent_cache)
        logits = self.lm_head(self.norm(x))
        return logits, latent_cache

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens: int, temperature: float = 1.0, top_k: int = 0,
                 repetition_penalty: float = 1.0, no_repeat_ngram: int = 0, eos_id: int | None = None):
        """Sample continuations for prompt_ids [B, T] using the latent KV cache.

        temperature=0 gives greedy decoding. top_k=0 disables top-k filtering.
        repetition_penalty>1 down-weights already-seen tokens (1.0 disables).
        no_repeat_ngram=n forbids repeating any n-gram (0 disables).
        eos_id stops generation once every sequence in the batch has emitted it.
        Generation stops at config.max_seq_len total tokens (RoPE table size).
        """
        self.eval()
        B, T = prompt_ids.shape
        assert T + max_new_tokens <= self.config.max_seq_len, (
            f"prompt + new tokens ({T + max_new_tokens}) exceeds max_seq_len ({self.config.max_seq_len})"
        )
        cache = self.init_latent_cache(B, device=prompt_ids.device)
        logits, cache = self.decode_step(prompt_ids, cache)  # prefill
        out = [prompt_ids]
        history = prompt_ids.tolist()
        done = torch.zeros(B, dtype=torch.bool, device=prompt_ids.device)
        for _ in range(max_new_tokens):
            last = logits[:, -1].float()
            if repetition_penalty != 1.0:
                for b in range(B):
                    seen = torch.tensor(sorted(set(history[b])), device=last.device)
                    vals = last[b, seen]
                    last[b, seen] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            if no_repeat_ngram > 0:
                n = no_repeat_ngram
                for b in range(B):
                    h = history[b]
                    if len(h) < n:
                        continue
                    prefix = tuple(h[len(h) - n + 1:])
                    banned = [h[i + n - 1] for i in range(len(h) - n + 1) if tuple(h[i:i + n - 1]) == prefix]
                    if banned:
                        last[b, banned] = float("-inf")
            if temperature == 0:
                nxt = last.argmax(dim=-1, keepdim=True)
            else:
                last = last / temperature
                if top_k > 0:
                    kth = torch.topk(last, min(top_k, last.size(-1))).values[:, -1, None]
                    last = last.masked_fill(last < kth, float("-inf"))
                nxt = torch.multinomial(F.softmax(last, dim=-1), 1)
            if eos_id is not None:
                nxt = torch.where(done[:, None], torch.full_like(nxt, eos_id), nxt)
                done = done | (nxt[:, 0] == eos_id)
            out.append(nxt)
            for b, t in enumerate(nxt[:, 0].tolist()):
                history[b].append(t)
            if eos_id is not None and bool(done.all()):
                break
            logits, cache = self.decode_step(nxt, cache)
        return torch.cat(out, dim=1)
