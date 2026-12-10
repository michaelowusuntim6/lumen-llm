import torch
import torch.nn as nn
import torch.nn.functional as F
from torchtune.modules import RotaryPositionalEmbeddings
from .components import MixtureOfExperts


class Rotary(nn.Module):
    def __init__(self, dim: int, max_seq_len: int):
        super().__init__()
        self.rope = RotaryPositionalEmbeddings(dim=dim, max_seq_len=max_seq_len, base=10000)

    def forward(self, x_BTHD: torch.Tensor, input_pos: torch.Tensor = None):
        # torchtune expects [batch, seq_len, num_heads, head_dim]
        return self.rope(x_BTHD, input_pos=input_pos)


class MultiHeadAttention(nn.Module):
    """Attention whose K/V are up-projected from a shared latent (OMEGA-style).

    Queries come from the layer input. Keys and values come from the shared
    per-token latent through this layer's own k_up / v_up, so the decode cache
    only needs to store the latent.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        kv_heads: int,
        max_seq_len: int,
        dropout: float = 0.1,
        use_mem_atten: bool = False,
        kv_latent: int = 64,
    ):
        super().__init__()
        self.mem_atten = use_mem_atten
        self.d_model = d_model
        self.n_heads = n_heads
        self.kv_heads = kv_heads
        self.d_k = d_model // n_heads
        assert self.d_k * n_heads == d_model, "d_model must be divisible by n_heads."
        self.n_rep = n_heads // kv_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_up = nn.Linear(kv_latent, kv_heads * self.d_k, bias=False)
        self.v_up = nn.Linear(kv_latent, kv_heads * self.d_k, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.rotary = Rotary(self.d_k, max_seq_len)
        self.dropout = dropout

    def forward(self, x, latent):
        # x: [B, Tq, d_model] queries for the last Tq positions
        # latent: [B, Tk, kv_latent] shared latent for all Tk positions (Tk >= Tq)
        batch_size, q_len = x.size(0), x.size(1)
        k_len = latent.size(1)
        offset = k_len - q_len

        Q = self.q_proj(x).view(batch_size, q_len, self.n_heads, self.d_k)
        K = self.k_up(latent).view(batch_size, k_len, self.kv_heads, self.d_k)
        V = self.v_up(latent).view(batch_size, k_len, self.kv_heads, self.d_k)

        q_pos = torch.arange(offset, k_len, device=x.device)
        k_pos = torch.arange(k_len, device=x.device)
        Q = self.rotary(Q, input_pos=q_pos)
        K = self.rotary(K, input_pos=k_pos)

        K = torch.repeat_interleave(K, self.n_rep, dim=2)
        V = torch.repeat_interleave(V, self.n_rep, dim=2)

        Q, K, V = Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2)
        dropout_p = self.dropout if self.training else 0.0

        if self.mem_atten and q_len == k_len:
            from xformers.ops import memory_efficient_attention, LowerTriangularMask  # optional dep

            attn_output = memory_efficient_attention(
                Q, K, V, attn_bias=LowerTriangularMask(), p=dropout_p
            )
        elif q_len == k_len:
            attn_output = F.scaled_dot_product_attention(
                Q, K, V, is_causal=True, dropout_p=dropout_p
            )
        else:
            # Cached decode: query i (absolute position offset+i) sees keys j <= offset+i
            mask = q_pos[:, None] >= k_pos[None, :]
            attn_output = F.scaled_dot_product_attention(
                Q, K, V, attn_mask=mask, dropout_p=dropout_p
            )
        attn_output = attn_output.transpose(1, 2).reshape(
            batch_size, q_len, self.d_model
        )
        return self.w_o(attn_output)


class MoETransformerBlock(nn.Module):
    """Transformer block with MoE"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        kv_heads: int,
        d_ff: int,
        max_seq_len: int,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.1,
        use_mem_atten: bool = False,
        kv_latent: int = 64,
        num_shared_experts: int = 0,
    ):
        super().__init__()

        # Attention layer
        self.attention = MultiHeadAttention(
            d_model, n_heads, kv_heads, max_seq_len, dropout, use_mem_atten, kv_latent
        )

        # MoE layer
        self.feed_forward = MixtureOfExperts(
            d_model, d_ff, num_experts, top_k, dropout, num_shared_experts=num_shared_experts
        )

        # Normalization layers
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, latent):
        # Self-attention
        attn_out = self.attention(self.norm1(x), latent)
        x = x + self.dropout(attn_out)

        # MoE feed-forward
        ff_out, aux_loss = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_out)
        return x, aux_loss
