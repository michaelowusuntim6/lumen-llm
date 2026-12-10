import torch

from configs.moe_config import make_model_config
from models.moe_llm import MoEMinimalLLM


def _model():
    torch.manual_seed(0)
    cfg = make_model_config(
        d_model=32, n_heads=4, kv_heads=2, n_layers=2, d_ff=64, max_seq_len=32,
        num_experts=2, expert_top_k=1, vocab_size=100, dropout=0.0, kv_latent=8,
    )
    return MoEMinimalLLM(cfg).eval()


def test_chunked_decode_matches_full_forward():
    m = _model()
    x = torch.randint(0, 100, (2, 12))
    with torch.no_grad():
        full, _ = m(x, return_aux_loss=True)
        cache = m.init_latent_cache(2)
        outs = []
        for chunk in [x[:, :5], x[:, 5:9]] + [x[:, i:i + 1] for i in range(9, 12)]:
            lg, cache = m.decode_step(chunk, cache)
            outs.append(lg)
    assert torch.allclose(torch.cat(outs, dim=1), full, atol=1e-5)


def test_generate_greedy_matches_full_forward_argmax():
    m = _model()
    prompt = torch.randint(0, 100, (2, 4))
    out = m.generate(prompt, max_new_tokens=6, temperature=0)
    assert out.shape == (2, 10)
    assert torch.equal(out[:, :4], prompt)
    with torch.no_grad():
        for t in range(4, 10):
            logits = m(out[:, :t], return_aux_loss=False)
            assert torch.equal(logits[:, -1].argmax(-1), out[:, t])


def test_generate_rejects_overflow():
    m = _model()
    try:
        m.generate(torch.zeros(1, 30, dtype=torch.long), max_new_tokens=10)
    except AssertionError:
        return
    raise AssertionError("expected max_seq_len overflow to raise")
