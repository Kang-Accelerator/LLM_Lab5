"""仅在 M5 原规模长训练中启用。沿用 M2 参数、M3 交叉熵和 M4 参数更新。"""
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from m5_extra import configurations
from training_lab_code import student
from training_lab_code.losses import cross_entropy
from transformer_lab_code.attention import split_heads, merge_heads
from transformer_lab_code.model import TransformerLM


def fused_forward(model, tokens):
    """原规模实验固定使用 pre-norm、RoPE 和因果掩码。"""
    x = model.token_embeddings(tokens)
    pos = torch.arange(tokens.shape[1], device=tokens.device)
    for layer in model.layers:
        z = layer.ln1(x)
        a = layer.attn
        q, k, v = [split_heads(proj(z), a.num_heads) for proj in (a.q_proj, a.k_proj, a.v_proj)]
        q, k = a.rope(q, pos), a.rope(k, pos)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + a.output_proj(merge_heads(y))
        x = x + layer.ffn(layer.ln2(x))
    return model.lm_head(model.ln_final(x))


def batch_loss(model, x, y, precision):
    if precision != "bf16" or model.config.post_norm:
        raise ValueError("仅适用于 BF16 Pre-Norm")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return cross_entropy(fused_forward(model, x), y)


def enable():
    # 只在当前长训练进程替换训练前向。验证、采样与保存继续用课程实现。
    student.forward_loss = torch.compile(batch_loss, fullgraph=True, dynamic=False)


def trial(name):
    torch.manual_seed(42)
    config = dict(configurations())[name]
    model = TransformerLM(**config["model"], device="cuda")
    def data():
        return torch.randint(0, model.config.vocab_size, (32, 256), device="cuda")
    x, y = data(), data()
    with torch.no_grad():
        expected = student.forward_loss(model, x, y, "bf16")
    enable()
    def step():
        model.zero_grad(set_to_none=True)
        loss = student.forward_loss(model, x, y, "bf16")
        loss.backward()
        return loss.detach()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    actual = step()
    torch.cuda.synchronize()
    cold = time.perf_counter() - start
    torch.testing.assert_close(actual, expected, atol=.01, rtol=.001)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    start = time.perf_counter()
    for _ in range(12):
        step()
    torch.cuda.synchronize()
    record = dict(name=name, first_seconds=cold, original=float(expected), compiled=float(actual),
                  ms=(time.perf_counter()-start)*1000/12, peak_bytes=torch.cuda.max_memory_allocated())
    print(record, flush=True)
    Path("out", name + "_warmup.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    import sys
    trial(sys.argv[1])
