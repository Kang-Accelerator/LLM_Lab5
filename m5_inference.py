"""M5 推理扩展，限定为 Pre-Norm。缓存仅在当前上下文窗口内使用。"""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from training_lab_code.checkpoint import read_checkpoint
from transformer_lab_code.attention import split_heads, merge_heads, scaled_dot_product_attention
from transformer_lab_code.model import TransformerLM


def cached_logits(model, tokens, cache):
    """首轮送入提示词，后续每轮只传新 token。每层单独保留 K 和 V。"""
    if model.config.post_norm or len(cache) != len(model.layers):
        raise ValueError("需要 Pre-Norm 模型以及每层一个缓存")
    start = 0 if cache[0] is None else cache[0][0].shape[-2]
    end = start + tokens.size(1)
    if end > model.context_length:
        raise ValueError("超出窗口后需要用最近的上下文重建缓存")
    pos = torch.arange(start, end, device=tokens.device)
    mask = torch.arange(end, device=tokens.device) <= pos[:, None]
    x = model.token_embeddings(tokens)
    for i, block in enumerate(model.layers):
        a = block.attn
        z = block.ln1(x)
        q, k, v = [split_heads(proj(z), a.num_heads) for proj in (a.q_proj, a.k_proj, a.v_proj)]
        if a.rope is not None:
            q, k = a.rope(q, pos), a.rope(k, pos)
        if cache[i] is not None:
            old_k, old_v = cache[i]
            k = torch.cat((old_k, k), dim=-2)
            v = torch.cat((old_v, v), dim=-2)
        cache[i] = k, v
        values = scaled_dot_product_attention(q, k, v, mask)
        x = x + a.output_proj(merge_heads(values))
        x = x + block.ffn(block.ln2(x))
    return model.lm_head(model.ln_final(x))


def greedy(model, prefix, count, cached):
    cache = [None] * len(model.layers)
    tokens = prefix
    for step in range(count):
        window = tokens[:, -model.context_length:]
        if cached:
            if tokens.size(1) > model.context_length:
                cache = [None] * len(model.layers)
            part = window if cache[0] is None else window[:, -1:]
            logits = cached_logits(model, part, cache)
        else:
            logits = model(window)
        new = logits[:, -1].argmax(-1, keepdim=True)
        tokens = torch.cat([tokens, new], dim=1)
    return tokens


def measure(fn, repeat=5, loops=1):
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_mem = torch.cuda.memory_allocated()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        for _ in range(loops):
            fn()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start) / loops)
    return dict(ms=median(times), trials_ms=times,
                extra_bytes=torch.cuda.max_memory_allocated() - start_mem)


def difference(a, b):
    a, b = a.float(), b.float()
    return dict(max_error=(a - b).abs().max().item(), mean_error=(a - b).abs().mean().item(),
                relative_l2=((a - b).norm() / a.norm()).item())


@torch.inference_mode()
def benchmark(path, output):
    state = read_checkpoint(path)
    model = TransformerLM(**state["extra"]["config"]["model"], device="cuda")
    model.load_state_dict(state["model"])
    model.eval()
    torch.manual_seed(42)
    seq = torch.randint(0, model.config.vocab_size, (2, 128), device="cuda")
    cache = [None] * len(model.layers)
    full = model(seq)
    chunks = [cached_logits(model, chunk, cache) for chunk in seq.split([64, 1, 1, 62], dim=1)]
    actual = torch.cat(chunks, dim=1)
    torch.testing.assert_close(actual, full, atol=0.001, rtol=0.001)
    result = dict(checkpoint=str(path), step=state["iteration"], gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), cache_error=difference(full, actual))
    for batch in (1, 8):
        prefix = seq[:1].repeat(batch, 1)
        baseline = lambda: greedy(model, prefix, 64, False)
        cached = lambda: greedy(model, prefix, 64, True)
        a, b = baseline(), cached()
        result[f"decode{batch}"] = dict(equal=torch.equal(a, b), uncached=measure(baseline),
                                         cached=measure(cached), tokens=batch * 64,
                                         continuation=a[0, 128:].tolist(), cached_ids=b[0, 128:].tolist())
        print("KV", batch, result[f"decode{batch}"]["equal"], flush=True)

    # 同一 Q/K/V 和因果约束，指定 Flash 后端，避免静默回退。
    q, k, v = torch.randn(3, 32, 8, 256, 32, device="cuda", dtype=torch.bfloat16).unbind()
    mask = torch.ones(256, 256, dtype=torch.bool, device="cuda").tril()
    naive = lambda: scaled_dot_product_attention(q, k, v, mask)
    flash = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result["attention"] = dict(error=difference(naive(), flash()), manual=measure(naive, loops=100),
                                   flash=measure(flash, loops=100))
    output.write_text(json.dumps(result, indent=2))
    # 用固定形状比较完整模型的前向时间，单独计入首次编译开销。
    inputs = seq[:1].repeat(8, 1)
    eager = lambda: model(inputs)
    reference = eager()
    torch.cuda.synchronize()
    start = time.perf_counter()
    compiled = torch.compile(model, fullgraph=True)
    trial = compiled(inputs)
    torch.cuda.synchronize()
    cold = time.perf_counter() - start
    result["compile"] = dict(first_seconds=cold, error=difference(reference, trial),
                             eager=measure(eager, loops=25), compiled=measure(lambda: compiled(inputs), loops=25))
    output.write_text(json.dumps(result, indent=2))
    print("Benchmarks complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/inference.json"))
    args = parser.parse_args()
    benchmark(args.checkpoint, args.out)
