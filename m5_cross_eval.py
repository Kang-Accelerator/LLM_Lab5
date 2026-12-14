"""让两个词表不同的模型预测同一批未见文本。指标是每个原始字节的平均预测代价。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from tokenizer_lab_code.storage import load_model, file_sha256
from training_lab_code.checkpoint import read_checkpoint
from transformer_lab_code.model import TransformerLM


def prefixes(data):
    info = json.loads((data / "manifest.json").read_text())
    assert file_sha256(data / "valid.npy") == info["valid"]["sha256"]
    enc = load_model(data / "tokenizer.json")
    valid = np.load(data / "valid.npy", mmap_mode="r")
    text = enc.decode(valid[:1_000_000].tolist())
    result = {}
    for doc in text.split("<|endoftext|>")[:-1]:
        raw = doc.encode("utf-8")
        if len(raw) < 192:
            continue
        prefix = raw[:192].decode("utf-8", errors="ignore")
        result[prefix] = None
        if len(result) == 512:
            return list(result)
    raise ValueError("验证文档不足")


@torch.inference_mode()
def evaluate(model, tokenizer, docs, device):
    rows = [tokenizer.encode(d) for d in docs]
    assert all(tokenizer.decode(ids) == doc for ids, doc in zip(rows, docs))
    size = sum(len(doc.encode("utf-8")) for doc in docs)
    total = 0
    eos = tokenizer.byte_to_id[b"<|endoftext|>"]
    for i in range(0, len(rows), 8):
        batch = rows[i:i + 8]
        width = max(map(len, batch))
        assert width <= model.context_length
        target = torch.tensor([r + [-1] * (width - len(r)) for r in batch], device=device)
        inputs = torch.full_like(target, eos)
        inputs[:, 1:] = target[:, :-1].clamp_min(0)
        logits = model(inputs).float()
        selected = logits.gather(-1, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        losses = logits.logsumexp(-1) - selected
        total += losses[target >= 0].double().sum().item()
    return dict(documents=len(docs), bytes=size, tokens=sum(map(len,rows)),
                bits_per_byte=total / (size * math.log(2)),
                prefix_hash=hashlib.sha256("".join(docs).encode("utf-8")).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["stories", "owt"])
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--device", default="cuda")
    opts = parser.parse_args()
    data = opts.data / opts.model
    state = read_checkpoint(opts.out / opts.model / "last.pt")
    assert state["iteration"] == 10000
    assert state["extra"]["data_identity"] == file_sha256(data / "manifest.json")
    tokenizer = load_model(data / "tokenizer.json")
    model = TransformerLM(**state["extra"]["config"]["model"], device=opts.device)
    model.load_state_dict(state["model"])
    model.eval()
    results = {}
    for name in ["stories", "owt"]:
        results[name] = evaluate(model, tokenizer, prefixes(opts.data / name), opts.device)
        print(name, results[name], flush=True)
    (opts.out / f"cross_{opts.model}.json").write_text(json.dumps(results, indent=2))
