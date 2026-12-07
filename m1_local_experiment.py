"""从 lab5 目录运行。stories / owt 分别训练，evaluate 比较词表，encode 保存 ID。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zlib

import psutil

OUT = Path("var/m1/local-corpora")
PREFIX = Path("var/corpus-prefix")
END = b"<|endoftext|>"
TARGET = {"stories": 10000, "owt": 32000}


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=True), encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def documents(name, split):
    file = (f"TinyStoriesV2-GPT4-{split}.txt.part" if name == "stories"
            else f"owt_{split}.txt.gz.part")
    content = (PREFIX / file).read_bytes()
    if name == "owt":
        content = zlib.decompressobj(31).decompress(content)
    # 前缀文件可能从文档中间开始或结束，只取两个分隔符之间的完整文档。
    if split == "train":
        content = content[:32 * 1024**2]
    return [part + END for part in content.split(END)[1:-1] if part.strip()]


def stage(name, action, args):
    start = time.perf_counter()
    result = subprocess.run([sys.executable, __file__, "--measure", *args],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{name} {action}: {result.stderr or result.stdout}")
    elapsed = time.perf_counter() - start
    lines = result.stdout.splitlines()
    record = json.loads(lines[0])
    record.update(json.loads(lines[1]), wall_seconds=elapsed)
    save(OUT / f"{name}-{action}.json", record)
    print(name, action, record, flush=True)
    return record


def train(name):
    OUT.mkdir(parents=True, exist_ok=True)
    docs = documents(name, "train")
    path = OUT / f"{name}-train.txt"
    with path.open("wb") as stream:
        stream.writelines(docs)
    valid = documents(name, "valid")[:10]
    assert len(valid) == 10
    (OUT / f"{name}-valid10.txt").write_bytes(b"".join(valid))
    cache = OUT / f"{name}-counts.json"
    model = OUT / f"{name}-model.json"
    stage(name, "pretoken", ["pretokenize", "--input", str(path), "--workers", "1",
                            "--special-token", END.decode(), "--output", str(cache)])
    stage(name, "bpe", ["train", "--cache", str(cache), "--variant", "incremental",
                        "--vocab-size", str(TARGET[name]), "--output", str(model)])
    save(OUT / f"{name}-data.json", {"train_documents": len(docs), "train_bytes": path.stat().st_size,
         "train_sha256": digest(path), "cache_sha256": digest(cache), "model_sha256": digest(model),
         "valid_sha256": digest(OUT / f"{name}-valid10.txt")})


def evaluate():
    from tokenizer_lab_code.storage import load_model
    from tokenizer_lab_code.tokenizer import Tokenizer
    models = {name: load_model(OUT / f"{name}-model.json") for name in TARGET}
    owt = models["owt"]
    models["owt-first10k"] = Tokenizer({i: raw for i, raw in owt.vocab.items() if i < 10000},
                                       owt.merges[:10000 - 257], owt.special_tokens)
    info = {}
    for name, enc in models.items():
        ordinary = {raw for raw in enc.vocab.values() if raw != END}
        longest = max(map(len, ordinary))
        info[name] = {"vocab_size": len(enc.vocab), "merges": len(enc.merges), "max_bytes": longest,
                      "longest_examples": [repr(raw) for raw in sorted(ordinary) if len(raw) == longest][:4],
                      "government_tokens": [repr(enc.vocab[i]) for i in enc.encode(" government")],
                      "validation": {}}
        for domain in TARGET:
            docs = documents(domain, "valid")[:10]
            assert b"".join(docs) == (OUT / f"{domain}-valid10.txt").read_bytes()
            texts = [doc.decode("utf-8") for doc in docs]
            start = time.perf_counter()
            ids = [enc.encode(text) for text in texts]
            seconds = time.perf_counter() - start
            for text, seq in zip(texts, ids):
                assert enc.decode(seq) == text
                assert seq.count(enc.byte_to_id[END]) == 1
            size = sum(map(len, docs))
            count = sum(map(len, ids))
            info[name]["validation"][domain] = {"docs": len(docs), "bytes": size, "tokens": count,
                                                 "bytes_per_token": size / count, "encode_seconds": seconds}
    left, right = (set(models[n].vocab.values()) for n in TARGET)
    info["vocab_overlap"] = len(left & right)
    save(OUT / "evaluation.json", info)


def encode_splits():
    import numpy as np
    from tokenizer_lab_code.storage import load_model
    records = {}
    for name in TARGET:
        encoder = load_model(OUT / f"{name}-model.json")
        assert max(encoder.vocab) <= np.iinfo(np.uint16).max
        for split in ["train", "valid"]:
            docs = documents(name, split)
            arrays = []
            elapsed = 0
            for raw in docs:
                text = raw.decode("utf-8")
                start = time.perf_counter()
                ids = encoder.encode(text)
                elapsed += time.perf_counter() - start
                assert encoder.decode(ids) == text
                arrays.append(np.array(ids, dtype=np.uint16))
            path = OUT / f"{name}-{split}-ids.npy"
            all_ids = np.concatenate(arrays)
            np.save(path, all_ids, allow_pickle=False)
            saved = np.load(path, mmap_mode="r", allow_pickle=False)
            assert saved.dtype == np.uint16 and np.array_equal(saved, all_ids)
            nbytes = sum(map(len, docs))
            records[f"{name}-{split}"] = {"documents": len(docs), "bytes": nbytes,
                "tokens": int(saved.size), "encode_seconds": elapsed, "bytes_per_second": nbytes / elapsed,
                "sha256": digest(path)}
            print(path, records[f"{name}-{split}"], flush=True)
            save(OUT / "encoded-splits.json", records)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--measure"]:
        from tokenizer_lab_code.cli import main
        del sys.argv[1]
        main()
        print(json.dumps({"peak_working_set_bytes": psutil.Process().memory_info().peak_wset}))
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("task", choices=[*TARGET, "evaluate", "encode"])
        task = parser.parse_args().task
        if task == "evaluate":
            evaluate()
        elif task == "encode":
            encode_splits()
        else:
            train(task)
