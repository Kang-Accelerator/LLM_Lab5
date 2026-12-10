"""在 lab5 目录运行：python m1_full_experiment.py stories 或 owt。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import numpy as np
import psutil
import regex

from tokenizer_lab_code.api import train_counts
from tokenizer_lab_code.common import TrainingResult
from tokenizer_lab_code.pretokenize import PATTERN, _find_chunk_boundaries
from tokenizer_lab_code.storage import file_sha256, load_model, save_model

ROOT = Path("var/m1/full")
END = "<|endoftext|>"
PAT = regex.compile(PATTERN)
SHA = {
    "TinyStoriesV2-GPT4-train.txt": "6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443",
    "TinyStoriesV2-GPT4-valid.txt": "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
    "owt_train.txt.gz": "b19ae88cfbc4016b304c348522455fe38ebac48fffed955adcc7191a89e38ccf",
    "owt_valid.txt.gz": "bc73db5da2f19c360836b9c8a88094e13346ec83798c2f40060be39135768c80",
}

def save(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")
    tmp.replace(path)

@contextmanager
def measure(info, stage):
    """每 0.25 秒累加当前进程树的工作集，包括预分词子进程。"""
    process = psutil.Process()
    stop = threading.Event()
    peak = 0
    def sample():
        nonlocal peak
        while True:
            total = 0
            for proc in [process, *process.children(recursive=True)]:
                try:
                    total += proc.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, total)
            if stop.wait(0.25):
                break
    monitor = threading.Thread(target=sample)
    monitor.start()
    start = time.perf_counter()
    try:
        yield
    finally:
        stop.set()
        monitor.join()
        info[stage + "_seconds"] = time.perf_counter() - start
        info[stage + "_sampled_peak_rss"] = peak

def source(name, split, known_plain_hash=None):
    filename = f"TinyStoriesV2-GPT4-{split}.txt" if name == "stories" else f"owt_{split}.txt.gz"
    path = ROOT / "source" / filename
    download = path if path.exists() else Path(str(path) + ".part")
    if file_sha256(download) != SHA[filename]:
        raise ValueError(f"数据不完整：{download}")
    if download != path:
        download.replace(path)
    if path.suffix == ".gz":
        plain = path.with_suffix("")
        if known_plain_hash and plain.exists() and file_sha256(plain) == known_plain_hash:
            return plain
        tmp = plain.with_suffix(".unpacking")
        # 解压到末尾时 gzip 会核对 CRC。
        with gzip.open(path, "rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, 4 << 20)
        tmp.replace(plain)
        return plain
    return path

def ranges(path):
    count = max(1, path.stat().st_size // (8 << 20))
    edges = _find_chunk_boundaries(str(path), count, END.encode())
    return [(path, a, b) for a, b in zip(edges, edges[1:])]

def read_range(args):
    path, start, stop = args
    with path.open("rb") as stream:
        stream.seek(start)
        return stream.read(stop - start).decode("utf-8")

def count_range(args):
    counts = Counter()
    for doc in read_range(args).split(END):
        counts.update(PAT.findall(doc))
    return counts

def pretokenize(path, cache, workers):
    counts = Counter()
    jobs = ranges(path)
    with ProcessPoolExecutor(workers) as pool:
        for index, partial in enumerate(pool.map(count_range, jobs), 1):
            counts.update(partial)
            if index % 100 == 0:
                print(f"counts {index}/{len(jobs)}", flush=True)
    with cache.with_suffix(".tmp").open("w", encoding="ascii", newline="\n") as f:
        for word, count in counts.items():
            f.write(f"{word.encode().hex()} {count}\n")
    cache.with_suffix(".tmp").replace(cache)
    return len(counts)

def train(cache, model_path, size):
    if size == 10000:
        with cache.open(encoding="ascii") as f:
            counts = {bytes.fromhex(word): int(freq) for word, freq in map(str.split, f)}
        result = train_counts(counts, size, [END], variant="incremental")
    else:
        # OWT 的倒排索引用紧凑整数存储。平局、合并顺序与教学版一致。
        exe = ROOT / ("bpe_train.exe" if os.name == "nt" else "bpe_train")
        subprocess.run(["g++", "-O2", "-std=c++17", "m1_full_train.cpp", "-o", str(exe)], check=True)
        rules = cache.parent / "merge_ids.txt"
        subprocess.run([str(exe.resolve()), str(cache), str(size), str(rules)], check=True)
        vocab = {i: bytes([i]) for i in range(256)}
        vocab[256] = END.encode()
        result = TrainingResult(vocab, [])
        for line in rules.read_text().splitlines():
            left, right, expected = map(int, line.split())
            pair = vocab[left], vocab[right]
            assert result.register_token(b"".join(pair)) == expected
            result.merges.append(pair)
    assert len(result.vocab) == size
    save_model(model_path, result, special_tokens=[END])

def init_encoder(model_path):
    global packed, end_id
    enc = load_model(model_path)
    end_id = np.asarray([enc.byte_to_id[END.encode()]], dtype="<u2").tobytes()
    @lru_cache(maxsize=100000)
    def pack_word(word):
        return np.asarray(enc.encode_pretoken(word.encode()), dtype="<u2").tobytes()
    packed = pack_word

def encode_range(job):
    part, args = job
    with part.open("wb") as f:
        for i, doc in enumerate(read_range(args).split(END)):
            if i:
                f.write(end_id)
            f.write(b"".join(map(packed, PAT.findall(doc))))
    return part.stat().st_size // 2

def encode(path, out, model_path, workers):
    tmp = out / (path.stem + "-parts")
    tmp.mkdir(exist_ok=True)
    jobs = [(tmp / f"{i}.bin", args) for i, args in enumerate(ranges(path))]
    with ProcessPoolExecutor(workers, initializer=init_encoder, initargs=(model_path,)) as pool:
        sizes = []
        for size in pool.map(encode_range, jobs):
            sizes.append(size)
            if len(sizes) % 100 == 0:
                print(f"encoded {len(sizes)}/{len(jobs)}", flush=True)
    split = "valid" if "valid" in path.name else "train"
    target = out / f"{split}.npy"
    pending = target.with_suffix(".writing")
    with pending.open("wb") as f:
        np.lib.format.write_array_header_1_0(f, dict(descr="<u2", fortran_order=False, shape=(sum(sizes),)))
        for part, _ in jobs:
            with part.open("rb") as src:
                shutil.copyfileobj(src, f, 4 << 20)
            part.unlink()
    tmp.rmdir()
    # 重新打开落盘的数组，把每个 ID 还原为 bytes，核对整份原文。
    ids = np.load(pending, mmap_mode="r", allow_pickle=False)
    assert ids.dtype == np.uint16 and ids.size == sum(sizes)
    vocab = load_model(model_path).vocab
    decoded = hashlib.sha256()
    for start in range(0, ids.size, 131072):
        decoded.update(b"".join(map(vocab.__getitem__, ids[start:start+131072].tolist())))
    assert decoded.hexdigest() == file_sha256(path), "解码后的 SHA-256 与原文不同"
    del ids
    pending.replace(target)
    return dict(bytes=path.stat().st_size, tokens=sum(sizes), sha256=file_sha256(target),
                source_sha256=decoded.hexdigest(), bytes_per_token=path.stat().st_size/sum(sizes))

def run(name, workers):
    out = ROOT / name
    out.mkdir(exist_ok=True, parents=True)
    size = 10000 if name == "stories" else 32000
    cache, model = out / "counts.txt", out / "tokenizer.json"
    report = out / "results.json"
    info = json.loads(report.read_text()) if report.exists() else {}
    train_path, valid_path = (source(name, split, info.get(split, {}).get("source_sha256"))
                              for split in ("train", "valid"))
    info.update(workers=workers, target_vocab_size=size, special_token=END)
    if not cache.exists() or info.get("counts_sha256") != file_sha256(cache):
        with measure(info, "pretoken"):
            info["unique_pretokens"] = pretokenize(train_path, cache, workers)
        info["counts_sha256"] = file_sha256(cache)
        info.pop("model_sha256", None)
        save(report, info)
    if not model.exists() or info.get("model_sha256") != file_sha256(model):
        with measure(info, "train"):
            train(cache, model, size)
        info["model_sha256"] = file_sha256(model)
        for split in ("train", "valid"):
            info.pop(split, None)
        enc = load_model(model)
        info.update(vocab_size=len(enc.vocab), merges=len(enc.merges))
        save(report, info)
    for split, path in (("valid", valid_path), ("train", train_path)):
        if (out / f"{split}.npy").exists() and info.get(split, {}).get("sha256") == file_sha256(out / f"{split}.npy"):
            continue
        start = time.perf_counter()
        info[split] = encode(path, out, model, workers)
        info[split]["seconds"] = time.perf_counter() - start
        save(report, info)
        print(name, split, info[split], flush=True)
    manifest = dict(format="cs336-course-data-v1", vocab_size=size,
                    tokenizer_sha256=info["model_sha256"], eos_id=256)
    for split in ("train", "valid"):
        manifest[split] = {key: info[split][key] for key in ("tokens", "sha256", "source_sha256")}
        manifest[split]["dtype"] = "uint16"
    save(out / "manifest.json", manifest)

def first_documents(path, number=10):
    """从文件开头读到第 number 篇非空文档结束，保留所有原始分隔符。"""
    marker = END.encode()
    with path.open("rb") as f:
        pending = b""
        result = bytearray()
        count = 0
        while chunk := f.read(65536):
            parts = (pending + chunk).split(marker)
            pending = parts.pop()
            for doc in parts:
                result.extend(doc + marker)
                count += bool(doc.strip())
                if count == number:
                    return bytes(result)
    raise ValueError("没有找到足够的完整文档")

def compare():
    models = {name: load_model(ROOT / name / "tokenizer.json") for name in ("stories", "owt")}
    summary = {}
    for name, model in models.items():
        regular = set(model.vocab.values()) - {END.encode()}
        length = max(map(len, regular))
        longest = sorted(repr(word) for word in regular if len(word) == length)
        summary[name] = dict(longest_bytes=length, longest_examples=longest, validation={})
        for corpus, prefix in (("stories", "TinyStoriesV2-GPT4-"), ("owt", "owt_")):
            for split in ("valid", "train"):
                if name != corpus and split == "train":
                    continue
                sample = first_documents(ROOT / "source" / f"{prefix}{split}.txt")
                text = sample.decode("utf-8")
                ids = model.encode(text)
                assert model.decode(ids) == text
                if name == corpus:
                    array = np.load(ROOT / name / f"{split}.npy", mmap_mode="r")
                    assert np.array_equal(array[:len(ids)], ids)
                if split == "valid":
                    summary[name]["validation"][corpus] = dict(
                        documents=10, bytes=len(sample), tokens=len(ids), bytes_per_token=len(sample)/len(ids))
    summary["vocab_overlap"] = len(set(models["stories"].vocab.values()) & set(models["owt"].vocab.values()))
    save(ROOT / "comparison.json", summary)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", choices=("stories", "owt", "compare"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.corpus == "compare":
        compare()
    else:
        run(args.corpus, args.workers)
