"""带宽受限时仅传输已抽到的训练窗口。可用完整数据逐行复核。"""
import argparse
import json
import hashlib
from pathlib import Path
import zlib

import numpy as np

from lab_tools import generate, train
from m5_extra import configurations, experiment
from tokenizer_lab_code.storage import file_sha256


def indices(seed, size):
    steps = {42: 500, 43: 5000}[seed]
    return np.random.RandomState(seed).randint(0, size - 256, steps * 32)


def extract(root, seed):
    data = np.load(root / "train.npy", mmap_mode="r")
    starts = indices(seed, len(data))
    return data[starts[:, None] + np.arange(257)]


class Windows:
    def __init__(self, path, seed, size):
        self.size = size
        self.starts = indices(seed, size)
        self.rows = np.frombuffer(zlib.decompress(path.read_bytes()), dtype="<u2").reshape(len(self.starts), 257)
        self.ids = {int(s): i for i, s in enumerate(self.starts)}
        self.ndim = 1

    def __len__(self):
        return self.size

    def __getitem__(self, ix):
        # M4 首次请求输入，再以相同的窗口起点加一请求预测目标。
        offset = self.offset
        starts = ix[:, 0] - offset
        if not np.array_equal(ix, starts[:, None] + offset + np.arange(256)):
            raise ValueError("未知的窗口请求")
        rows = [self.ids[int(s)] for s in starts]
        self.offset = 1 - offset
        return self.rows[rows, offset:offset+256]


def use_windows(root, seed, path):
    meta = json.loads((root / "manifest.json").read_text())
    tok, valid = root / "tokenizer.json", root / "valid.npy"
    assert file_sha256(tok) == meta["tokenizer_sha256"]
    assert file_sha256(valid) == meta["valid"]["sha256"]
    windows = Windows(path, seed, meta["train"]["tokens"])
    windows.offset = 0

    class SampledDataset:
        def __init__(self, folder):
            assert Path(folder).resolve() == root.resolve()
            self.manifest = meta
            self.identity = file_sha256(root / "manifest.json")
            self.train = windows
            self.valid = np.load(valid, mmap_mode="r")
            self.tokenizer_path = tok

        def check_context(self, length):
            if length != 256:
                raise ValueError("窗口缓存只支持长度 256")

    train.Dataset = generate.Dataset = SampledDataset
    return windows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pack", "run", "verify"])
    parser.add_argument("seed", type=int, choices=[42,43])
    parser.add_argument("--data", type=Path, default=Path("stories"))
    opts = parser.parse_args()
    seed = opts.seed
    path = Path(f"seed{seed}.z")
    if opts.action == "pack":
        path.write_bytes(zlib.compress(extract(opts.data, seed).tobytes(), 3))
    elif opts.action == "verify":
        rows = extract(opts.data, seed)
        assert zlib.decompress(path.read_bytes()) == rows.tobytes()
        result = dict(seed=seed, windows=len(rows), verified=True, sha256=hashlib.sha256(rows).hexdigest())
        print(result)
        Path(f"out/verified{seed}.json").write_text(json.dumps(result, indent=2))
    else:
        selected = use_windows(opts.data, seed, path)
        print("Window SHA256", hashlib.sha256(selected.rows).hexdigest())
        for name, cfg in configurations():
            if cfg["training"]["seed"] == seed and name not in ("stories","owt"):
                experiment(name, cfg, opts.data, Path("out"))
