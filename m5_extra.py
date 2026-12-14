"""M5 扩展训练。用法见 python m5_extra.py --help。"""
import argparse
import json
from pathlib import Path

import torch

from lab_tools.generate import run as generate
from lab_tools.submission import validate_run
from lab_tools.train import run
from tokenizer_lab_code.storage import write_json


def configurations():
    def config(base, model=None, **changes):
        data = json.loads(Path(f"configs/{base}.json").read_text(encoding="utf8"))
        data.pop("description")
        data["model"].update(model or {})
        data["training"].update(changes)
        return data

    # 复现第一次的 5,000 步实验，只改初始化和采样种子。
    yield "rope43", config("m5_baseline", seed=43)
    yield "nope43", config("m5_no_rope", seed=43)

    # 500 步组使用同一份 M4 配置。SiLU 宽度由 3*704=2*1056 得到。
    yield "base", config("m4_pilot")
    yield "silu", config("m4_pilot", dict(ffn_type="silu", d_ff=1056))
    yield "shared", config("m4_pilot", dict(tie_embeddings=True))
    yield "deep", config("m4_pilot", dict(d_model=192, num_heads=6, num_layers=10, d_ff=512))
    yield "bf16", config("m4_pilot", precision="bf16")
    yield "single_batch", config("m4_pilot", batch_size=32, gradient_accumulation=1)

    # 4 层 16 头。每步 128*256 个 token，两个语料分别完成 327,680,000 个。
    for corpus, size in [("stories", 10000), ("owt", 32000)]:
        model = dict(vocab_size=size, d_model=512, num_heads=16, d_ff=1344)
        yield corpus, config("m5_baseline", model, batch_size=32, gradient_accumulation=4,
                             precision="bf16", total_steps=10000, schedule_steps=10000,
                             warmup_steps=200, eval_every=500, save_every=500)


def experiment(name, config, data, output):
    folder = output / name
    config_file = output / (name + ".json")
    ckpt = folder / "last.pt"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf8")) != config:
        raise ValueError(f"{name} 配置已改变，请另选输出目录")
    write_json(config_file, config)
    print("Start", name, flush=True)
    if not (folder / "summary.json").exists():
        result = run(config_file, data, folder, device="cuda", resume=ckpt if ckpt.exists() else None)
        print(name, result, flush=True)
    summary, actual, provenance = validate_run(folder)
    assert summary["tokens"] == 256 * config["training"]["total_steps"] * 32 * (4 if name in ("owt", "stories") else 1)
    assert provenance["device"] == "cuda"
    if not (folder / "sample.json").exists():
        generate(ckpt, data, "Once upon a time", folder / "sample.json", device="cuda",
                 max_new_tokens=128, temperature=0.8, top_p=0.9, seed=42)
    if name == "owt" and not (folder / "news.json").exists():
        generate(ckpt, data, "The future of technology", folder / "news.json", device="cuda",
                 max_new_tokens=128, temperature=0.8, top_p=0.9, seed=42)
    print("Finished", name, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("runs", nargs="+", choices=list(dict(configurations())))
    args.add_argument("--data", type=Path, default=Path("."), help="含 stories 和 owt 的目录")
    args.add_argument("--out", type=Path, default=Path("out"))
    args.add_argument("--fast", action="store_true", help="原规模训练启用融合注意力和编译")
    options = args.parse_args()
    if options.fast:
        if not set(options.runs) <= {"stories", "owt"}:
            raise ValueError("不能改动对照组的训练实现")
        from m5_fast import enable
        enable()
    options.out.mkdir(parents=True, exist_ok=True)
    print(torch.cuda.get_device_name(), torch.__version__)
    for name in options.runs:
        experiment(name, dict(configurations())[name],
                   options.data / ("owt" if name == "owt" else "stories"), options.out)
