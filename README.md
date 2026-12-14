# 从分词器到语言模型：五阶段实验

本项目基于 [JLiu-1 的课程框架](https://github.com/JLiu-1/CS336-assignment1/tree/3b966875aabed4e4996b805ea4b40194c7da9978)。公开副本保留各阶段的提交顺序与实验结果，删除了个人信息，并更新了报告中的提交编号。训练数据和个人检查点保留在本地。

本仓库是基于 Stanford CS336 Assignment 1 的课程版。你将补齐关键算法，逐步得到一个可以训练、恢复和生成文本的语言模型。Python/PyTorch 的工程框架、测试接线、数据管理和日志工具已经提供。课程平台已经配置环境，无需重新安装。

**所有阶段在同一个分支、同一套代码中完成。后面的阶段直接调用你前面写的实现，没有附带前面阶段的答案。** 每完成一个阶段提交一次 Git commit；如需标记提交，可使用 `m1-submission` 等 tag，不必切换 milestone 分支。

## M1 阶段提交

- [naive.py](tokenizer_lab_code/naive.py)、[incremental.py](tokenizer_lab_code/incremental.py) 和 [tokenizer.py](tokenizer_lab_code/tokenizer.py) 分别实现基础 BPE、增量 BPE 和编解码。
- [tests/adapters.py](tests/adapters.py) 中的原版 BPE 测试入口默认使用增量版，可用 `CS336_BPE_VARIANT=naive` 切换。[tests/test_tokenizer.py](tests/test_tokenizer.py) 按平台加载 Linux 内存测试依赖。[.gitattributes](.gitattributes) 固定测试语料的换行和实验记录的原始字节。
- [本地实验脚本](m1_local_experiment.py) 用 TinyStories 和 OWT 的片段训练、比较词表并导出 token 数组。[M1 验收报告](tokenizer_lab_code/M1报告.md) 汇总测试、计时和压缩率，并列出模型和校验记录。完整语料实验由 [m1_full_experiment.py](m1_full_experiment.py) 和 [m1_full_train.cpp](m1_full_train.cpp) 完成，包含 TinyStories 10K、OWT 32K 词表训练和全量编码。[实验记录](var/m1/full/)保留了校验清单和评估结果。

## M2 阶段提交

[layers.py](transformer_lab_code/layers.py) 实现基础层，[attention.py](transformer_lab_code/attention.py) 实现注意力计算、RoPE 旋转和因果掩码，[model.py](transformer_lab_code/model.py) 将它们组装成 Transformer 语言模型。[M2 验收报告](transformer_lab_code/M2报告.md) 记录了阶段测试、资源计算、九组输入形状和 RoPE 相对位置实验。

## M3 阶段提交

[losses.py](training_lab_code/losses.py) 实现稳定交叉熵，[optimizer.py](training_lab_code/optimizer.py) 实现 AdamW、学习率日程与全局梯度裁剪。[M3 验收报告](training_lab_code/M3报告.md) 记录了手算对照、学习率实验及验收结果。

## M4 阶段提交

[data.py](training_lab_code/data.py) 构造错开一位的输入和目标，[student.py](training_lab_code/student.py) 实现梯度累积、参数更新和验证损失加权，[sampling.py](generation_lab_code/sampling.py) 实现温度采样和 top-p 筛选。[M4 报告](training_lab_code/M4报告.md) 记录了 TinyStories 上 500 步 GPU 训练、验证曲线和故事续写。

[实验清单](var/gpu_dec12/m4_submission.json) 对应的配置、日志和样本已随代码保存。完整验收还需本地检查点 `var/gpu_dec12/m4_pilot/last.pt`，模型权重和训练数据未纳入 Git。

## M5 阶段提交

[M5 优化研究报告](training_lab_code/M5报告.md) 汇总了两个随机种子下的 RoPE 对照、学习率与归一化实验、结构与推理效率测试，以及 TinyStories 和 OWT 的原规模训练。

- [m5_extra.py](m5_extra.py) 配置并运行训练对照，[m5_windows.py](m5_windows.py) 预取和核对固定种子的训练窗口。
- [m5_fast.py](m5_fast.py) 为原规模训练启用融合注意力和编译，[m5_inference.py](m5_inference.py) 测试 KV cache、融合注意力和编译前向，[m5_cross_eval.py](m5_cross_eval.py) 在相同文本上比较每字节预测代价。
- 位置编码主实验的清单分别对应[种子 42](var/gpu_dec12/m5_submission.json)和[种子 43](var/gpu_dec14/seed43_submission.json)。仓库保留配置、指标、曲线和生成样本。复核完整实验清单还需要各运行目录中的本地检查点 `last.pt`。

## 从哪里开始

作业说明 PDF：[中文翻译版](cs336_assignment1_basics_zh_cn.pdf) · [英文原版](cs336_assignment1_basics.pdf)。阅读时可结合下方各阶段实验说明；本课程的必做与选做范围以五份实验说明为准。

| 阶段 | 实验说明 | 待填写代码 | 阶段能力 |
|---|---|---|---|
| M1 文本变成 token | [M1](docs/m1_tokenizer.md) | [A版](tokenizer_lab_code/naive.py)、[编码器](tokenizer_lab_code/tokenizer.py) | 小语料 BPE 训练、编码解码 |
| M2 token 变成预测 | [M2](docs/m2_transformer.md) | [基础层](transformer_lab_code/layers.py)、[Attention](transformer_lab_code/attention.py)、[模型](transformer_lab_code/model.py) | Transformer 前向、因果性与梯度 |
| M3 让参数学习 | [M3](docs/m3_optimization.md) | [损失](training_lab_code/losses.py)、[优化器](training_lab_code/optimizer.py) | 交叉熵、AdamW、调度、裁剪 |
| M4 训练并生成 | [M4](docs/m4_training.md) | [数据采样](training_lab_code/data.py)、[训练核心](training_lab_code/student.py)、[采样](generation_lab_code/sampling.py) | 可恢复训练、验证、文本生成 |
| M5 优化与研究 | [M5](docs/m5_experiments.md) | 自己的模型与 [配置](configs) | 基线与改动方案的受控实验 |

先读 [PDF 接口与 TODO 对照表](docs/pdf_interfaces.md) 和 [课程约定、环境与阶段验收](docs/course_guide.md)。构造参数、方法名与输入输出直接对应原 PDF 的橙黄色作业框。

```sh
# 从仓库根目录运行。设施检查不调用学生 TODO。
uv run python -m lab_tools.check --support

# 完成哪个阶段，运行哪个命令；默认回归此前所有必做阶段。
uv run python -m lab_tools.check m1
uv run python -m lab_tools.check m2
uv run python -m lab_tools.check m3
uv run python -m lab_tools.check m4
uv run python -m lab_tools.check m5
```

未填写的 TODO 抛出 `NotImplementedError` 是正常状态。M1 验收不会收集 M2–M5 的测试；选做的增量 BPE 不影响后续必做验收。不要通过删除测试、标记跳过或硬编码测试输出取得通过。

M4/M5 的上述命令只验证代码；正式提交还需加 `--submission` 检查实验产物，详见对应说明。`--only` 用于仅调试当前阶段，不替代正式的累计验收。

## 文件导航

- `tokenizer_lab_code/`：M1 的实现，后续继续使用。
- `transformer_lab_code/`：M2 模型，也是 M4/M5 真正训练的模型。
- `training_lab_code/`：M3 算法、M4 训练核心与已提供的数据/恢复设施。
- `generation_lab_code/`：M4 自回归采样。
- `lab_tools/`：已经接好的命令入口，不要求从零编写工具。
- `configs/`：debug、短训练、正式实验和原规模选做配置。
- `templates/`：报告和实验提交清单模板。
- `milestone_tests/`、`tokenizer_lab_tests/`：课程验收；`tests/`：原测试与已接好的 adapters。
- `var/`：运行结果、数据和 checkpoint，已被 Git 忽略。

根目录 `test.py` 和 `tests/parallel_tokenizer.py` 是保留的早期原型，不是正式入口。公开接口对照原始 [作业 PDF](cs336_assignment1_basics.pdf) 的橙黄色作业框；本课程以五份实验说明的必做/选做边界为准。

## 提交与实验记录

每阶段保留代码版本、配置与真实运行记录。后续实验继续调用前面完成的实现。

正式训练用平台发放的 tokenizer 与配套数据；本地 demo 可通过自己的 M1 实现生成。数据/tokenizer 不配套时框架会报错。配置含义和实验记录方法见 [配置说明](docs/resources.md)。配置中的数值是可调整的示例。

`python -m lab_tools.submit` 会先验收再打包。不要直接运行全仓库 pytest 作为阶段验收，原测试还包含课程未要求的速度门槛与平台相关测试。

## 来源

基于 Stanford CS336 的 [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics)。原始许可证保留于 [LICENSE](LICENSE)。课程版增加中文引导、填空框架和分阶段验收，保留核心算法的学习任务。
