# ai-learning-labs

[arganzheng.life](https://arganzheng.life) 上 AI 系列文章的配套代码：文中引用的每个数字、每段输出都由这里的脚本跑出来。目的有两个——让读者能下载、运行、对照、改着玩；也让作者写文章时用过的验证代码不至于丢掉。

博客分三张学习地图（[AI-Infra 工程师](https://arganzheng.life/ai-infra-learning-roadmap.html)、[AI 算法工程师](https://arganzheng.life/ai-algorithm-engineer-learning-roadmap.html)、[AI 应用工程师](https://arganzheng.life/ai-application-engineer-learning-roadmap.html)），地图由若干**系列**组成，一个系列可以同时出现在两张地图里。代码仓按系列分目录，目录名就是博客里的系列 key；下表是地图 → 层 → 目录的索引。

| 目录 | 系列 | 所在地图与层 | 依赖 |
|---|---|---|---|
| [`python-for-ai-infra/`](python-for-ai-infra/) | Python 在 AI-Infra：从语言机制到生产交付 | Infra L1 | Python 3.10+ 标准库 |
| [`cpp-for-ai-infra/`](cpp-for-ai-infra/) | C++ 在 AI-Infra：从对象模型到算子扩展 | Infra L1 | C++20 编译器；`mini-c10/` 另需 CMake，部分步骤需 pybind11 |
| [`transformer-and-llm/`](transformer-and-llm/) | Transformer 与 LLM：结构、实现与演进（14 篇）+ 预训练：从 tokenizer 到训练配方（5 篇：`pretrain_e2e/` 端到端流水线、`llm_cost_09`–`_12` 及配套实验） | Infra L2 · 算法 L4（成本表两张地图共享；预训练只在算法地图） | 纯 Python；部分实验 NumPy / PyTorch；tokenizer 对比需 tiktoken + tokenizers |
| [`algorithm-tooling/`](algorithm-tooling/) | 算法工程师的工具箱：从一个想法到一次能跑的实验 | 算法 L1 | numpy、torch（CPU）、pandas、matplotlib；04 需 transformers / peft / trl + 下载 Qwen2.5-0.5B |
| [`gpu-kernel-engineering/`](gpu-kernel-engineering/) | GPU Kernel 工程（12：Ascend C Add 对照） | Infra L2（06） | NumPy 账本可用 CPU；编译/CPU 调试需 CANN，性能需昇腾 NPU |
| [`classical-ml/`](classical-ml/) | LLM 时代的经典机器学习：只讲它在哪里重现（10 篇） | 算法 L2 | numpy、scikit-learn、scipy、matplotlib；07 / 08 / 09 的句向量需 transformers + 本地缓存的 Qwen2.5-0.5B |
| [`multimodal/`](multimodal/) | 多模态：从视觉编码器到扩散模型（9 篇正文各一个 toy） | 算法 L7 | numpy、scikit-learn、matplotlib、torch（CPU）；不下载模型 |
| [`large-scale-training/`](large-scale-training/) | 大规模训练工程：从并行策略到容错恢复（14 篇正文的小实验，多数用几个 CPU 进程真跑；`train-ledger/`：账本、演练脚本、告警规则与值班手册） | Infra L4（09） | torch（CPU，gloo 后端） |
| [`math-for-ai/`](math-for-ai/) | 算法工程师的数学：从矩阵形状到策略梯度（05 / 07 / 08 的例子与图） | 算法 L0 | numpy、torch（CPU）、matplotlib；两段需 transformers + 本地缓存的 gpt2 / Qwen2.5-0.5B tokenizer |
| [`deep-learning-foundations/`](deep-learning-foundations/) | 深度学习基础：从反向传播到残差 | 算法 L3 | NumPy；05 / 06 需 PyTorch（CPU） |
| [`post-training/`](post-training/) | 后训练：从 SFT 到可验证奖励 | 算法 L5 | PyTorch + transformers / trl / peft；MPS 或 CUDA |
| [`rl-post-training-infra/`](rl-post-training-infra/) | RL 后训练基础设施：rollout 与训练如何共享一组 GPU | Infra L4（11） | 纯 Python（账本）；后续实验需 verl + 8 卡 |
| [`diffusion-inference-infra/`](diffusion-inference-infra/) | 多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成 | Infra L4（12） | 纯 Python（账本） |
| [`multimodal-training-infra/`](multimodal-training-infra/) | 多模态与生成模型的训练基础设施：从一个 batch 到一次训练 | Infra 11 | 纯 Python（账本）；`measure_tcpu.py` 需 torch（CPU）+ transformers |
| [`operator-development/`](operator-development/) | 算子开发：从一个 kernel 到接进训练与推理引擎（各篇的最小实现、Triton kernel 与接入代码） | Infra 12 | torch（CPU）；Triton 脚本没有 GPU 时用解释器跑；少数要 NVIDIA GPU 与 vLLM / torchtitan / TE |
| [`operator-engineering/`](operator-engineering/) | 算子工程：从一个 kernel 到算子库生态（性能门禁、选择点改造前后） | Infra 13 | Python 标准库；`ideal-selection-layer/` 要 torch（CPU） |
| [`gpu-cluster-and-resources/`](gpu-cluster-and-resources/) | 集群与资源：把一组 GPU 节点变成可调度、可维修的资源池（备机数与检查开销；kind 里跑 DRA、gang、借用与回收；Soft-RoCE；checkpoint 写法） | Infra 14 | Python 标准库、docker、kind |
| [`performance-diagnosis/`](performance-diagnosis/) | 全栈性能诊断：从现象追到根因（5 篇正文的诊断脚本，和 CPU 配额限流的复现） | Infra 18 | 多数用 Python 标准库或 CPU 上的 PyTorch；复现要 Linux + Docker；少数要 NVIDIA GPU |
| [`coding-interview/`](coding-interview/) | 面试手撕代码：从 LeetCode 中等题到 Transformer 组件（19 篇） | 独立系列，不属于三张地图 | `python/` 标准库；`java/` JDK 21；`ai/` numpy + torch（CPU）；`infra/` C++17 + make |

尚未收录代码的系列（PyTorch 深度实践、ML 编译器、通信与互联、vLLM、模型服务、模型上线与运维、开源贡献、应用地图）会在有可运行示例时按同样方式加目录。

## 需要什么硬件

**绝大部分不需要 GPU。** 上表里除 `post-training/`（Mac 的 MPS 或一张消费级显卡；模型是 Qwen2.5-0.5B）和 `rl-post-training-infra/` 的 verl 实验（8 卡，仓里只有账本）之外，所有脚本在笔记本 CPU 上跑完，每个目录的 `make test` 几分钟。博客里的"千卡""H100"是在算账，不是运行要求；文章中标注"本地实测"的数字，就是在 CPU 或一张卡上测出来的。建议在 IDE 里打断点、单步看每一步张量的形状与数值——反向传播、两层网络、小型 Transformer、LoRA 都是可以逐行跟的规模。真正需要 NVIDIA 卡的是博客 Infra 地图的 06 GPU Kernel 与 08 通信系列，它们的 CUDA / NCCL 实验暂未收录。

## 使用

```bash
git clone https://github.com/arganzheng/ai-learning-labs.git
cd ai-learning-labs
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy + torch + torchvision + pandas + matplotlib + scikit-learn，CPU 即可
```

然后进到某个系列目录，按它的 README 运行。约定：

- 每个脚本头部写着对应文章的链接与它验证的结论；
- 训练类脚本支持 `--quick`（一分钟内跑完，用来确认环境）和按名字选子实验，`-h` 列出；
- 每个系列的 `expected/` 是作者机器上（Apple Silicon 笔记本，8 线程，PyTorch CPU）的完整输出。不同 CPU、BLAS、线程数、PyTorch 版本下小数末位、耗时、偶尔的随机波动会不同，趋势和结论应一致；如果结论不一致，欢迎开 issue。
- 数据集（MNIST）在首次运行时自动下载到系列目录下的 `data/`，不进仓库。

## 与文章的关系

文章是主体，代码是附件：文中会把推导、数字与结论讲完，代码只负责"你可以自己跑一遍"。文章末尾的"配套代码"链接指向这里对应的目录。代码里改进的地方（更清晰的命名、`--quick`、下载器）不会回写到文章的代码块里，两边数字若有出入以文章发表时的运行为准，并在该系列 README 里注明。

## License

MIT，见 [LICENSE](LICENSE)。文章本身是 CC BY 4.0，以博客页脚为准。
