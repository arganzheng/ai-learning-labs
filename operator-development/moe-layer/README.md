# moe-layer

《算子开发（07）：MoE 层（上）》《算子开发（08）：MoE 层（下）》的练习代码：MoE 层的朴素版与排序版，以及照 vLLM `modular_kernel.py` 的分法拆成两段再拼起来的小模型。只依赖 torch 和标准库，CPU 上就能跑（在 PyTorch 2.2.2 上运行过）。验证的是算得对，不涉及 GPU 上的真实 kernel。

| 脚本 | 内容 | 预期输出在文章哪一节 |
|---|---|---|
| `moe_min.py` | 路由、单个专家的 FFN、朴素版 `moe_naive`、排序版 `moe_sorted`、补齐到块大小的索引布局 | 上篇第三章第 3 节（第 1、3 段）、第三章第 4 节（第 2 段） |
| `moe_modular.py` | prepare/finalize 与专家计算两段、格式检查、构造时选专家实现、按 token 数查分块参数 | 上篇第四章第 10 节（第 1、2 段）、下篇第四章第 3 节（第 4 段）；第 3 段文章没有贴 |

运行（在本目录下，`moe_modular.py` 要 import `moe_min.py`）：

```bash
python moe_min.py
python moe_modular.py
```

两个脚本都固定了随机种子，重跑输出不变。`moe_min.py` 手算例子里 t0 的第一个输出是 2.250000238418579 而不是 2.25：路由权重是 float32 的 softmax 算出来的，0.75 那一项实际是 0.7500000596。
