# moe-layer

《算子开发（07）：MoE 层（上）》《算子开发（08）：MoE 层（下）》的练习代码：MoE 层的朴素版与排序版、一个最小的 Triton 分组矩阵乘 kernel，以及照 vLLM `modular_kernel.py` 的分法拆成两段再拼起来的小模型。前两个 `moe_*.py` 只依赖 torch 和标准库，CPU 上就能跑（在 PyTorch 2.2.2 上运行过）。验证的是算得对，不计时。手算例子是系列共用的那一批：R0 的 3 个 token 加 R1–R4 各 1 个。

| 脚本 | 内容 | 预期输出在文章哪一节 |
|---|---|---|
| `moe_min.py` | 路由、单个专家的 FFN、朴素版 `moe_naive`、排序版 `moe_sorted`、补齐到块大小的索引布局 | 上篇第三章第 3 节（第 1、3 段）、第三章第 4 节（第 2 段） |
| `triton_grouped_gemm.py` | 最小的分组矩阵乘 Triton kernel：吃 `sorted_token_ids`、`expert_ids`，输入不搬动、输出按展平下标写回；和 `moe_naive` 对拍（补位、K、N 不是块长整数倍、一个专家分不到 token） | 上篇第三章第 5 节 |
| `moe_modular.py` | prepare/finalize 与专家计算两段、格式检查、构造时选专家实现、按 token 数查分块参数 | 上篇第七章（第 1、2 段）、下篇第四章第 3 节（第 4 段）；第 3 段文章没有贴 |

运行（在本目录下，`moe_modular.py` 要 import `moe_min.py`）：

```bash
python moe_min.py
python moe_modular.py
```

`triton_grouped_gemm.py` 要装 Triton（3.8 及以上）：有显卡时直接跑；没有显卡时 `TRITON_INTERPRET=1 python triton_grouped_gemm.py`，用解释器在 CPU 上执行，只验证数值。

脚本都固定了随机种子，重跑输出不变。手算例子的输出四舍五入到 4 位小数：路由权重是 float32 的 softmax 算出来的，t0 的 0.75 实际是 0.7500000596，第一个输出不四舍五入是 2.2500002。
