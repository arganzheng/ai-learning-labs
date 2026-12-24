# training-only-operators

只在训练里出现的两类算子的最小实现，在 CPU 上用 PyTorch 写，目的是看清状态怎样读、写、存，以及 FP8 的缩放系数有哪几种定法，不追求速度。

对应文章：

- [《算子开发（12）：融合优化器》](https://arganzheng.life/fused-optimizer-operators.html)：`adamw_steps.py`、`adamw_three_ways.py`、`triton_adamw.py`；
- [《算子开发（13）：FP8 训练算子：缩放系数从哪来》](https://arganzheng.life/fp8-training-operators.html)：`fp8_steps.py`、`fake_fp8_linear.py`、`fp8_scaling_recipes.py`、`triton_fp8_quant.py`。

| 脚本 | 内容 | 输出在文章哪里 |
|---|---|---|
| `adamw_steps.py` | 文章各张图里的数值：4 个参数手算两步、偏差修正、丢了状态的第 3 步、参数换了顺序、bf16 丢掉小更新、切块装表 | 《融合优化器》第二、四、六、七章的图 |
| `adamw_three_ways.py` | AdamW 一步的三种写法（单张量循环、foreach、逐元素融合），与 `torch.optim.AdamW` 比对；接成 `Optimizer` 子类；优化器状态进 checkpoint | 《融合优化器》：第 2 段对第三章第 4 节，第 4 段对第七章第 3 节 |
| `triton_adamw.py` | 融合 AdamW 的 Triton kernel，登记成改写张量列表的 `custom_op`，接进 `MyAdamW`；把参数拼成一整块，一步只启动一次。要 PyTorch 2.4 及以上、Triton 3.8 及以上 | 《融合优化器》第四章第 3 节 |
| `fp8_steps.py` | 文章各张图里的数值：不乘 scale 的结果、一次 FP8 矩阵乘、delayed scaling 走 4 步、突然变大的那一步、按块与 E8M0、重计算、两张卡、行列两份布局 | 《FP8 训练算子》第二至八章的图 |
| `fake_fp8_linear.py` | 带最大值历史的假 FP8 线性层：delayed scaling 的状态、buffer 与 extra state 两种存法、重计算 | 《FP8 训练算子》：代码对第三章第 3 节；第 2、3 段对第四章第 1 节；第 4 段对第四章第 2 节 |
| `fp8_scaling_recipes.py` | delayed、current（scale 取不取 2 的幂两种）、按块（1x128 / 128x128）、MXFP8（1x32，E8M0）四种做法与实验：突然变大的一步、每行大小不同、一列特别大、反向梯度的 E5M2 与 E4M3、行列两份布局、无状态 recipe 的 state_dict | 《FP8 训练算子》：第 2 段对第六章第 3 节，第 4、5 段对第六章第 1、2 节，第 6 段对第六章第 4 节，第 7 段对第八章 |
| `triton_fp8_quant.py` | 三个 Triton 量化 kernel：给定 scale 转换并记下最大值、只求最大值、MXFP8 每 32 个一块。要 PyTorch 2.4 及以上、Triton 3.8 及以上 | 《FP8 训练算子》第七章 |

## 运行

除两个 `triton_*.py` 外只依赖 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本）：

```bash
python adamw_steps.py
python adamw_three_ways.py
TRITON_INTERPRET=1 python triton_adamw.py   # 没有 GPU 时用解释器；有 GPU 去掉前缀
python fp8_steps.py
python fake_fp8_linear.py
python fp8_scaling_recipes.py
TRITON_INTERPRET=1 python triton_fp8_quant.py
```

- 随机种子固定，重跑输出不变。
- `adamw_three_ways.py` 第 2 段最后一行调 `torch.optim.AdamW(fused=True)`。PyTorch 2.2.2 的 fused 只支持 `cuda`、`xpu`，CPU 上抛 `RuntimeError`，脚本接住后打印报错原文；v2.14.0 的 fused 支持 CPU，在那样的版本上这一行打印的是与 `foreach=False` 的差值。
- `fake_fp8_linear.py`、`fp8_steps.py`、`fp8_scaling_recipes.py` 用 `torch.float8_e4m3fn`、`torch.float8_e5m2`（PyTorch 2.1 起有）做真实的 FP8 舍入，先饱和到 ±448（E5M2 是 ±57344）再转换；矩阵乘仍是 float32 的，不模拟 FP8 Tensor Core 内部的有限精度累加，所以输出的误差只是量化误差。几秒内跑完。
- Triton 3.9.0 的解释器把 float32 转成 FP8 时，尾数进位可能丢失（约 2.5% 的数）。`triton_fp8_quant.py` 把这类差异单独计数；GPU 上由硬件指令转换，不走这段代码。两个 Triton 脚本都只用解释器跑过。
