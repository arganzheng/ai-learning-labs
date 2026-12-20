# training-only-operators

只在训练里出现的两类算子的最小实现，在 CPU 上用 PyTorch 写，目的是看清状态怎样读、写、存，以及 FP8 的缩放系数有哪几种定法，不追求速度。

对应文章：

- [《算子开发（12）：融合优化器》](https://arganzheng.life/fused-optimizer-operators.html)：`adamw_three_ways.py`；
- [《算子开发（13）：FP8 训练算子：缩放系数从哪来》](https://arganzheng.life/fp8-training-operators.html)：`fake_fp8_linear.py`、`fp8_scaling_recipes.py`。

| 脚本 | 内容 | 输出在文章哪里 |
|---|---|---|
| `adamw_three_ways.py` | AdamW 一步的三种写法（单张量循环、foreach、逐元素融合），与 `torch.optim.AdamW` 比对；接成 `Optimizer` 子类；优化器状态进 checkpoint | 《融合优化器》：第 1、2 段对第三章第 4 节的输出块（第 1 段的数对第二章第 2 节的两张表）；第 3、4 段对第六章第 3 节的输出块 |
| `fake_fp8_linear.py` | 带 amax 历史的假 FP8 线性层：delayed scaling 的状态、buffer 与 extra state 两种存法、重计算 | 《FP8 训练算子》：第 1 段对第三章第 1 节的表和输出块；第 2、3 段对第三章第 2、3 节；第 4 段对第五章第 1 节 |
| `fp8_scaling_recipes.py` | delayed、current（scale 取不取 2 的幂两种）、按块（1x128 / 128x128）、MXFP8（1x32，E8M0）定 scale 的办法：手算核对；带尖峰的 4 步；尖峰 40 与 40000 按行统计；跨行量级差；行内通道异常值；反向梯度的 E5M2 与 E4M3；行列两份布局；无状态 recipe 的 state_dict 与重算 | 《FP8 训练算子》：第 1 段对第七章第 3 节（数对第六章第 3 至 5 节的手算）；第 2 至 6 段依次对第七章第 4 至 8 节；第 7、8 段对第七章第 9 节 |

## 运行

只依赖 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过，文章里的输出来自这个版本）：

```bash
python adamw_three_ways.py
python fake_fp8_linear.py
python fp8_scaling_recipes.py
```

- 随机种子固定，重跑输出不变。
- `adamw_three_ways.py` 第 2 段最后一行调 `torch.optim.AdamW(fused=True)`。PyTorch 2.2.2 的 fused 只支持 `cuda`、`xpu`，CPU 上抛 `RuntimeError`，脚本接住后打印报错原文；v2.14.0 的 fused 支持 CPU，在那样的版本上这一行打印的是与 `foreach=False` 的差值。
- `fake_fp8_linear.py` 的量化是模拟的（乘 scale、舍入到整数、超出 ±448 饱和、除回 scale），不模拟 E4M3 的非均匀间距，也不做真正的 FP8 矩阵乘。
- `fp8_scaling_recipes.py` 用 `torch.float8_e4m3fn`、`torch.float8_e5m2`（PyTorch 2.1 起有）做真实的 FP8 舍入，先饱和到 ±448（E5M2 是 ±57344）再转换；矩阵乘仍是 float32 的，不模拟 FP8 Tensor Core 内部的有限精度累加，所以输出的误差只是量化误差。几秒内跑完。
