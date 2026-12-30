# low-bit-linear

低比特线性层的最小实现，在 CPU 上用 PyTorch 写，目的是看清一个量化线性层由哪几段组成，不追求速度。

对应文章：[《低比特线性层》](https://arganzheng.life/low-bit-linear-layer-operators.html)。

| 脚本 | 内容 | 预期输出在文章哪里 |
|---|---|---|
| `w4a16_linear.py` | W4A16：4 bit 权重量化、打包进 int32、解包前向；两种打包布局的对比 | 手算例子对第二章第 2 节的表；K=256、N=64 一段对第三章第 3、4 节的输出块 |
| `scaled_mm.py` | int8 与 FP8（E4M3）的 scaled_mm | 手算例子对第二章第 5、6 节的表；K=256、N=64 一段和「对照」一段对第三章第 5 节的两个输出块 |
| `format_roofline.py` | Llama 3 8B 的 `qkv_proj` 在 BF16、W4A16、FP8 W8A8 三种格式、M = 8 与 M = 4096 下的 FLOPs、字节数和 H100 上的时间下界，以及交叉点 | 第五章第 4 节的输出块 |
| `triton_w4a16.py` | 最小的 W4A16 GEMM Triton kernel：权重保持沿 K 打包的 int32，K 循环里边读边解包、乘本组 scale、`tl.dot` 累加；和 `w4a16_linear.py` 对拍（M=1..4、K 跨多组、N 不是块宽的整数倍）。依赖 `triton>=3.8`，没有 GPU 时用 `TRITON_INTERPRET=1` | 第三章第 6 节 |
| `vllm_w4a16_kernel.py` | 把 `triton_w4a16.py` 的 kernel 接进 vLLM v0.35.0：注册成算子、写 `MPLinearKernel` 的子类、登记进候选表。要 vLLM v0.35.0、Triton 和 NVIDIA GPU；接法在 CPU 上用 vLLM 的基类和选择函数核对过，没有在 GPU 上随完整的 vLLM 跑过 | 第七章第 3、4 节（没有输出块） |

## 运行

前两个只依赖 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过），`format_roofline.py` 只用 Python 标准库：

```bash
python w4a16_linear.py
python scaled_mm.py
python format_roofline.py   # 只用标准库，不需要 PyTorch
python triton_w4a16.py      # 要 triton>=3.8 和 NVIDIA GPU；没有 GPU：TRITON_INTERPRET=1 python triton_w4a16.py
```

随机种子固定为 0，重跑输出不变。
