# lora

多 adapter LoRA 线性层的最小实现，在 CPU 上用 PyTorch 写：同一批里每个请求挂自己的 adapter（或不挂），基座矩阵乘大家共用，低秩增量每行不同。目的是看清这类算子要算什么、几种做法各做几次矩阵乘，不追求速度。

对应文章：[《算子开发（04）：LoRA：按请求挂不同 adapter 的线性层》](https://arganzheng.life/lora-operators.html)。

| 脚本 | 内容 | 预期输出在文章哪里 |
|---|---|---|
| `lora_min.py` | 把各 adapter 按槽位堆成 `[max_loras, ...]` 的大张量（rank 小的补 0，缩放系数并进 B）；四个版本：按请求循环、SGMV 按段、按 adapter 分组、gather（BGMV）；和 float64 参考对数、数矩阵乘次数；bf16 下按 vLLM 测试的容忍度比对；vLLM Triton kernel 每步要的五个元数据张量 | 手算例子一段对第二章第 2 节的表；「大一点的批」和 bf16 两段对第三章第 5、6 节的输出块；最后一段对第四章第 4 节的输出块 |

## 运行

只依赖 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过），不需要 GPU：

```bash
python lora_min.py
```

随机种子固定为 0，重跑输出不变。文中第四章讲的 Triton kernel（`lora_shrink`、`lora_expand`、`fused_moe_lora`）需要 NVIDIA 或 AMD 显卡，这里只用 PyTorch 复现它们的语义，没有运行真实 kernel。
