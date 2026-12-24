# lora

多 adapter LoRA 线性层的最小实现，先在 CPU 上用 PyTorch 写，再用 Triton 写一对 GPU kernel：同一批里每个请求挂自己的 adapter（或不挂），基座矩阵乘大家共用，低秩增量每行不同。目的是看清这类算子要算什么、几种做法各做几次矩阵乘，不追求速度。

对应文章：[《算子开发（04）：LoRA：按请求挂不同 adapter 的线性层》](https://arganzheng.life/lora-operators.html)。

| 脚本 | 内容 | 预期输出在文章哪里 |
|---|---|---|
| `lora_min.py` | 把各 adapter 按槽位堆成 `[max_loras, ...]` 的大张量（rank 小的补 0，缩放系数并进 B）；四个版本：按请求循环、SGMV 按段、按 adapter 分组、gather（BGMV）；和 float64 参考对数、数矩阵乘次数；bf16 下按 vLLM 测试的容忍度比对；vLLM Triton kernel 每步要的五个元数据张量 | 手算例子（5 个请求、7 个 token）一段对第二章第 3 节的图和第三章第 5 节的输出块；「大一点的批」和 bf16 两段对第三章第 5、6 节的输出块；最后一段对第四章第 4 节的图 |
| `triton_lora_shrink_expand.py` | 最小的分组 LoRA GPU kernel：`lora_shrink`、`lora_expand` 两个 Triton kernel，吃 `lora_grouped` 的排序索引表（按槽位排好的行号、每组槽位号、起点、行数），grid 按（M 块，N 块或 split-K 份，组）开，按行号间接取 `x`、不复制权重，shrink 做 split-K 并原子加进 float32 缓冲区；和 `lora_min.py` 的 float64 参考对拍（多个 adapter、混入不挂的行、token 数不整除块长、整批不挂） | 第三章第 7 节 |

## 运行

`lora_min.py` 只依赖 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过），不需要 GPU：

```bash
python lora_min.py
```

随机种子固定为 0，重跑输出不变。

`triton_lora_shrink_expand.py` 另需 `triton>=3.8`：

```bash
python triton_lora_shrink_expand.py                     # 有 NVIDIA GPU
TRITON_INTERPRET=1 python triton_lora_shrink_expand.py  # 没有 GPU：解释器在 CPU 上逐个 program 执行，慢，用例尺寸很小
```

文中第四章讲的 vLLM Triton kernel（`lora_shrink`、`lora_expand`、`fused_moe_lora`）需要 NVIDIA 或 AMD 显卡，这里没有运行。
