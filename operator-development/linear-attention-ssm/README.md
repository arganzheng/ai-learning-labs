# linear-attention-ssm

线性注意力、Gated DeltaNet 与 Mamba2 这类「带定长递推状态」的层：逐 token 递推、按块并行、decode 一步更新、短卷积的 conv_state，以及一个请求的状态占多少字节，在 CPU 上用 PyTorch 写。

对应《算子开发》的两篇文章：

- [《线性注意力与 SSM（上）：递推式与 prefill、decode 两套 kernel》](https://arganzheng.life/linear-attention-and-ssm-prefill-and-decode-kernels.html)
- [《线性注意力与 SSM（下）：状态的存放、回退与接入》](https://arganzheng.life/linear-attention-and-ssm-state-and-integration.html)

| 脚本 | 内容 | 输出在文章哪里 |
|---|---|---|
| `linear_attn_hand.py` | 带衰减的线性注意力，R0 的 3 个 token、维度 2：逐 token 递推、一次性矩阵形式、块长 2 的按块形式各算一遍；回到 S_2 的几种办法；GDN 只写差额 | 上篇第二章、下篇第三章的手算图 |
| `mamba1_scan.py` | Mamba-1（S6）的衰减是 [D, N] 的矩阵：逐 token 递推与并行前缀扫描对照，块内「注意力矩阵」每个通道一个；Mamba-2 的衰减是一个数，块内是 (C @ B.T) * Γ 再乘 dt·x | 上篇附录第 1 节 |
| `gated_delta_rule.py` | Gated DeltaNet 的逐 token 递推、按块并行（块内解一个下三角方程组）、decode 一步；prefill 7 个 token 再 decode 3 步与一口气递推 10 步对照；Mamba2 当成不带 delta 修正的线性注意力跑同一套按块代码；块长 64、每 token g = -2 时先取指数的写法出 NaN、先掩码的写法正常；把块起点状态拆出方程组（u、w 两遍）与递推对照 | 上篇第三章第 3、5 节，第四章第 1 节，附录第 2 节 |
| `gdn_solve_hand.py` | 一块两个 token 的方程组手算：逐 token 的 u 与解方程组对照；u、w 与状态无关，换一个初始状态只重做 U = u - w S | 上篇第三章第 2、5 节 |
| `triton_gdn_prefill.py` | 最小的 GDN prefill Triton 版，三个 kernel：块内解方程组、沿块传状态、算输出；和 `recurrent` 对拍输出、末状态、每块开始时的状态，再用 `triton_gdn_decode.py` 从同一个槽位接着走，分两段与一次做完对照 | 上篇第三章第 6 节 |
| `triton_gdn_decode.py` | 最小的 GDN decode Triton kernel：按 `state_indices` 找槽位、空槽位早退、[BV, BK] 状态块读进寄存器做一步递推再写回；和 `gated_delta_rule.py` 的 `recurrent` 对拍（多请求、GQA、空槽位、K、V 不是块长整数倍、连走两步） | 上篇第四章第 2 节 |
| `conv_state.py` | 宽度 4 的因果短卷积：prefill 一段后 decode 两步，与一次算完对照；conv_state 就是最近 3 个输入 | 上篇第四章第 3 节的输出块 |
| `state_bytes.py` | Qwen3-Next-80B-A3B 的一个 GDN 层、36 个 GDN 层各占多少字节，和 12 层 attention 的 KV cache 比；混合模型的 attention 块大小按 vLLM 的公式算出 576 | 下篇第二章第 1、3 节 |
| `mamba_metadata.py` | R1–R4 decode、R0 prefill 的 batch 连着两步的 Mamba2 元数据：状态槽位、`query_start_loc_p`、`has_initial_states_p`、块边界 | 下篇第四章第 3 节 |

## 运行

`state_bytes.py` 只用标准库；其余只依赖 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过，用到 `torch.linalg.solve_triangular`）：

```bash
python linear_attn_hand.py
python mamba1_scan.py
python gated_delta_rule.py
python gdn_solve_hand.py
python conv_state.py
python state_bytes.py
python mamba_metadata.py
```

`triton_gdn_prefill.py`、`triton_gdn_decode.py` 另外要装 Triton（3.8 及以上）：有 NVIDIA 或 AMD 显卡时 `python triton_gdn_prefill.py`；没有显卡时 `TRITON_INTERPRET=1 python triton_gdn_prefill.py`（decode 同理），用 Triton 的解释器在 CPU 上逐个 program 执行（默认尺寸很小，几秒跑完，只验证数值，不反映速度）。

`mamba1_scan.py`、`gated_delta_rule.py`、`triton_gdn_prefill.py`、`triton_gdn_decode.py`、`conv_state.py` 的随机种子固定，重跑输出不变；其余没有随机数。

真正的 kernel（FLA 的 Triton 分块 kernel、FlashInfer、CuTe DSL）要 NVIDIA 或 AMD 的 GPU，这里的脚本只复现它们算的式子和 vLLM 的元数据，不复现性能。
