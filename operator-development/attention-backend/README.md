# attention-backend

带分页 KV cache 的 attention 的最小实现，同一块 KV cache 在两种物理布局下的寻址，FP8 KV cache 的读写，以及 prefix caching 与滑动窗口下的元数据，在 CPU 上用 PyTorch 写。

对应文章：

- [《attention 后端与 KV cache（上）——KV 怎样排、写、读》](https://arganzheng.life/attention-backends-layout-write-and-read.html)
- [《attention 后端与 KV cache（下）——怎样选、怎样接进 vLLM》](https://arganzheng.life/attention-backends-selection-and-integration.html)

| 脚本 | 内容 | 预期输出在文章哪里 |
|---|---|---|
| `paged_attention.py` | 分配 KV cache、按 `slot_mapping` 写、按 `block_table` 读并计算，和不分页的参考实现对照（prefill、混合 batch、补齐的 decode 三步） | 手算例子对上篇第二章第 1 节的图与表；5 个请求 7 个 token 的元数据对上篇第二章第 5 节的图；R1 逐页读对上篇第五章第 1 节；对照部分在上篇第三章第 4 节的输出块 |
| `kv_layouts.py` | 同一块缓冲区按 LBNHC、LBHNC 两种布局看成 `[B, H, N, C]` | 上篇第四章第 4 节的输出块 |
| `fp8_kv_cache.py` | 四个 K 值按 `k_scale` 存成 FP8 E4M3 再读回；两种读法（读入时反量化、scale 并进分数）；scale 取校准值和默认 1.0 的误差对比 | 上篇第七章第 5 节 |
| `prefix_and_window.py` | prefix caching 命中两块时的元数据与结果对照；滑动窗口把窗口外的块换成 0 号块后，按窗口读与不按窗口读的对照（导入 `paged_attention.py` 的函数） | 上篇第八章的两个输出块 |
| `triton_paged_decode.py` | 最小的分页 decode attention Triton kernel：一个 program 负责（请求，query head），按 `block_table` 逐页读 K、V，online softmax 累加；支持 GQA、最后一页不满、`seq_len=0` 的补齐请求；LBNHC、LBHNC 两种布局各对拍一次 `paged_attention.py`。依赖 `triton>=3.8`，没有 GPU 时用 `TRITON_INTERPRET=1` | 上篇第五章第 4 节 |
| `vllm_lab_attention.py` | 把 `triton_paged_decode.py` 接成 vLLM v0.35.0 的一个 attention 后端 `LAB_ATTN`：纯 decode 的步用自己的 kernel，有 prefill 的步交给 `TRITON_ATTN`。要 vLLM v0.35.0、Triton 和 NVIDIA GPU | 下篇第六章第 3 节 |
| `check_lab_attention.py` | 没有 GPU 时核对上一个脚本：用 vLLM 的真实源码（登记表、能力检查、`TritonAttentionImpl`），kernel 换成 PyTorch 的 CPU 实现，走 prefill、混合、补齐的 decode 三步 | 下篇第六章第 4 节的输出块 |

## 运行

只依赖 PyTorch 2.1 及以上（CPU 即可，在 PyTorch 2.2.2 上跑过）：

```bash
python paged_attention.py
python kv_layouts.py
python fp8_kv_cache.py        # 要有 torch.float8_e4m3fn
python prefix_and_window.py   # 要和 paged_attention.py 放在同一目录
python triton_paged_decode.py # 要 triton>=3.8 和 NVIDIA GPU；没有 GPU：TRITON_INTERPRET=1 python triton_paged_decode.py
python check_lab_attention.py <vLLM v0.35.0 源码目录>   # 只要源码，不用安装 vLLM
```

`paged_attention.py`、`fp8_kv_cache.py`、`prefix_and_window.py` 的随机种子固定，重跑输出不变；`kv_layouts.py` 没有随机数。
