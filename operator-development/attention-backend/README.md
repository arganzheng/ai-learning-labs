# attention-backend

带分页 KV cache 的 attention 的最小实现，同一块 KV cache 在两种物理布局下的寻址，FP8 KV cache 的读写，以及 prefix caching 与滑动窗口下的元数据，在 CPU 上用 PyTorch 写。

对应文章：[《算子开发（05）：attention 后端与 KV cache》](https://arganzheng.life/attention-backends-and-kv-cache-operators.html)。

| 脚本 | 内容 | 预期输出在文章哪里 |
|---|---|---|
| `paged_attention.py` | 分配 KV cache、按 `slot_mapping` 写、按 `block_table` 读并计算，和不分页的参考实现对照（prefill、decode、混合 batch 四步） | 手算例子对第二章第 1 节的表；全部输出在第三章第 4 节的输出块 |
| `kv_layouts.py` | 同一块缓冲区按 LBNHC、LBHNC 两种布局看成 `[B, H, N, C]` | 第四章第 1 节的输出块 |
| `fp8_kv_cache.py` | 四个 K 值按 `k_scale` 存成 FP8 E4M3 再读回；两种读法（读入时反量化、scale 并进分数）；scale 取校准值和默认 1.0 的误差对比 | 第四章第 10 节的输出块 |
| `prefix_and_window.py` | prefix caching 命中两块时的元数据与结果对照；滑动窗口把窗口外的块换成 0 号块后，按窗口读与不按窗口读的对照（导入 `paged_attention.py` 的函数） | 第六章第 9 节的输出块 |

## 运行

只依赖 PyTorch 2.1 及以上（CPU 即可，在 PyTorch 2.2.2 上跑过）：

```bash
python paged_attention.py
python kv_layouts.py
python fp8_kv_cache.py        # 要有 torch.float8_e4m3fn
python prefix_and_window.py   # 要和 paged_attention.py 放在同一目录
```

`paged_attention.py`、`fp8_kv_cache.py`、`prefix_and_window.py` 的随机种子固定，重跑输出不变；`kv_layouts.py` 没有随机数。
