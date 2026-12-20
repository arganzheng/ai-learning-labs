# attention-backend

带分页 KV cache 的 attention 的最小实现，以及同一块 KV cache 在两种物理布局下的寻址，在 CPU 上用 PyTorch 写。

对应文章：[《算子开发（04）：attention 后端与 KV cache》](https://arganzheng.life/attention-backends-and-kv-cache-operators.html)。

| 脚本 | 内容 | 预期输出在文章哪里 |
|---|---|---|
| `paged_attention.py` | 分配 KV cache、按 `slot_mapping` 写、按 `block_table` 读并计算，和不分页的参考实现对照（prefill、decode、混合 batch 四步） | 手算例子对第二章第 1 节的表；全部输出在第三章第 4 节的输出块 |
| `kv_layouts.py` | 同一块缓冲区按 LBNHC、LBHNC 两种布局看成 `[B, H, N, C]` | 第四章第 1 节的输出块 |

## 运行

只依赖 PyTorch 2.1 及以上（CPU 即可，在 PyTorch 2.2.2 上跑过）：

```bash
python paged_attention.py
python kv_layouts.py
```

`paged_attention.py` 的随机种子固定为 0，重跑输出不变；`kv_layouts.py` 没有随机数。
