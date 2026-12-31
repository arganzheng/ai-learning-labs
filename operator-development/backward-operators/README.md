# backward-operators

《带反向的算子》的练习代码。除 `triton_rmsnorm_fwd_bwd.py` 外只依赖 torch 和标准库，CPU 上就能跑。

对应文章：[《带反向的算子》](https://arganzheng.life/operators-with-backward.html)。

| 脚本 | 内容 | PyTorch 版本 | 预期输出在文章哪里 |
|---|---|---|---|
| `autograd_graph.py` | `silu(y1) * y2` 建出的图、节点保存的张量 | 在 2.2.2 上跑过 | 第三章第 1 节 |
| `backward_steps.py` | 文章里各张图的数值：梯度沿图往回走、7 个 token 的 `weight` 梯度与 3 个 program 的部分和、重算 dropout | 在 2.2.2 上跑过 | 第二、三、五、八章的图 |
| `rmsnorm_backward.py` | RMSNorm 的原语版与 `torch.autograd.Function` 版；手算核对、有限差分、`gradcheck`、保存的张量 | 在 2.2.2 上跑过 | 第二章第 2、4 节，第四章第 3、4 节 |
| `rmsnorm_custom_op.py` | RMSNorm 的 `torch.library.custom_op` + `register_autograd` 版；`gradcheck`、`opcheck` | **2.4 及以上** | 第四章第 5 节、第九章第 3 节（PyTorch 2.14.0 CPU） |
| `triton_rmsnorm_fwd_bwd.py` | RMSNorm 的前向、反向各一个 Triton kernel（`dw` 两步归约，另带 `tl.atomic_add` 对照），用 `custom_op` + `register_autograd` 接成算子；与原语版对拍、`gradcheck`、`opcheck` | **2.4 及以上**，另需 `triton>=3.8`；有 NVIDIA GPU，或用 `TRITON_INTERPRET=1` 在 CPU 上跑 | 第五章 |
| `swap_into_layer.py` | 两层的小模型里换掉 5 处 RMSNorm，核对换前换后的输出、梯度和保存的字节数 | 默认在 2.2.2 上跑过；`--impl triton` 要 2.4 及以上和 GPU，还没有在 GPU 上跑过 | 第十章第 2 节 |
| `inplace_after_save.py` | 保存之后原地修改，反向时报错 | 在 2.2.2 上跑过 | 第七章第 1 节 |
| `recompute_rng.py` | 带 dropout 的一段在 `torch.utils.checkpoint` 下恢复 / 不恢复 RNG 状态 | 在 2.2.2 上跑过 | 第八章第 2 节 |

## 运行

```bash
python autograd_graph.py
python backward_steps.py
python rmsnorm_backward.py
python rmsnorm_custom_op.py     # 需要 PyTorch 2.4 及以上
python triton_rmsnorm_fwd_bwd.py                      # 有 NVIDIA GPU；需要 triton>=3.8
TRITON_INTERPRET=1 python triton_rmsnorm_fwd_bwd.py   # 没有 GPU：解释器在 CPU 上逐个 program 执行
python inplace_after_save.py    # 预期以 RuntimeError 结束，退出码 1
python recompute_rng.py
python swap_into_layer.py
```

- 文章里的输出都来自 PyTorch 2.2.2（CPU，x86_64 macOS 上能装的最后一个版本）。随机输入都固定了种子，重跑输出不变。
- `rmsnorm_custom_op.py` 用到的 `torch.library.custom_op` 从 2.4 起才有。低于 2.4 时脚本打印一句提示后退出（退出码 1），不抛调用栈；文章里它的输出来自 Linux、PyTorch 2.14.0（CPU）；`--compile` 只跑 `torch.compile` 的验证，需要 C++ 编译器。
- `inplace_after_save.py` 的报错文本随版本略有不同：2.2.2 写 `output 0 of AddBackward0`，v2.14.0 的源码会写成 `output 0 of Add`，提示里多了 `check_nan=False`。
