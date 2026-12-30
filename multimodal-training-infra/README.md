# 多模态与生成模型的训练基础设施：从一个 batch 到一次训练 — 配套代码

博客系列：[《多模态与生成模型的训练基础设施：从一个 batch 到一次训练》](https://arganzheng.life/multimodal-and-generative-model-training-infrastructure.html)（Infra 地图 11）。

| 文件 | 文章 | 内容 | 依赖 |
|---|---|---|---|
| `multimodal_training_ledger.py` | [01 负载画像](https://arganzheng.life/multimodal-training-workload-anatomy-and-cost-ledger.html) | 单样本账本：数据、冻结编码、主干三段的 FLOPs（每个部件按几倍前向记）、每样本字节数、显存、时间与数据段的供给速率；内置 Qwen3-8B、FLUX.1-dev、Wan2.1-14B、Qwen3-VL-8B，分辨率 / 帧数 / 图像数 / 冻结组合 / 激活重算可调；`--vae` 打印两个 VAE 编码器逐级的 FLOPs | 无 |
| `measure_tcpu.py` | [02 数据管线](https://arganzheng.life/multimodal-training-data-pipeline-decoding-and-latent-caching.html) | 量一个 cc12m-wds 分片的每样本 CPU 时间（解码、缩放、裁剪、分词），代入 W ≥ B·t_cpu / t_step 算 worker 数 | numpy、torch（CPU）、Pillow、transformers + 下载一个约 518 MiB 的分片 |
| `pack_balance.py` | [03 变长样本](https://arganzheng.life/variable-length-samples-bucketing-and-packing.html) | 同样的包、8 张卡：按 token 数分、整包按算量分（LPT）、只重分图像，三种分法一步各多花多少 | 无 |

```bash
python multimodal_training_ledger.py                                      # 四个算例
python multimodal_training_ledger.py --model flux --res 256 --recompute   # torchtitan 默认配方的口径
python multimodal_training_ledger.py --model wan --frames 49              # 换帧数
python multimodal_training_ledger.py --model vlm --train merger           # VLM 第一阶段
python multimodal_training_ledger.py --vae                                # VAE 编码器逐级
python pack_balance.py                                                    # 约 4 秒
python measure_tcpu.py cc12m-train-0000.tar                               # 先下载分片，命令见脚本开头
```

`expected/` 是账本默认运行、`--vae` 与 `pack_balance.py` 的完整输出（`measure_tcpu.py` 的结果随机器变，不收录）。除 `measure_tcpu.py` 外，所有数字都是理论估算（标称峰值 × 给定 MFU），用于数量级判断与相互比较，不是实测；笔记本 CPU 就能跑。
