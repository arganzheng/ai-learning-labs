# 多模态与生成模型的训练基础设施：从一个 batch 到一次训练 — 配套代码

博客系列：[《多模态与生成模型的训练基础设施：从一个 batch 到一次训练》](https://arganzheng.life/multimodal-and-generative-model-training-infrastructure.html)（Infra 地图 11）。

| 文件 | 文章 | 内容 | 依赖 |
|---|---|---|---|
| `multimodal_training_ledger.py` | [01 负载画像](https://arganzheng.life/multimodal-training-workload-anatomy-and-cost-ledger.html) | 单样本账本：数据、冻结编码、主干三段的 FLOPs（每个部件按几倍前向记）、每样本字节数、显存、时间与数据段的供给速率；内置 Qwen3-8B、FLUX.1-dev、Wan2.1-14B、Qwen3-VL-8B，分辨率 / 帧数 / 图像数 / 冻结组合 / 激活重算可调；`--vae` 打印两个 VAE 编码器逐级的 FLOPs | 无 |

```bash
python multimodal_training_ledger.py                                      # 四个算例
python multimodal_training_ledger.py --model flux --res 256 --recompute   # torchtitan 默认配方的口径
python multimodal_training_ledger.py --model wan --frames 49              # 换帧数
python multimodal_training_ledger.py --model vlm --train merger           # VLM 第一阶段
python multimodal_training_ledger.py --vae                                # VAE 编码器逐级
```

`expected/` 是默认运行与 `--vae` 的完整输出。所有数字都是理论估算（标称峰值 × 给定 MFU），用于数量级判断与相互比较，不是实测；笔记本 CPU 就能跑。
