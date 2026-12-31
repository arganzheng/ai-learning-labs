# 多模态与生成模型的训练基础设施：从一个 batch 到一次训练 — 配套代码

博客系列：[《多模态与生成模型的训练基础设施：从一个 batch 到一次训练》](https://arganzheng.life/multimodal-and-generative-model-training-infrastructure.html)（Infra 地图 11）。

| 文件 | 文章 | 内容 | 依赖 |
|---|---|---|---|
| `multimodal_training_ledger.py` | [01 负载画像](https://arganzheng.life/multimodal-training-workload-anatomy-and-cost-ledger.html) | 单样本账本：数据、冻结编码、主干三段的 FLOPs（每个部件按几倍前向记）、每样本字节数、显存、时间与数据段的供给速率；内置 Qwen3-8B、FLUX.1-dev、Wan2.1-14B、Qwen3-VL-8B，分辨率 / 帧数 / 图像数 / 冻结组合 / 激活重算可调；`--vae` 打印两个 VAE 编码器逐级的 FLOPs | 无 |
| `measure_tcpu.py` | [02 数据管线](https://arganzheng.life/multimodal-training-data-pipeline-decoding-and-latent-caching.html) | 量一个 cc12m-wds 分片的每样本 CPU 时间（解码、缩放、裁剪、分词），代入 W ≥ B·t_cpu / t_step 算 worker 数 | numpy、torch（CPU）、Pillow、transformers + 下载一个约 518 MiB 的分片 |
| `pack_balance.py` | [03 变长样本](https://arganzheng.life/variable-length-samples-bucketing-and-packing.html) | 同样的包、8 张卡：按 token 数分、整包按算量分（LPT）、只重分图像，三种分法一步各多花多少 | 无 |
| `frozen_placement_ledger.py` | [04 冻结模块放在哪](https://arganzheng.life/frozen-encoders-placement-and-precompute.html) | 冻结编码器每卡一份、FSDP 分片、CPU offload、编码集群、预先算好的每卡显存与搬运；LoRA 与全量训练的参数侧 | 无 |
| `vlm_pipeline_sim.py` | [05 异构模型怎样切](https://arganzheng.life/heterogeneous-model-parallelism-vlm-and-video-dit.html) | Qwen3-VL-8B 四段流水线的 1F1B 模拟：纯文本、带图、重新切分、视觉编码器单独一段，各自的步时间与空闲 | 无 |
| `diffusion_objective_ledger.py` | [06 扩散训练目标](https://arganzheng.life/diffusion-training-objective-system-costs.html) | 六种时间步取法的 σ 分布、loss 加权的有效样本数、EMA 的显存 / 带宽 / checkpoint、bf16 能表示几个时间步 | 无 |
| `eval_ledger.py` | [07 评测与采样](https://arganzheng.life/generative-model-evaluation-and-in-training-sampling.html) | 一次验证相当于多少步训练，FID / GenEval / VBench 的 GPU 时，异步评测要几张卡 | 无 |
| `torchtitan_flux_eval/` | 同上 | 带验证的 `flux_dev` 配方、异步评测的训练与评测配方、发现新 checkpoint 就生成的脚本（没有在 GPU 上跑过） | torchtitan v0.5.0，GPU |
| `distillation_ledger.py` | [08 步数蒸馏训练](https://arganzheng.life/few-step-distillation-training-three-networks.html) | DMD2 一次更新走几次前向、三个网络的每卡显存、fake 跟不跟得上学生的一维小例子、接着上次的轨迹会不会漏掉某一步 | 无 |
| `config_ledger.py` | [10 配置与排障](https://arganzheng.life/multimodal-training-configuration-and-troubleshooting.html) | 两个案例每种并行 / 重算方案的每卡显存与步时间，随机分配比均衡多花多少 | 无 |
| `triage_sim.py` | 同上 | 模拟「数据加载跟不上」「负载不均」「慢卡」三类故障的逐 rank 日志，并按规则判别 | 无 |

```bash
python multimodal_training_ledger.py                                      # 四个算例
python multimodal_training_ledger.py --model flux --res 256 --recompute   # torchtitan 默认配方的口径
python multimodal_training_ledger.py --model wan --frames 49              # 换帧数
python multimodal_training_ledger.py --model vlm --train merger           # VLM 第一阶段
python multimodal_training_ledger.py --vae                                # VAE 编码器逐级
python pack_balance.py                                                    # 约 4 秒
python frozen_placement_ledger.py --batch 4                               # 换每卡样本数，看搬运藏不藏得住
python vlm_pipeline_sim.py                                                # 改 IMGS、切分看第一段何时成瓶颈
python diffusion_objective_ledger.py                                      # 约 6 秒
python eval_ledger.py
python distillation_ledger.py                                             # 改 N 换分辨率，改 toy 的 rho 看 fake 跟得多快
python config_ledger.py
python triage_sim.py                                                      # 组合两种故障，看规则在哪里误判
python measure_tcpu.py cc12m-train-0000.tar                               # 先下载分片，命令见脚本开头
```

`expected/` 是账本默认运行、`--vae`、`pack_balance.py`、`frozen_placement_ledger.py`、`vlm_pipeline_sim.py`、`diffusion_objective_ledger.py`、`eval_ledger.py`、`distillation_ledger.py`、`config_ledger.py` 与 `triage_sim.py` 的完整输出（`measure_tcpu.py` 的结果随机器变，不收录）。除 `measure_tcpu.py` 外，所有数字都是理论估算（标称峰值 × 给定 MFU），用于数量级判断与相互比较，不是实测；笔记本 CPU 就能跑。
