# 大规模训练工程：从并行策略到容错恢复 — 配套实验

博客系列：[总纲](https://arganzheng.life/large-scale-training-from-parallelism-to-fault-tolerance.html)（Infra 地图 09），14 篇正文加一篇总结。

文件名开头的数字只用来排序，07 以后与篇号不同，按下表对应：

| 篇 | 文章 | 小实验与子命令 | 配图脚本 | `train-ledger/` 里的文件 |
|---|---|---|---|---|
| 01 | [训练任务的状态解剖](https://arganzheng.life/training-state-anatomy-memory-and-mfu.html) | `01_state_toys.py`：bytes activations flops timeline | `01_state_figures.py` | `ledger/`、`cli.py`、`probe_memory.py` |
| 02 | [并行策略全景](https://arganzheng.life/parallelism-strategies-which-state-to-shard.html) | `02_parallelism_toys.py`：zero tp cp/ring ulysses pp bubble ep mesh | `02_parallelism_figures.py` | `ledger/parallel.py` |
| 03 | [Megatron-LM](https://arganzheng.life/megatron-lm-architecture-and-source-guide.html) | `03_megatron_toys.py`：groups buffer 1f1b；`03_06_one_param.py` | `03_megatron_figures.py` | `runs/megatron/` |
| 04 | [DeepSpeed](https://arganzheng.life/deepspeed-architecture-and-source-guide.html) | `04_deepspeed_toys.py`：shards lifecycle memory；`03_06_one_param.py`；`04_06_live_params.py`：ds-default ds-near | `04_deepspeed_figures.py` | `runs/deepspeed/` |
| 05 | [torchtitan](https://arganzheng.life/torchtitan-architecture-and-source-guide.html) | `05_torchtitan_toys.py`：mesh dtensor meta fsdp；`03_06_one_param.py` | `05_torchtitan_figures.py` | `runs/titan/` |
| 06 | [三个框架对比](https://arganzheng.life/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) | `06_compare_toys.py`：shard pp saw；`03_06_one_param.py`；`04_06_live_params.py`：全部 | `06_compare_figures.py` | — |
| 07 | [千卡配置与调优（上）](https://arganzheng.life/thousand-gpu-configuration-deriving-parallelism.html) | `07_config_toys.py`：config accum recompute | `07_config_figures.py` | — |
| 08 | [千卡配置与调优（下）](https://arganzheng.life/thousand-gpu-tuning-finding-lost-mfu.html) | — | `07_config_figures.py` | `mfu_breakdown.py`、`sweep/recipes.py` |
| 09 | [分布式 checkpoint](https://arganzheng.life/distributed-checkpoint-format-async-save-and-resharding.html) | `08_ckpt_toys.py`：save reshard async young | — | `ckpt/`、`ledger/checkpoint_interval.py` |
| 10 | [容错与弹性（上）](https://arganzheng.life/fault-tolerance-fast-recovery.html) | `09_ft_toys.py`：mtbf watchdog elastic | — | `ledger/availability.py`、`chaos/kill_rank.py`、`ft_recipe.py`、`torchft_demo.sh` |
| 11 | [容错与弹性（下）](https://arganzheng.life/fault-tolerance-stragglers-and-silent-corruption.html) | `09_ft_toys.py`：straggler | — | `chaos/slow_rank.py`、`corrupt_grad.py` |
| 12 | [训练稳定性](https://arganzheng.life/training-stability-loss-spikes.html) | `10_stab_toys.py`：spike logit bf16；`10_clip_skip.py` | `10_stab_figures.py` | `signals/` |
| 13 | [训练数据管线](https://arganzheng.life/training-data-pipeline-sample-to-token.html) | `10_data_chain.py`；`10_stab_toys.py`：packing resume | `10_stab_figures.py` | `data/replay_check.py` |
| 14 | [长时训练的可观测与运维](https://arganzheng.life/long-running-training-observability-and-operations.html) | `11_obs_toys.py`：fr timers ranks alert | `11_obs_figures.py` | `dash/`、`runbook.md`、`chaos/fr_hang_drill.py`、`fr_watch.py` |
| 总结 | [系列总结与通关自测](https://arganzheng.life/large-scale-training-series-recap-and-self-test.html) | `12_recap_toys.py`：ledger | — | — |

**没有 GPU 也能跑。** `torch.distributed` 的 gloo 后端在 4 个 CPU 进程之间做 all-reduce / reduce-scatter / all-gather / all-to-all / send-recv，语义与 NCCL 在 GPU 之间完全相同，只是慢。每个子实验都把并行版的结果与「单进程算一遍」的参考值对数：

| 子实验 | 真跑的是什么 | 验证 |
|---|---|---|
| `zero` | 8 个梯度元素：all-reduce vs reduce-scatter + 更新 + all-gather | 两条路结果相同——ZeRO-1/2 通信量不变的那条等式 |
| `tp` | X(1×2) → A 列切 → ReLU → B 行切，N_t = 2；`f` / `g` 两个 autograd.Function 与 Megatron `mappings.py` 同构 | 前向 Z、反向 dA / dB / dX 与单卡逐格相等（数字小到能手算） |
| `cp` | 8 个 token 切 4 卡，K/V 沿环 `isend` / `recv` 3 步，online-softmax 合并 | 与完整注意力差 1e-7 |
| `pp` | 4 层各放一个进程，4 个 micro-batch，GPipe 顺序 | 各 stage 权重梯度与单卡差 1e-7 |
| `ep` | 8 个专家、k = 2、4 进程各持 2 个；token 按路由 all-to-all 去专家所在进程再回来；反向是 split 互换的 all-to-all | 前向误差 0、梯度差 1e-6；同时打印 dispatch 矩阵、每进程负载 ρ、容量因子 1.25 下溢出的专家 |

```bash
pip install -r ../requirements.txt          # 只需要 torch（CPU 版即可）
python 02_parallelism_toys.py               # 全部
python 02_parallelism_toys.py tp ep         # 只跑几个
python 10_data_chain.py --megatron /path/to/Megatron-LM   # 另需 Megatron Core 0.21.0 源码、numpy 和 C++ 编译器
```

## 需要较新 PyTorch 的子实验

其余的在 PyTorch 2.2.2（CPU）上跑过。下面几个用到更新的接口：

| 子实验 | 用到 |
|---|---|
| `02` bubble、`06` pp | `torch.distributed.pipelining` |
| `05` dtensor、fsdp | `torch.distributed.tensor` 的 `redistribute` 与 `fully_shard` |
| `06` shard、`08` 全部子命令 | `torch.distributed.tensor` 的公开名、`dcp.save(checkpoint_id=…)` |
| `11` fr | `torch.distributed.flight_recorder` 的分析器 |

## 实测 DeepSpeed 与 FSDP2 的通信量和参数驻留

`04_06_live_params.py` 用 8 个 CPU 进程跑真的 DeepSpeed 0.20.4 和 PyTorch FSDP2，数集合通信的次数和字节、同时活着的完整参数。模型是 1.5B Llama 每维缩到 1/8，DeepSpeed 的阈值缩到 1/64，所以占 N 的比例与原尺寸相同。`expected/` 里的输出来自 GitHub Actions 的 4 核 CPU 机器，PyTorch 2.16.0。激活、耗时和 GPU 峰值显存不在这里测。

```bash
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
DS_BUILD_OPS=0 pip install numpy deepspeed==0.20.4
python 04_06_live_params.py                 # 约 5 分钟；也可以只跑一个，例如 ds-default
```

## 输出与配图

`expected/` 与 `train-ledger/expected/` 是参考输出。随机种子固定，不同 torch 版本下小数末位可能有出入；毫秒数随机器和负载变，只看大小关系。`logit` 是混沌的训练过程，换 torch 版本后数值会不同，结论（不带 QK-LayerNorm 时一路涨）不变。

配图脚本把 SVG 写到 `out/`，文件名与博客 `img/in-post/` 相同；需要 matplotlib、fontTools，01 与 03 还要 torch。`10`、`11` 的图读 `expected/*.json`；跑 `10_stab_toys.py`、`11_obs_toys.py` 会改写这些 JSON。`out/` 里另有几张 `parallelism-*.svg` 是手写的，脚本不生成。

## `train-ledger/`

正文「对应演练」里的工具。除特别写明的以外，都在 `train-ledger/` 目录下执行。

**CPU 上跑过**：

| 文件 | 命令 | 做什么 |
|---|---|---|
| `cli.py`、`ledger/` | `python cli.py`；`python cli.py --model 70b --tokens 4194304 --gpus 1024 --step-time 4.5` | 参数、梯度、优化器状态、激活的字节数，FLOP 与 step 下限 |
| `ledger/parallel.py` | `python -m ledger.parallel` | 各种并行下每卡的显存与通信量 |
| `ledger/checkpoint_interval.py` | `python -m ledger.checkpoint_interval` | 最佳保存间隔与最小浪费 |
| `ledger/availability.py` | `python -m ledger.availability --delta 10` | 有效训练时间的五项分解 |
| `mfu_breakdown.py` | `python tests/test_mfu_breakdown.py` | 把 profiler 的 trace 拆成 MFU 的七项损失；测试用合成的 trace |
| `chaos/slow_rank.py`、`corrupt_grad.py` | `python chaos/run_cpu.py slow_rank` | 找慢的卡、找算错的卡（4 个 gloo 进程） |
| `chaos/kill_rank.py` | 见文件开头 | 一个 rank 崩溃，重启后从 checkpoint 接着跑；`crash` 方式在 gloo 上跑过 |
| `signals/logger.py`、`plot.py` | 见文件开头 | 每步一行 JSON 的信号记录与画图；`get_total_norm` 需较新的 PyTorch |
| `data/replay_check.py` | `python data/replay_check.py check 8` | 比较中断前后的样本序列；用手造的序列验证过 |
| `dash/jsonl_exporter.py` | `python dash/jsonl_exporter.py --dir signals_out --port 9400` | 把 JSONL 变成 Prometheus 指标，需 `prometheus_client` |
| `dash/alerts.yml` | `promtool test rules tests/alerts_test.yml` | 17 条告警规则；测试覆盖其中 4 条 |

`dash/panels.md` 是面板清单，`runbook.md` 是值班手册，规则里的 `runbook` 字段指向它的各节。规则用到的 `train_mfu_baseline`、`train_restart_total`、`train_ckpt_failed_total`、`train_effective_fraction` 等，要由训练脚本或启动器写进 JSONL（`SignalLogger.log()` 收任意额外字段）。

**未实测**（需要 GPU 或对应框架，按源码写成）：

| 文件 | 需要 |
|---|---|
| `runs/megatron/run.sh` | 8 卡，Megatron Core |
| `runs/deepspeed/` | 8 卡，DeepSpeed；`build_llama_1b()`、`mock_batches()` 要自己提供 |
| `runs/titan/ledger_llama3_1b.py` | 8 卡，torchtitan |
| `probe_memory.py` | CUDA |
| `sweep/recipes.py` | torchtitan，多卡 |
| `ckpt/async_dcp.py`、`ckpt/reshard_check.py` | 多卡 |
| `chaos/ft_recipe.py`、`chaos/torchft_demo.sh` | 多卡，torchtitan 与 torchft |
| `chaos/fr_hang_drill.py`、`chaos/fr_watch.py` | 8 卡，PyTorch 2.16.0 |
| `chaos/kill_rank.py` 的 `hang` 方式，以及三个演练的 torchrun + NCCL 路径 | 多卡 |
