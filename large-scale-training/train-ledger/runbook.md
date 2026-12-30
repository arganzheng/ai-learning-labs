# run42 值班手册

每个症状：检查 → 处置 → 升级。

环境速查（开训前填好）：dump 目录、日志目录、rank → 节点 / GPU 映射表、排除列表怎么改、怎样触发重启、联系人。

<a id="step-stalled"></a>

## step 停止（TrainingStepStalled）
  1. 看是否已有通信超时：grep -rl "Operation timed out after" <log_dir>
     有 → 进程约 15 s 后自行退出，dump 已在 comm_traces/。先数文件：
          齐 → 跑 torchfrtrace（《长时训练的可观测与运维》第四章第 2 节「完整走一遍」）
          缺 → 先查缺的 rank：stacks、退出码、dmesg；torchfrtrace 加 --allow-incomplete-ranks（同章第 3 节）
     无 → 看第 2 步
  2. 看是不是重启中：Grafana 面板 "restarts" 最近 10 分钟有没有 +1
     是 → 等恢复，记下退出原因
     否 → 训练还没超时，或卡在 NCCL 之外：py-spy dump 全部 rank，或打开调试服务 /stacks；
          再访问 /fr_dump_file?backend=nccl2 提前存一份 dump
  3. 硬件：DCGM_FI_DEV_XID_ERROR > 0 的卡（值是最近一次的编号）；dmesg -T | grep Xid
  4. 处置：
     - 某 rank 缺席（没有 dump，或 missing ranks）且 dmesg 有该节点 XID → 把节点加入排除列表，触发重启，从最近 checkpoint 恢复
     - FR 指出代码问题（missing ranks / TYPE_MISMATCH / SIZE_OR_SYNTAX，无硬件异常）→ 记录序号与栈，重启；白天修代码
     - FR "No errors found" 且无 XID → 查网络（IB 计数器、节点连通性）；无结论则整体重启
  5. <a id="restart-loop"></a>升级（TrainingRestartLoop 也看这里）：重启后 30 分钟内再次 hang → 叫二线；连续 3 次 → 停任务

<a id="mfu-degraded"></a>

## 变慢（TrainingMfuCollapsed：掉一半以上；TrainingMfuDegraded：下滑 > 15%）
  1. topk(8, train_compute_time_s) —— 集中在少数 rank？（不看 step 时间：各 rank 被集合通信拉齐）
     是 → 那些 rank 的 DCGM_FI_DEV_SM_CLOCK_HERTZ / GPU_TEMP_CELSIUS / NVLINK_CRC_ERROR_TOTAL；straggler 路径
     否 → 全体一致变慢：train_data_wait_s / train_step_time_s 涨？→ 数据；increase(train_num_alloc_retries[10m]) > 0 或 train_mem_inactive_split 涨？→ 碎片；都没涨 → 网卡错误与重传、存储
  2. 处置：straggler → 先存一份 checkpoint（Megatron 开了 --exit-signal-handler 时发 SIGTERM）再隔离节点重启，不等下一次定期保存；碎片 → 下次重启加 expandable_segments；数据 → 记录，白天处理
  3. 升级：无法归因且持续 > 2 h → 叫二线

<a id="loss-nan"></a>

## loss NaN（TrainingLossNotFinite）
  1. 框架是否已停止（torchtitan 在更新参数前断言退出；Megatron 看 number of nan iterations，loss 是 NaN 时日志里没有 loss 字段）
  2. 看《训练稳定性》第二章的信号：grad norm 与 max_attention_logit 在 NaN 前 100 步的形态；数据位置
  3. 处置：回退到 NaN 前 ≥ 100 步的 checkpoint，跳过对应的数据区间（见《训练稳定性》第五章），重启
  4. 升级：同一位置再次 NaN → 数据问题，叫数据负责人；不同位置 → 数值问题，叫算法负责人

<a id="ckpt-failed"></a>

## checkpoint 失败（CheckpointSaveFailed）
  1. 存储可用性（df、对象存储健康）；异步保存的后台进程是否还在
  2. 处置：存储问题 → 修复后手动触发一次保存确认；框架问题 → 记录错误，缩短间隔用本地 NVMe 兜底
  3. 升级：两个 checkpoint 间隔内无法恢复保存 → 停任务（继续跑的每一步都可能白跑）

<a id="xid"></a>

## 节点 XID / ECC DBE（GpuXidError / GpuEccDbe）
  1. 该节点是否在任务里（rank → host 映射表）；XID 码含义（79 掉卡、48 DBE、63/64 行重映射、31/43 通常是软件）
  2. 处置：任务尚未受影响 → 在下一个 checkpoint 后主动排除该节点并重启（比等它把任务拖 hang 便宜）；已 hang → 见 hang 路径
