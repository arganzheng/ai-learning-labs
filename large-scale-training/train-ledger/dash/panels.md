# Grafana 面板清单

一行一块，按任务层、进程层、硬件层、事件排。给查询，不给 JSON dashboard。

| 层 | 面板 | 查询 | 显示 |
|---|---|---|---|
| 任务层（按 job） | step 进度 | max by (run)(train_step) | 单位 none；右轴 time() - train_last_step_completed_timestamp_seconds |
| 任务层（按 job） | loss | avg by (run)(train_loss)；min/max 作阴影 | 对数轴可选 |
| 任务层（按 job） | grad norm | avg by (run)(train_grad_norm)；阈值线 = 裁剪阈值 1.0 |  |
| 任务层（按 job） | MFU / TFLOPS | avg by (run)(train_mfu)；阈值线 = 基准 × 0.5、× 0.85 与 × 0.95 | 单位 percent |
| 任务层（按 job） | step 时间 | quantile_over_time(0.5, max by (run)(train_step_time_s)[1h:]) 与 0.95；p95/p50 比值 | 单位 s；比值 > 1.2 标红 |
| 任务层（按 job） | token/s | sum by (run)(train_tps) |  |
| 任务层（按 job） | checkpoint | train_ckpt_duration_s（柱）；increase(train_ckpt_failed_total) | 单位 s |
| 任务层（按 job） | 有效训练时间 | avg_over_time(train_effective_fraction[24h]) | 单位 percent；阈值线 0.85 / 0.90 |
| 进程层（按 rank，热力图或 topk） | 计算时间热力图 | train_compute_time_s | rank 为 y 轴；颜色 = 相对各 rank 中位数 |
| 进程层（按 rank，热力图或 topk） | 阶段时间 topk | topk(5, train_compute_time_s)；fetching_batch 用 topk(5, train_span_seconds{name="fetching_batch"}) | torchtitan 的 `forward_backward` span 是墙钟时间，含 FSDP 的 all-gather 与 reduce-scatter 等待，各 rank 也被拉齐，不拿来找慢 rank |
| 进程层（按 rank，热力图或 topk） | 显存 | train_mem_reserved_peak · train_mem_allocated_peak · train_mem_inactive_split | 单位 bytes；每 rank 一线或 max/min |
| 进程层（按 rank，热力图或 topk） | 分配器重试 | increase(train_num_alloc_retries[1h]) by rank | > 0 标红 |
| 进程层（按 rank，热力图或 topk） | 数据等待 | train_data_wait_s / train_step_time_s by rank | 单位 percent |
| 硬件层（按 hostname, gpu） | SM 时钟 | DCGM_FI_DEV_SM_CLOCK_HERTZ；阈值线 1.5e9 | 单位 hertz |
| 硬件层（按 hostname, gpu） | 温度 / 功耗 | DCGM_FI_DEV_GPU_TEMP_CELSIUS · DCGM_FI_DEV_BOARD_POWER_WATTS | 单位 celsius / watt |
| 硬件层（按 hostname, gpu） | Tensor core 活跃 | DCGM_FI_PROF_TENSOR_UTIL_RATIO | 单位 percentunit（0–1）；与 MFU 同趋势；某卡显著低标红 |
| 硬件层（按 hostname, gpu） | 错误计数 | DCGM_FI_DEV_XID_ERROR（最近一次的编号） · ECC_DBE_VOL_TOTAL · ROW_REMAP_PENDING · NVLINK_CRC_ERROR_TOTAL · PCIE_REPLAY_TOTAL | 表格，非 0 标红 |
| 硬件层（按 hostname, gpu） | NVLink 流量 | DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND by gpu | 单位 bytes/sec；同一节点 8 卡应对称 |
| 事件 | 重启 / checkpoint / 告警 | 注解（annotations）叠在任务层（行 1）的所有图上 | 用 Loki 或 Alertmanager 作注解源 |
