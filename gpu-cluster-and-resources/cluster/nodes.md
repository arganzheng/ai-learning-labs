```text
角色            数量   建议规格                            说明
──────────────  ────  ─────────────────────────────────  ──────────────────────────────────────────────
control-plane    1    4 vCPU / 8 GB，无 GPU                 kubeadm init；带 node-role.kubernetes.io/control-plane 污点
gpu-worker       3    每台 1 张 NVIDIA GPU（云上单卡按需实例即可）  kubeadm join；本篇不装驱动之外的任何 GPU 组件

硬件对后续篇目的影响：
- 《容器里的 GPU》《AI 任务调度》和后两个系列：任意 NVIDIA GPU 即可（T4 / L4 / A10 都行）
- 《GPU 共享与切分》的 MIG 部分：需要 A100 或 H100；没有则只做 HAMi 与时间片
- 《RDMA 进容器》：需要 IB 或 RoCE 网卡的实例；没有则用 host network 做配置走读
- 《DRA》：不需要 GPU，用示例驱动模拟

Kubernetes 版本：v1.38.0（《DRA》要用的 resource.k8s.io/v1 是 GA 版本）
容器运行时：containerd（《容器里的 GPU》里 Container Toolkit 与 CDI 的配置以它为准）
CNI：任意（Calico / Cilium / Flannel）；《RDMA 进容器》加 Multus 时保留它作为默认网络

kubeadm 的最小命令序列（控制面节点）：
  kubeadm init --kubernetes-version v1.38.0 --pod-network-cidr <CNI 要求的网段>
  # 安装 CNI
  kubeadm token create --print-join-command        # 在三台 worker 上执行输出的 join 命令

本篇结束时的预期状态：
  kubectl get nodes                                 # 4 个 Ready
  kubectl get node <gpu-worker> -o jsonpath='{.status.allocatable}'
  # 看有没有 nvidia.com/gpu 这个键：没装 device plugin 时应当没有
```
