"""同一块 KV cache 的逻辑形状与物理布局：逻辑上总是 [B, H, N, C]，
物理上先排 token（LBNHC）还是先排 head（LBHNC），由 stride 决定。

依赖：只要 PyTorch（CPU 即可，在 PyTorch 2.2.2 上跑过），不需要 GPU 和其他包。
运行：python kv_layouts.py（几秒钟；没有随机数）
输出：两种布局各四行：stride、一个格子的 K / V 下标、两个 head 的间距、CPU 拆法能不能用。

对应文章：《算子开发（04）：attention 后端与 KV cache》第四章。
"""

import torch

B, H, N, D = 2, 2, 4, 2  # 块数、KV head 数、每块 token 数、head_dim
C = 2 * D                # 一个（head，token）格子：K 的 D 个数接 V 的 D 个数


def logical_view(buf, physical_order):
    """把一维缓冲区看成逻辑形状 [B, H, N, C]；physical_order 是物理上从外到内的维度顺序。"""
    size = {"B": B, "H": H, "N": N, "C": C}
    stride, step = {}, 1
    for dim in reversed(physical_order):  # 最内层的维度步长为 1
        stride[dim] = step
        step *= size[dim]
    return torch.as_strided(buf, (B, H, N, C), tuple(stride[d] for d in "BHNC"))


def show(name, physical_order):
    buf = torch.arange(B * H * N * C)  # 每个元素的值就是它在显存里的下标
    kv = logical_view(buf, physical_order)
    print(f"== {name}：物理顺序 {physical_order}，逻辑 stride {tuple(kv.stride())} ==")

    # FlashAttention、Triton、FlashInfer、FlexAttention 的拆法：K、V 在最后一维各占一半
    key_cache, value_cache = kv.transpose(1, 2).split(D, dim=-1)  # 各 [B, N, H, D]
    print("块 1、token 2、head 1 的 K 在", key_cache[1, 2, 1].tolist(),
          "V 在", value_cache[1, 2, 1].tolist())
    print("块 1、token 2 的两个 head 的 K 相差",
          (key_cache[1, 2, 1, 0] - key_cache[1, 2, 0, 0]).item(), "个元素")

    # CPU 后端的拆法：把 [B, H, N, 2D] 重新看成 [B, H, 2N, D]，前 N 行当 K，后 N 行当 V
    try:
        k_rows, v_rows = kv.view(B, H, 2 * N, D).chunk(2, dim=2)
        print("CPU 拆法：块 1、head 1 的 K 占", k_rows[1, 1].flatten().tolist())
    except RuntimeError as e:
        print("CPU 拆法不能用：", str(e).split(".")[0])


if __name__ == "__main__":
    show("LBNHC（旧称 NHD）", "BNHC")
    show("LBHNC（旧称 HND）", "BHNC")
