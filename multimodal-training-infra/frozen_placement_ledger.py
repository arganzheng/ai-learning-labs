"""冻结编码器的五种放法、LoRA 与全量训练：每卡账（按公式估算，不是实测）。

  python frozen_placement_ledger.py                 # torchtitan flux_dev 默认配置：8 卡、每卡 32 个 256² 样本
  python frozen_placement_ledger.py --batch 4       # 每卡 4 个样本：T 跌破 PCIe 门槛

只用 Python 标准库。
"""
import argparse

GiB, MiB = 2**30, 2**20
PEAK, ETA = 989e12, 0.4          # H100 bf16 dense 峰值、MFU
NVLINK, PCIE = 300e9, 50e9       # 有效带宽，单向，字节/秒


def step_time(compute, n_blocks, bytes_per_block, bw):
    """逐块搬、与上一块的计算重叠：第一块的搬运露在外面，之后每块只露出比计算慢的部分。"""
    if bytes_per_block == 0:
        return compute
    move = bytes_per_block / bw
    blk = compute / n_blocks
    return compute + move + (n_blocks - 1) * max(0.0, move - blk)


def ledger(name, p_blk, p_root, n_blocks, flops_per_sample, gpus, batch, tokens):
    w_blk, w_root = 2 * p_blk, 2 * p_root            # bf16 字节
    w = w_blk + w_root
    compute = batch * flops_per_sample / (PEAK * ETA)
    gather = (gpus - 1) / gpus * w_blk                # 每步每卡经 NVLink 收到的字节
    shard = w / gpus                                  # 每卡自己那一片
    rows = [
        ("每卡一份", w, 0, 0, compute),
        ("FSDP 分片", shard + w_root, gather, 0,
         step_time(compute, n_blocks, gather / n_blocks, NVLINK)),
        ("FSDP + offload", w_root, gather, shard,
         step_time(compute, n_blocks, shard / n_blocks, PCIE) + gather / n_blocks / NVLINK),
        ("整份 offload", 0, 0, w, step_time(compute, n_blocks, w / n_blocks, PCIE)),
        ("编码集群", 0, 0, 0, 0.0),
        ("预先算好", 0, 0, 0, 0.0),
    ]
    print(f"{name}：{(p_blk + p_root) / 1e9:.3f}B 参数，每卡每步 T = {batch * tokens} token，"
          f"编码 {batch * flops_per_sample / 1e12:.1f} TFLOPs")
    print(f"  门槛 T* = η·峰值 / 带宽：NVLink {PEAK * ETA / NVLINK:.0f}，PCIe {PEAK * ETA / PCIE:.0f}")
    for k, mem, nv, pc, t in rows:
        print(f"  {k:<14} 常驻 {mem / GiB:5.2f} GiB  NVLink {nv / 1e9:5.2f} GB"
              f"  PCIe {pc / 1e9:5.2f} GB  编码 {t:.3f} s")
    return compute


def encoder_cluster(encode_s, train_s, batch, bytes_per_sample):
    """编码搬到另一组卡：两边速率要相等。"""
    print("编码集群")
    print(f"  每步编码 {encode_s:.2f} s、训练 {train_s:.2f} s：1 张编码卡供 {train_s / encode_s:.1f} 张训练卡")
    print(f"  每张训练卡从网络读 {batch * bytes_per_sample / MiB:.0f} MiB / 步，"
          f"{batch * bytes_per_sample / MiB / train_s:.0f} MiB/s")


def lora(p_total=11.9e9, r=16):
    """FLUX.1-dev：diffusers 的 LoRA 脚本默认挂的层，A 是 d_in×r、B 是 r×d_out。"""
    d = 3072
    double = 8 * r * 2 * d + 4 * r * 5 * d            # 8 个 attention 投影；两路 FFN 各 d→4d、4d→d
    single = 3 * r * 2 * d                            # q、k、v
    p = 19 * double + 38 * single
    print(f"LoRA（FLUX.1-dev，r = {r}）")
    print(f"  训练 {p / 1e6:.1f}M 参数，{p * 16 / GiB:.2f} GiB；冻结的主干 {2 * p_total / GiB:.1f} GiB")
    print(f"  全量训练的参数侧 {p_total * 16 / GiB:.0f} GiB")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--gpus", type=int, default=8)
    a = a.parse_args()
    L, d, ff = 24, 4096, 10240                            # T5-XXL 编码器
    t5_blk = L * (4 * d * d + 3 * d * ff)
    t5_flops = 2 * t5_blk * 512 + 4 * L * 512**2 * d
    t5 = ledger("T5-XXL", t5_blk, 32128 * d, L, t5_flops, a.gpus, a.batch, 512)
    clip_blk = 12 * 12 * 768 * 768                        # CLIP-L 文本编码器
    clip_flops = 2 * clip_blk * 77 + 4 * 12 * 77**2 * 768
    clip = ledger("CLIP-L", clip_blk, 49408 * 768, 12, clip_flops, a.gpus, a.batch, 77)
    vae = a.batch * 0.27e12 / (PEAK * 0.2)                # 256² 的 VAE 编码，MFU 0.2
    dit = a.batch * 4 * 10.32e12 / (PEAK * ETA)           # 256² 的 DiT，全量重算 = 4 次前向
    emb = 512 * 4096 * 2 + 16 * 32 * 32 * 2 + 768 * 2     # T5 嵌入 + latent + CLIP 池化向量
    encoder_cluster(t5 + clip + vae, dit, a.batch, emb)
    lora()


if __name__ == "__main__":
    main()
