"""多模态与生成模型训练的单样本账本：数据、冻结编码、主干三段的 FLOPs、字节与秒。

文章：https://arganzheng.life/multimodal-training-workload-anatomy-and-cost-ledger.html

纯标准库。用法：
  python multimodal_training_ledger.py                       # 四个算例
  python multimodal_training_ledger.py --model flux --res 256
  python multimodal_training_ledger.py --model wan --frames 49
  python multimodal_training_ledger.py --model vlm --images 0 --train merger
  python multimodal_training_ledger.py --model flux --res 256 --recompute   # torchtitan 默认配方的口径
  python multimodal_training_ledger.py --vae                 # 两个 VAE 编码器逐级的 FLOPs
所有数字按公式估算，不是实测。
"""
import argparse
from dataclasses import dataclass

PEAK = 989e12          # H100 SXM BF16 稠密峰值，FLOP/s
HBM = 80e9             # 每卡显存，字节
GiB = 2 ** 30


# ---------- 一个 Transformer 部件：前向 FLOPs、参数、激活 ----------
@dataclass
class Tower:
    name: str
    layers: int        # 含 attention 的层数
    d: int             # 隐维度（attention 的 Q 宽度）
    ffn: int           # MLP 中间维
    p_tok: float       # 一个 token 经过的 GEMM 参数量
    params: float      # 总参数量（显存按它算）
    causal: bool = False

    def fwd(self, n_tok, n_seq=1):
        """一次前向：线性项 2·P_tok·N + attention 项 4·L·n²·d（每条序列）。"""
        n = n_tok / n_seq
        attn = 4 * self.layers * n * n * self.d * n_seq
        if self.causal:
            attn /= 2
        return 2 * self.p_tok * n_tok, attn

    def act_bytes(self, n_tok, recompute=False):
        """为反向保留的激活：Megatron 的 s·h·(18 + 4f/h)，FlashAttention、无 TP。

        全量重算时每层只留输入（2·s·h 字节），反向时再展开一层。
        """
        layer = n_tok * self.d * (18 + 4 * self.ffn / self.d)
        if recompute:
            return n_tok * self.d * 2 * self.layers + layer
        return layer * self.layers


def gemm_params(layers, d, d_q, d_kv, ffn, gated, extra=0.0):
    attn = d * d_q * 2 + d * d_kv * 2                # Q、O 与 K、V 投影
    mlp = d * ffn * (3 if gated else 2)
    return layers * (attn + mlp) + extra


# Qwen3-8B：也是 Qwen3-VL-8B 的语言模型
VOCAB = 151936
LLM = Tower("Qwen3-8B", 36, 4096, 12288,
            gemm_params(36, 4096, 4096, 1024, 12288, True, extra=4096 * VOCAB),
            8.19e9, causal=True)
# Qwen3-VL-8B 的视觉编码器（27 层 ViT）
VIT = Tower("Qwen3-VL ViT", 27, 1152, 4304,
            gemm_params(27, 1152, 1152, 1152, 4304, False, extra=1536 * 1152),
            0.415e9)
MERGER_P = 4608 * 4608 + 4608 * 4096            # 一个 merger：4608 → 4608 → 4096
N_MERGERS = 4                                    # merger + 3 个 deepstack merger
# FLUX.1-dev：19 个双流块 + 38 个单流块，一个 token 每块经过 12·d² 参数
FLUX = Tower("FLUX.1-dev DiT", 57, 3072, 4 * 3072, 57 * 12 * 3072 ** 2, 11.9e9)
# Wan2.1-14B：40 层；一个视频 token 每层过 self-attn 4d²、cross-attn 的 Q/O 2d²、FFN
WAN = Tower("Wan2.1-14B DiT", 40, 5120, 13824,
            40 * (6 * 5120 ** 2 + 2 * 5120 * 13824), 14.3e9)
# 冻结的文本编码器：T5-XXL 与 umT5-XXL 的编码器结构相同（24 层、4096、门控 FFN 10240）
T5 = Tower("T5-XXL encoder", 24, 4096, 10240,
           gemm_params(24, 4096, 4096, 4096, 10240, True), 4.76e9)
UMT5 = Tower("umT5-XXL encoder", 24, 4096, 10240, T5.p_tok, 5.68e9)
CLIP_L = Tower("CLIP-L text", 12, 768, 3072, gemm_params(12, 768, 768, 768, 3072, False),
               0.123e9)


# ---------- VAE 编码器：逐层数卷积 ----------
def conv(cin, cout, k, pix):
    return 2 * cin * cout * k * pix


def flux_vae_levels(h, w):
    """FLUX 的 2D VAE 编码器：ch 128，ch_mult (1,2,4,4)，每级 2 个 ResNet 块。返回每级的 (名字, FLOPs)。"""
    rows, c_in = [("输入卷积", conv(3, 128, 9, h * w))], 128
    for i, m in enumerate((1, 2, 4, 4)):
        c, f, name = 128 * m, 0, f"第 {i + 1} 级 {h}×{w}，{128 * m} 通道"
        for _ in range(2):
            f += conv(c_in, c, 9, h * w) + conv(c, c, 9, h * w)
            f += conv(c_in, c, 1, h * w) if c_in != c else 0
            c_in = c
        if i < 3:
            h, w = h // 2, w // 2
            f += conv(c, c, 9, h * w)
        rows.append((name, f))
    n = h * w                                    # 中间块：2 个 ResNet + 1 个 attention
    rows.append(("中间块", 4 * conv(512, 512, 9, n) + 8 * 512 * 512 * n + 4 * n * n * 512))
    return rows + [("输出卷积", conv(512, 32, 9, n))]


def wan_vae_levels(h, w, frames):
    """Wan 的因果 3D VAE 编码器：base 96，dim_mult (1,2,4,4)，后两次下采样压时间。"""
    dims = [96, 96, 192, 384, 384]
    t = frames
    rows = [("输入卷积", conv(3, 96, 27, t * h * w))]
    for i, (c_in, c) in enumerate(zip(dims[:-1], dims[1:])):
        f, name = 0, f"第 {i + 1} 级 {t} 帧 {h}×{w}，{c} 通道"
        for _ in range(2):
            f += conv(c_in, c, 27, t * h * w) + conv(c, c, 27, t * h * w)
            f += conv(c_in, c, 1, t * h * w) if c_in != c else 0
            c_in = c
        if i < 3:
            h, w = h // 2, w // 2
            f += conv(c, c, 9, t * h * w)       # 每帧一次 2D 下采样
            if i >= 1:                           # 时间下采样：每 4 帧一块
                t = 1 + (frames - 1) // 4 * (2 if i == 1 else 1)
                f += conv(c, c, 3, t * h * w)
        rows.append((name, f))
    n = h * w                                    # 中间块：逐帧 attention
    rows.append(("中间块", 4 * conv(384, 384, 27, t * n)
                 + t * (8 * 384 * 384 * n + 4 * n * n * 384)))
    return rows + [("输出卷积", conv(384, 32, 27, t * n))]


def flux_vae_enc(h, w):
    return sum(f for _, f in flux_vae_levels(h, w))


def wan_vae_enc(h, w, frames):
    return sum(f for _, f in wan_vae_levels(h, w, frames))


# ---------- 冻结在前 / 在后：一个部件在反向里走几遍 ----------
def passes(trained, upstream_trained):
    """返回 (线性层倍数, attention 核心倍数)，以一次前向为 1。

    训练的部件：前向 + dgrad + wgrad = 3；attention 核心前向 1、反向 2。
    冻结、但前面有训练的部件：梯度要穿过它，前向 + dgrad = 2；attention 仍是 3。
    冻结、前面没有训练的部件：只做前向 = 1，也不必为反向保留激活。
    """
    if trained:
        return 3, 3
    if upstream_trained:
        return 2, 3
    return 1, 1


@dataclass
class Part:
    name: str
    lin: float         # 一次前向的线性项 FLOPs
    attn: float        # 一次前向的 attention 项 FLOPs
    trained: bool
    act: float = 0.0   # 训练或需要 dgrad 时保留的激活字节
    params: float = 0.0
    act_rc: float = 0.0  # 全量重算时保留的激活字节
    mfu: float = 0.4


def chain(parts, recompute=False):
    """parts 按前向顺序排列；返回每个部件的训练 FLOPs。全量重算时，要反向的部件多做一次前向。"""
    out, upstream = [], False
    for p in parts:
        k_lin, k_attn = passes(p.trained, upstream)
        if recompute and (p.trained or upstream):
            k_lin, k_attn = k_lin + 1, k_attn + 1
        out.append((p, k_lin * p.lin + k_attn * p.attn, (k_lin, k_attn)))
        upstream = upstream or p.trained
    return out


# ---------- 四个算例 ----------
def llm_sample(seq=4096):
    lin, attn = LLM.fwd(seq)
    act = LLM.act_bytes(seq) + seq * VOCAB * 6          # logits：bf16 + fp32
    act_rc = LLM.act_bytes(seq, True) + seq * VOCAB * 6
    parts = [Part("语言模型", lin, attn, True, act, LLM.params, act_rc=act_rc)]
    data = {"原始（token id，int32）": seq * 4}
    return f"Qwen3-8B，{seq} token", parts, data


def flux_sample(res=1024, txt=512, jpeg_bpp=2.0):
    """jpeg_bpp：JPEG 每像素约多少 bit，按训练分辨率估（假设，不是实测）。"""
    n_img = (res // 16) ** 2
    lin, attn = FLUX.fwd(n_img + txt)
    t5 = sum(T5.fwd(txt))
    clip = sum(CLIP_L.fwd(77))
    parts = [Part("T5-XXL 编码", t5, 0, False, 0, T5.params),
             Part("CLIP 编码", clip, 0, False, 0, CLIP_L.params),
             Part("VAE 编码", flux_vae_enc(res, res), 0, False, 0, 84e6, mfu=0.2),
             Part("DiT", lin, attn, True, FLUX.act_bytes(n_img + txt), FLUX.params,
                  act_rc=FLUX.act_bytes(n_img + txt, True))]
    data = {"原始（JPEG，估）": res * res * jpeg_bpp / 8,
            "解码裁剪后（fp32 张量）": res * res * 3 * 4,
            "VAE latent（bf16）": (res // 8) ** 2 * 16 * 2,
            "T5 文本嵌入（bf16）": txt * 4096 * 2}
    return f"FLUX.1-dev，{res}² 图，{txt} 个文本 token", parts, data


def wan_sample(h=720, w=1280, frames=81, txt=512, mbps=8.0, fps=16):
    """mbps：视频码率（假设）；Wan 2.1 生成 16 fps，81 帧约 5 秒。"""
    f_lat = (frames - 1) // 4 + 1
    n = (h // 16) * (w // 16) * f_lat
    lin, attn = WAN.fwd(n)
    cross = 4 * WAN.layers * n * txt * WAN.d            # cross-attention 的 QKᵀ 与 PV
    parts = [Part("umT5 编码", sum(UMT5.fwd(txt)), 0, False, 0, UMT5.params),
             Part("VAE 编码", wan_vae_enc(h, w, frames), 0, False, 0, 127e6, mfu=0.2),
             Part("DiT", lin, attn + cross, True, WAN.act_bytes(n), WAN.params,
                  act_rc=WAN.act_bytes(n, True))]
    data = {"原始（视频码流，估）": mbps * 1e6 / 8 * frames / fps,
            "解码后（uint8 RGB）": h * w * 3 * frames,
            "VAE latent（bf16）": (h // 8) * (w // 8) * f_lat * 16 * 2,
            "umT5 文本嵌入（bf16）": txt * 4096 * 2}
    return f"Wan2.1-14B，{h}p {frames} 帧（{n:,} token）", parts, data


def vlm_sample(images=3, res=1024, seq=4096, train=("vit", "merger", "llm"),
               jpeg_bpp=2.0):
    patches = (res // 16) ** 2 * images                 # 每张图 (res/16)² 个 patch
    vit_lin, _ = VIT.fwd(patches)
    vit_attn = VIT.fwd((res // 16) ** 2)[1] * images    # 每张图内部做 attention
    merger = 2 * N_MERGERS * MERGER_P * patches / 4     # 2×2 合并后 1/4 个 token
    lin, attn = LLM.fwd(seq)
    logits = seq * VOCAB * 6
    parts = [Part("ViT", vit_lin, vit_attn, "vit" in train,
                  VIT.act_bytes(patches), VIT.params, act_rc=VIT.act_bytes(patches, True)),
             Part("merger ×4", merger, 0, "merger" in train,
                  0, N_MERGERS * MERGER_P),
             Part("语言模型", lin, attn, "llm" in train, LLM.act_bytes(seq) + logits,
                  LLM.params, act_rc=LLM.act_bytes(seq, True) + logits)]
    data = {"原始（JPEG，估）": res * res * jpeg_bpp / 8 * images,
            "解码后（uint8 RGB）": res * res * 3 * images,
            "pixel_values（fp32 patch）": patches * 1536 * 4,
            "token id（int32）": seq * 4}
    title = f"Qwen3-VL-8B，{images} 张 {res}² 图、{seq} token，训练 {'+'.join(train)}"
    return title, parts, data


# ---------- 打印 ----------
def fmt(x, unit="FLOPs"):
    for k, s in ((1e18, "E"), (1e15, "P"), (1e12, "T"), (1e9, "G")):
        if x >= k:
            return f"{x / k:7.2f} {s}{unit}"
    return f"{x:9.3g} {unit}"


def fbytes(x):
    for k, s in ((2 ** 30, "GiB"), (2 ** 20, "MiB"), (2 ** 10, "KiB")):
        if x >= k:
            return f"{x / k:8.2f} {s}"
    return f"{x:8.0f} B"


def report(title, parts, data, mfu, llm_ref, recompute=False):
    rows = chain(parts, recompute)
    total = sum(f for _, f, _ in rows)
    secs = sum(f / (PEAK * (mfu if p.trained else p.mfu)) for p, f, _ in rows)
    print(f"\n=== {title}" + ("，全量重算" if recompute else ""))
    print("[1] 三段的 FLOPs（以一次前向为 1 的倍数：线性项, attention 项）")
    for p, f, k in rows:
        tag = "训练" if p.trained else "冻结"
        print(f"  {p.name:12s} {tag} ×{k} {fmt(f)}  占 {f / total:6.1%}")
    print(f"  {'合计':12s}          {fmt(total)}  = LLM 样本的 {total / llm_ref:.2f} 倍")
    print("[2] 每样本字节数（数据段）")
    for k, v in data.items():
        print(f"  {k:22s} {fbytes(v)}")
    print("[3] 显存（单样本、不切分）")
    train_p = sum(p.params for p in parts if p.trained)
    frozen_p = sum(p.params for p in parts if not p.trained)
    up, act, act_rc = False, 0.0, 0.0
    for p in parts:
        if p.trained or up:              # 冻结在前的部件不留激活
            act += p.act
            act_rc += p.act_rc
        up = up or p.trained
    print(f"  训练参数 ×16 字节  {fbytes(train_p * 16)}  （bf16 参数与梯度、fp32 主参数与 Adam）")
    print(f"  冻结参数 ×2 字节   {fbytes(frozen_p * 2)}")
    print(f"  激活，不重算       {fbytes(act)}")
    print(f"  激活，全量重算     {fbytes(act_rc)}")
    need = (train_p * 16 + frozen_p * 2 + act) / HBM
    print(f"  不切分、不重算时要 {need:.1f} 张 80 GB 卡的显存")
    print(f"[4] 秒（主干 MFU {mfu}）")
    print(f"  一个样本 {secs:8.2f} s，每卡每秒要供给 {1 / secs:6.2f} 个样本")
    for k, v in data.items():
        print(f"  数据段读入 {k:22s} {fbytes(v / secs)}/s")
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", choices=["all", "llm", "flux", "wan", "vlm"])
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--images", type=int, default=3)
    ap.add_argument("--train", default="vit,merger,llm",
                    help="VLM 训练哪些部件，例如 merger 或 merger,llm")
    ap.add_argument("--mfu", type=float, default=0.4)
    ap.add_argument("--recompute", action="store_true", help="按全量激活重算记 FLOPs 与时间")
    ap.add_argument("--vae", action="store_true", help="只打印两个 VAE 编码器逐级的 FLOPs")
    a = ap.parse_args()

    if a.vae:
        for title, rows in ((f"FLUX VAE 编码器，{a.res}²", flux_vae_levels(a.res, a.res)),
                            (f"Wan 3D VAE 编码器，720p {a.frames} 帧",
                             wan_vae_levels(720, 1280, a.frames))):
            print(f"\n=== {title}")
            for name, f in rows:
                print(f"  {name}  {fmt(f)}")
            print(f"  合计  {fmt(sum(f for _, f in rows))}")
        return

    llm_ref = sum(f for _, f, _ in chain(llm_sample()[1]))
    jobs = {"llm": lambda: llm_sample(),
            "flux": lambda: flux_sample(res=a.res),
            "wan": lambda: wan_sample(frames=a.frames),
            "vlm": lambda: vlm_sample(images=a.images, res=a.res,
                                      train=tuple(a.train.split(",")))}
    for name in (jobs if a.model == "all" else [a.model]):
        report(*jobs[name](), a.mfu, llm_ref, a.recompute)


if __name__ == "__main__":
    main()
