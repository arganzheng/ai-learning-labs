"""一个最小的选择层：有序候选、候选自己说能不能做、留下理由、兜底、计数。

依赖：torch（CPU 即可）+ 标准库；在 PyTorch 2.2.2 上跑过。
运行：python selection_layer.py
候选的名字和条件照 vLLM v0.35.0 的 W4A16 候选表写成最小版本，不 import vLLM，不启动 CUDA kernel。

对应文章：《算子开发（15）：多实现的选择与回退》第二、三、五、六章。
"""
from collections import Counter
from dataclasses import dataclass, field

import torch


@dataclass
class Config:
    k: int                 # 输入维
    n: int                 # 输出维
    act: str = "bf16"      # 激活的类型
    group: int = 128       # 多少个权重共用一个 scale


@dataclass
class Kernel:
    name: str
    min_cap: int                       # 最低的 GPU 版本号
    can: object                        # 配置 -> 不能做的理由；空字符串表示能做
    slow: bool = False                 # 是不是兜底


TABLE = [
    Kernel("CutlassW4A8", 90, lambda c: "" if c.act == "fp8" else "只接 FP8 激活"),
    Kernel("Machete", 90, lambda c: "" if c.k % 64 == 0 and c.n % 128 == 0 else "输入维要是 64 的倍数、输出维要是 128 的倍数"),
    Kernel("Marlin", 75, lambda c: "" if c.k % c.group == 0 else "输入维要是 group size 的倍数"),
]
ONLY = {"CutlassW4A8": 90, "Machete": 90}   # 只在这个版本上能用


@dataclass
class Choice:
    name: str
    skipped: list = field(default_factory=list)
    warn: str = ""


def choose(table, cap, cfg, want=None, disabled=()):
    """构造层时调一次。want：部署者点名要的；disabled：部署者禁掉的。"""
    skipped = []
    for k in table:
        if want and k.name != want:
            continue
        if k.name in disabled:
            why = "被部署者禁用"
        elif cap < k.min_cap or ONLY.get(k.name, cap) != cap:
            why = f"不支持这种 GPU（{cap}）"
        else:
            why = k.can(cfg)
        if why:
            skipped.append((k.name, why))
            continue
        warn = f"退到慢的兜底 {k.name}，前面的：{skipped}" if k.slow else ""
        return Choice(k.name, skipped, warn)
    raise ValueError("没有能用的实现：" + "；".join(f"{n}：{w}" for n, w in skipped))


class PerCall:
    """每次调用才选：不打日志，只计数。两个实现读同一份权重。"""

    def __init__(self, align=128):
        self.align, self.count = align, Counter()

    def __call__(self, m):
        name = "deepgemm" if m >= self.align else "triton"
        self.count[name] += 1
        return name


def pack_int8(row):
    """4 bit 权重 +8 后两个一组装进一个字节，低位在前。"""
    u = [v + 8 for v in row]
    return torch.tensor([u[i] | (u[i + 1] << 4) for i in range(0, len(u), 2)], dtype=torch.uint8)


def read_int8(b):
    return [x for v in b.tolist() for x in ((v & 15) - 8, (v >> 4) - 8)]


def read_int32(b):
    word = b.view(torch.int32)
    return [((w >> s) & 15) - 8 for w in word.tolist() for s in range(0, 32, 4)]


if __name__ == "__main__":
    qkv = Config(4096, 6144)
    print("== 1. 同一层，两种 GPU ==")
    for cap in (90, 100):
        c = choose(TABLE, cap, qkv)
        print(cap, "→", c.name, "；跳过：", c.skipped)

    print("== 2. 全都不能做 ==")
    try:
        choose(TABLE, 90, Config(4000, 6144))
    except ValueError as e:
        print("ValueError:", e)

    print("== 3. 部署者点名要的做不了：报错，不换别的 ==")
    try:
        choose(TABLE, 100, qkv, want="Machete")
    except ValueError as e:
        print("ValueError:", e)

    print("== 4. 表尾加一个慢的兜底 ==")
    table = TABLE + [Kernel("Dequant", 0, lambda c: "", slow=True)]
    c = choose(table, 90, Config(4000, 6144))
    print(c.name, "；warning：", c.warn)

    print("== 5. 每次调用才选：只计数 ==")
    f = PerCall()
    print([(m, f(m)) for m in (64, 300, 40, 4096)], dict(f.count))

    print("== 6. 布局：两种读法、同一份字节 ==")
    row = [3, -1, 2, 0, -4, 5, 1, -2]
    b = pack_int8(row)
    print("权重", row, " 字节", [hex(v) for v in b.tolist()], " 当成一个 int32", hex(b.view(torch.int32).item() & 0xFFFFFFFF))
    print("按字节读", read_int8(b), " 按 int32 读", read_int32(b))

    print("== 7. 布局不兼容：按另一种排法存，用这种读法读 ==")
    w = torch.tensor([[3, -1, 2, 0], [-4, 5, 1, -2]])
    a, t = w.flatten().tolist(), w.t().flatten().tolist()
    x = torch.tensor([1.0, 2, 3, 4])
    print("按行存", a, " 按列存", t)
    print("读对", (w.float() @ x).tolist(), " 读错", (torch.tensor(t).view(2, 4).float() @ x).tolist())

    print("== 8. 兜底要多读写多少（qkv_proj，一次）==")
    n = 4096 * 6144
    native = n / 2 + n / 128 * 2
    dequant = native + 2 * n * 2
    print(f"原生 {native/1e6:.2f} MB  解量化再乘 {dequant/1e6:.2f} MB  {dequant/native:.1f} 倍  "
          f"{native/3.35e12*1e6:.1f} µs 对 {dequant/3.35e12*1e6:.1f} µs")
