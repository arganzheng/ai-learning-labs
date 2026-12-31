"""把一个选择点（低比特线性层的 mixed precision 表）按「契约 + 选择协议 + 树外登记」改完，前后对照。

依赖：torch（CPU 即可）+ 标准库。运行：python one_point_refactor.py
候选的名字、先后和条件照 vLLM v0.35.0 的 CUDA 表简化：七个候选留四个，条件只留形状和激活类型。
在 Python 3.12.16、PyTorch 2.2.2 上跑过。不 import vLLM，不启动 CUDA kernel；「算得对不对」用 CPU 上的小矩阵比。
"""
import platform
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

GROUP = 128                       # 每 128 个权重共用一个 scale


@dataclass(frozen=True)
class Layer:
    name: str
    k: int                        # 输入维
    n: int                        # 输出维
    act: str = "bf16"


LAYERS = [
    Layer("A.qkv_proj", 4096, 6144),   # Llama 3 8B 的 qkv_proj
    Layer("B", 4096, 6080),            # 示意：输出维不是 128 的倍数
    Layer("C", 4160, 6144),            # 示意：输入维不是 group size 的倍数
]


# ---------- 四个候选共用的条件与计算（改造前后不变） ----------
def cutlass_can(c):
    return "" if c.act == "fp8" else "只接 FP8 激活"


def machete_can(c):
    if c.k % 64:
        return f"输入维 {c.k} 不是 64 的倍数"
    return "" if c.n % 128 == 0 else f"输出维 {c.n} 不是 128 的倍数"


def group_can(c):
    return "" if c.k % GROUP == 0 else f"输入维 {c.k} 不是 {GROUP} 的倍数"


def reference(x, q, scale):
    """参考语义：每个权重乘自己那一组的 scale，再做矩阵乘。q 是 [n, k] 的 4 bit 整数，scale 是 [n, k/128]。"""
    return x @ (q * scale.repeat_interleave(GROUP, dim=1)).T


def by_group(x, q, scale):
    """一组一组算，再把各组的结果相加：和参考的累加顺序不同。"""
    out = torch.zeros(x.shape[0], q.shape[0])
    for g in range(scale.shape[1]):
        s = slice(g * GROUP, (g + 1) * GROUP)
        out += (x[:, s] @ q[:, s].T) * scale[:, g]
    return out


def first_scale_only(x, q, scale):
    """有错的插件实现：每一行只用了第一组的 scale。不报错，形状也对。"""
    return (x @ q.T) * scale[:, 0]


# ---------- 改造前：照 choose_mp_linear_kernel 与 register_linear_kernel 的写法 ----------
@dataclass
class OldKernel:
    name: str
    can: Callable
    run: Callable


def old_table():
    return [OldKernel("CutlassW4A8", cutlass_can, by_group), OldKernel("Machete", machete_can, by_group),
            OldKernel("Marlin", group_can, by_group), OldKernel("TritonW4A16", group_can, by_group)]


def old_choose(table, layer, disabled=()):
    failure_reasons = []
    for k in table:
        if k.name in disabled:
            failure_reasons.append(f"{k.name} 被环境变量禁用")
            continue
        why = k.can(layer)
        if not why:
            return k                       # 选中就返回，failure_reasons 随函数一起消失
        failure_reasons.append(f"{k.name} {why}")
    raise ValueError("；".join(failure_reasons))


# ---------- 改造后 ----------
@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str = ""


@dataclass
class Candidate:
    name: str
    supports: Callable                     # Layer -> Verdict
    run: Callable


@dataclass
class Contract:
    reference: Callable
    judge: Callable                        # （输出，参考输出）-> 误差
    limit: float


@dataclass
class SelectionRecord:
    point: str
    subject: str
    chosen: str
    rejected: list = field(default_factory=list)
    overridden_by: str = ""


class SelectionPoint:
    def __init__(self, name, contract):
        self.name, self.contract, self.candidates = name, contract, []

    def register(self, cand, before=None):
        names = [c.name for c in self.candidates]
        self._check([before] if before else [])
        self.candidates.insert(names.index(before) if before else len(names), cand)

    def _check(self, names):
        known = [c.name for c in self.candidates]
        for n in names:
            if n not in known:
                raise ValueError(f"{self.name} 没有叫 {n} 的候选，已登记的有 {known}")

    def _walk(self, layer, order, disabled):
        by_name = {c.name: c for c in self.candidates}
        rejected = []
        for n in [*order, *(n for n in by_name if n not in order)]:
            v = Verdict(False, "被部署者禁用") if n in disabled else by_name[n].supports(layer)
            if v.ok:
                return n, rejected
            rejected.append((n, v.reason))
        return None, rejected

    def select(self, layer, order=(), disabled=()):
        """order：排到最前面的候选，没写到的按默认顺序接在后面；disabled：禁用名单。"""
        self._check([*order, *disabled])
        chosen, rejected = self._walk(layer, order, disabled)
        if chosen is None:
            raise ValueError(f"{self.name} / {layer.name}：" + "；".join(f"{n} {w}" for n, w in rejected))
        default, _ = self._walk(layer, (), ())
        changed = f"order={list(order)} disabled={list(disabled)}" if chosen != default else ""
        return SelectionRecord(self.name, layer.name, chosen, rejected, changed)

    def verify(self, k=512, n=128, batch=4):
        """每个登记的候选都和同一份参考比。新登记的不用改这里。"""
        g = torch.Generator().manual_seed(0)
        q = torch.randint(-8, 8, (n, k), generator=g).float()
        scale = torch.rand(n, k // GROUP, generator=g) * 0.01 + 0.001
        x = torch.randn(batch, k, generator=g)
        want = self.contract.reference(x, q, scale)
        for c in self.candidates:
            err = self.contract.judge(c.run(x, q, scale), want)
            yield c.name, err, err < self.contract.limit


def relative_mean_error(out, want):
    return ((out - want).abs().mean() / want.abs().mean()).item()


def says(can):
    """候选原来的条件照用，只把返回值换成 Verdict。"""
    return lambda layer: Verdict(not can(layer), can(layer))


def new_point():
    p = SelectionPoint("linear/mixed_precision", Contract(reference, relative_mean_error, 0.04))
    for name, can in [("CutlassW4A8", cutlass_can), ("Machete", machete_can),
                      ("Marlin", group_can), ("TritonW4A16", group_can)]:
        p.register(Candidate(name, says(can), by_group))
    return p


def attempt(f):
    try:
        return f()
    except ValueError as e:
        return f"ValueError: {e}"


if __name__ == "__main__":
    print(f"环境：Python {platform.python_version()}，PyTorch {torch.__version__}，CPU")
    A, B, C = LAYERS
    table, point = old_table(), new_point()

    print("== 1. 选了谁，为什么 ==")
    for layer in LAYERS:
        print("前", layer.name, "→", old_choose(table, layer).name)
    for layer in LAYERS:
        r = point.select(layer)
        print("后", r.subject, "→", r.chosen, r.rejected)

    print("== 2. 想让 Marlin 排在 Machete 前面，Machete 留作后备 ==")
    for layer in (A, C):
        print("前", layer.name, "→", attempt(lambda: old_choose(table, layer, disabled=["Machete"]).name))
    for layer in (A, C):
        r = point.select(layer, order=["Marlin"])
        print("后", r.subject, "→", r.chosen, r.rejected, r.overridden_by or "（没有改变结果）")

    print("== 3. 名字拼错：Machette ==")
    print("前", A.name, "→", old_choose(table, A, disabled=["Machette"]).name)
    print("后", attempt(lambda: point.select(A, disabled=["Machette"])))

    print("== 4. 插件登记一个 W4A16 kernel ==")
    table.append(OldKernel("Acme", group_can, first_scale_only))
    point.register(Candidate("Acme", says(group_can), first_scale_only), before="Marlin")
    print("前", [(layer.name, old_choose(table, layer).name) for layer in LAYERS])
    print("后", [(layer.name, point.select(layer).chosen) for layer in LAYERS])

    print("== 5. 契约：登记的候选逐个和参考比，相对平均误差要小于 0.04 ==")
    for name, err, ok in point.verify():
        print(f"{name:12s} {err:.1e} {'通过' if ok else '不通过'}")
