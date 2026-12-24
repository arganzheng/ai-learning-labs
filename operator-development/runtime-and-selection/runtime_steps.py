"""一次 RMSNorm 调用选到谁：装表、逐个询问、编译期只选一次、CUDA Graph 补齐档位、数值比对、profiler。

依赖：torch（CPU 即可）+ 标准库；在 PyTorch 2.2.2 上跑过。
运行：python runtime_steps.py
规则照 vLLM v0.35.0 的 KernelConfig.set_platform_defaults、IrOp._filter_priority_impls、
VllmConfig._set_cudagraph_sizes 写成最小版本，不 import vLLM；vllm_c 在这里只是一个名字，不启动 CUDA kernel。

对应文章：《算子开发（14）：算子的运行与排障》第二、三、四、七、八、九章的图。
"""
import bisect
import hashlib

import torch

# 每个实现：在哪种 GPU 上能用；接不接这组参数（None 表示什么都接）
IMPLS = {
    "native": (lambda cap: True, None),
    "vllm_c": (lambda cap: cap is not None, lambda a: a["variance_size"] is None and a["weight"] in (None, a["x"])),
    "oink": (lambda cap: cap is not None and cap >= 10.0, lambda a: a["variance_size"] is None),
}


def merge(user, default):
    """部署者写的在前，平台默认里没出现过的追加在后。"""
    return user + [p for p in default if p not in user]


def install(table, cap):
    """去掉这块卡不能用的；放进第一个什么参数都接的就截断；一直没有就补 native。"""
    out = []
    for p in table:
        usable, accepts = IMPLS[p]
        if not usable(cap):
            continue
        out.append(p)
        if accepts is None:
            return out
    return out + ["native"]


def choose(table, args):
    for p in table:
        accepts = IMPLS[p][1]
        if accepts is None or accepts(args):
            return p


def capture_sizes(limit):
    return [s for s in (1, 2, 4) if s <= limit] + list(range(8, min(limit + 1, 256), 8)) + list(range(256, limit + 1, 16))


def rms_native(x, w, eps=1e-5):
    d = x.dtype
    x = x.to(torch.float32)
    v = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(v + eps)
    return (x.to(w.dtype) * w).to(d)


def rms_one_round(x, w, eps=1e-5):
    """全程 float32、最后才转 bf16 一次：手写 kernel 的舍入次序。"""
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


if __name__ == "__main__":
    print("== 1. 装表 ==")
    for name, user, default, cap in (
        ("H100，不开编译", [], ["vllm_c", "native"], 9.0),
        ("H100，开编译", [], ["native"], 9.0),
        ("H100，写了 oink", ["oink"], ["vllm_c", "native"], 9.0),
        ("H100，写了 oink,native", ["oink", "native"], ["vllm_c", "native"], 9.0),
        ("B200，写了 oink", ["oink"], ["vllm_c", "native"], 10.0),
    ):
        m = merge(user, default)
        print(f"{name}：合并 {m} → 装好 {install(m, cap)}")

    print("== 2. 三次调用各选到谁 ==")
    table = install(["vllm_c", "native"], 9.0)
    for a in (dict(x="bf16", weight="bf16", variance_size=None), dict(x="bf16", weight="fp32", variance_size=None),
              dict(x="bf16", weight="bf16", variance_size=4)):
        print(a, "→", choose(table, a))

    print("== 3. 一共选几次（Llama 32 层，每步 65 次 RMSNorm，生成 100 个 token）==")
    print("不开编译：", 65 * 100, " 开编译：编译时每个节点一次，运行时 0")

    print("== 4. 缓存目录名 ==")
    def key(table, src): return hashlib.sha256(repr((table, hashlib.sha256(src.encode()).hexdigest())).encode()).hexdigest()[:10]
    print("原来", key(["native"], "v1"), " 改了表", key(["vllm_c", "native"], "v1"), " 改了一行注释", key(["native"], "v1 # 注释"))

    print("== 5. 补齐到档位（上限 512）==")
    sizes = capture_sizes(512)
    print("档位个数", len(sizes))
    for n in (3, 50, 64, 300, 600):
        i = bisect.bisect_left(sizes, n)
        print(n, "→", sizes[i] if i < len(sizes) else "超过上限，不用 CUDA Graph")

    print("== 6. 两种实现的输出差多少（bf16）==")
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.bfloat16)
    w = torch.tensor([1.5, 0.5, 1.7, 1.0], dtype=torch.bfloat16)
    a, b = rms_native(x, w), rms_one_round(x, w)
    print("native      ", a.tolist())
    print("只舍入一次  ", b.tolist())
    tol = 1e-3 + 1.6e-2 * a.float().abs()
    print("差          ", (b.float() - a.float()).tolist())
    print("允许        ", [round(t, 4) for t in tol[0].tolist()])
    wrong = rms_native(x, torch.ones(4, dtype=torch.bfloat16))
    print("忘了乘权重  ", wrong.tolist(), "在容忍度内：", ((wrong.float() - a.float()).abs() <= tol).tolist())

    print("== 7. profiler 里看到什么 ==")
    from torch.profiler import ProfilerActivity, profile
    big = torch.randn(4, 4096, dtype=torch.bfloat16); bw = torch.ones(4096, dtype=torch.bfloat16)
    rms_native(big, bw)
    with profile(activities=[ProfilerActivity.CPU]) as p:
        rms_native(big, bw)
    top = [e for e in p.events() if e.cpu_parent is None]
    print([e.name for e in sorted(top, key=lambda e: e.time_range.start)])
