"""把自己写的 RMSNorm 换进一个两层的小模型：参数不变，前向、梯度、重计算都和换之前对得上。

换进去的有两种，用 --impl 选：
  fn     ：rmsnorm_backward.py 的 RMSNormFn（autograd.Function），只要 PyTorch，CPU 上就能跑；
  triton ：triton_rmsnorm_fwd_bwd.py 的 Triton 算子，要 torch>=2.4、triton>=3.8。

运行：
  python swap_into_layer.py                 # 默认 fn
  python swap_into_layer.py --impl triton   # 有 NVIDIA GPU
  TRITON_INTERPRET=1 python swap_into_layer.py --impl triton   # 没有 GPU
  随机数固定了种子 0，重跑输出不变。

对应文章：《算子开发（11）：带反向的算子》第十章。
"""

import argparse
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from rmsnorm_backward import RMSNormFn, rms_norm_primitives

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class RMSNorm(nn.Module):
    """换之前用的归一化：PyTorch 自带运算拼的，反向靠自动求导。"""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return rms_norm_primitives(x, self.weight, self.eps)


class MyRMSNorm(RMSNorm):
    """参数、名字、初始化都沿用父类，只换 forward。"""

    kernel = staticmethod(RMSNormFn.apply)

    def forward(self, x):
        return self.kernel(x, self.weight, self.eps)


def swap_rmsnorm(model):
    """把每个 RMSNorm 换成 MyRMSNorm，沿用原来那个 weight；返回换掉的名字。"""
    swapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if type(child) is RMSNorm:
                new = MyRMSNorm(child.weight.numel(), child.eps)
                new.weight = child.weight
                setattr(module, child_name, new)
                swapped.append(f"{name}.{child_name}".lstrip("."))
    return swapped


class Block(nn.Module):
    """一个解码层：归一化 → attention → 残差，归一化 → SwiGLU → 残差。"""

    def __init__(self, dim):
        super().__init__()
        self.attention_norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = RMSNorm(dim)
        self.w13 = nn.Linear(dim, 4 * dim, bias=False)
        self.w2 = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, x):
        q, k, v = self.qkv(self.attention_norm(x)).chunk(3, -1)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True))
        gate, up = self.w13(self.ffn_norm(x)).chunk(2, -1)
        return x + self.w2(F.silu(gate) * up)


class TinyModel(nn.Module):
    def __init__(self, vocab=32, dim=16, layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList(Block(dim) for _ in range(layers))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids, remat=False):
        x = self.emb(ids)
        for layer in self.layers:
            x = checkpoint(layer, x, use_reentrant=False) if remat else layer(x)
        return self.head(self.norm(x))


def run(model, ids, target, remat=False):
    """一次前向加反向，返回 logits、各参数的梯度、为反向保存的字节数。"""
    seen = {}

    def pack(t):
        seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    model.zero_grad(set_to_none=True)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        logits = model(ids, remat)
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    return logits.detach(), grads, sum(seen.values())


def max_diff(a, b):
    return max((a[n] - b[n]).abs().max().item() for n in a)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=("fn", "triton"), default="fn")
    if parser.parse_args().impl == "triton":
        from triton_rmsnorm_fwd_bwd import rms_norm_triton

        MyRMSNorm.kernel = staticmethod(rms_norm_triton)

    torch.manual_seed(0)
    before = TinyModel().to(DEVICE)
    after = copy.deepcopy(before)
    print("换掉的模块：", swap_rmsnorm(after))
    print("参数名不变：", list(before.state_dict()) == list(after.state_dict()))

    h = torch.randn(2, 5, 16, device=DEVICE, requires_grad=True)
    print("换之前的节点：", type(before.norm(h).grad_fn).__name__)
    print("换之后的节点：", type(after.norm(h).grad_fn).__name__)

    ids = torch.randint(0, 32, (2, 5), device=DEVICE)
    target = torch.randint(0, 32, (2, 5), device=DEVICE)
    y0, g0, b0 = run(before, ids, target)
    y1, g1, b1 = run(after, ids, target)
    _, g2, _ = run(after, ids, target, remat=True)
    print(f"logits 最大差：{(y0 - y1).abs().max().item():.1e}")
    print(f"{len(g0)} 个参数的梯度最大差：{max_diff(g0, g1):.1e}")
    print(f"开、关重计算，梯度逐位相同：{all(torch.equal(g1[n], g2[n]) for n in g1)}")
    print(f"为反向保存：换之前 {b0} B，换之后 {b1} B")

    opts = [torch.optim.AdamW(m.parameters(), lr=1e-2) for m in (before, after)]
    for step in range(5):
        losses = []
        for m, opt in zip((before, after), opts):
            loss = F.cross_entropy(m(ids).flatten(0, 1), target.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"第 {step + 1} 步损失：换之前 {losses[0]:.6f}  换之后 {losses[1]:.6f}")


if __name__ == "__main__":
    main()
