"""RMSNorm 的第三种写法：
(c) torch.library.custom_op 定义算子，register_autograd 登记反向。
算子多返回一个 r（每行的 1/sqrt(mean(x²)+eps)），因为 setup_context 只看得到输入和输出。
用 gradcheck 验证公式，用 opcheck 验证登记，再列出节点保存的张量。

依赖：torch 2.4 及以上（torch.library.custom_op 从 2.4 起才有；CPU 即可）+ 标准库；
      同目录的 rmsnorm_backward.py（用它的 report）。
版本要求：PyTorch >= 2.4。低于 2.4 时脚本打印一句提示后退出（退出码 1），不抛调用栈。
      x86_64 macOS 上能装的最后一个版本是 2.2.2，所以在 Intel Mac 上跑不了；
      文章里这个脚本的输出来自 Linux、PyTorch 2.14.0（CPU），其余脚本的输出来自 2.2.2。
运行：python rmsnorm_custom_op.py
      python rmsnorm_custom_op.py --compile   只跑 torch.compile 的验证（需要 C++ 编译器）

对应文章：《算子开发（11）：带反向的算子》第五、八章。
"""

import sys

import torch

# torch.library.custom_op 是装饰器，模块加载时就会用到，所以版本检查放在所有定义之前。
if not hasattr(torch.library, "custom_op"):
    sys.exit(
        f"rmsnorm_custom_op.py 需要 PyTorch 2.4 及以上（torch.library.custom_op 从 2.4 起才有），"
        f"当前是 {torch.__version__}，未运行。"
    )

from torch import Tensor

from rmsnorm_backward import report


@torch.library.custom_op("lab::rms_norm", mutates_args=())
def rms_norm_op(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * r * weight, r


@rms_norm_op.register_fake
def _(x, weight, eps):
    return torch.empty_like(x), x.new_empty(*x.shape[:-1], 1)


def setup_context(ctx, inputs, output):
    x, weight, eps = inputs
    y, r = output
    ctx.mark_non_differentiable(r)
    ctx.save_for_backward(x, weight, r)


def backward(ctx, grad_y, grad_r):
    x, weight, r = ctx.saved_tensors
    n = x.shape[-1]
    dx = dw = None
    if ctx.needs_input_grad[0]:
        gw = grad_y * weight
        s = (gw * x).sum(-1, keepdim=True)
        dx = gw * r - x * (r.pow(3) * s / n)
    if ctx.needs_input_grad[1]:
        dw = (grad_y * x * r).reshape(-1, n).sum(0)
    return dx, dw, None


rms_norm_op.register_autograd(backward, setup_context=setup_context)


def rms_norm(x, weight, eps=1e-5):
    """模型代码调用的入口：只把 y 交出去，r 留给反向。"""
    y, _ = rms_norm_op(x, weight, eps)
    return y


def main():
    eps = 1e-5

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([1.0, 0.5, 1.7, 1.0], dtype=torch.float64, requires_grad=True)
    g = torch.tensor([[1.0, 0.0, -1.0, 2.0]], dtype=torch.float64)
    y = rms_norm(x, w, eps)
    y.backward(g)
    print("(c) custom_op 版")
    print("  x.grad ", [round(v, 6) for v in x.grad.flatten().tolist()])
    print("  w.grad ", [round(v, 6) for v in w.grad.tolist()])

    torch.manual_seed(0)
    xs = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    ws = torch.randn(4, dtype=torch.float64, requires_grad=True)
    print("gradcheck (c)：", torch.autograd.gradcheck(lambda a, b: rms_norm(a, b, eps), (xs, ws)))

    xf = torch.randn(8, 16, requires_grad=True)
    wf = torch.randn(16, requires_grad=True)
    results = torch.library.opcheck(rms_norm_op, (xf, wf, eps), raise_exception=False)
    for name, status in results.items():
        print(f"opcheck {name}: {status}")

    report("(c) custom_op 版", rms_norm(xf, wf, eps))


def compile_check():
    """custom_op 进 torch.compile：前向、反向和 eager 比，数图中断。"""
    eps = 1e-5
    torch.manual_seed(0)
    x0, w0, g0 = torch.randn(8, 16), torch.randn(16), torch.randn(8, 16)

    xe, we = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    ye = rms_norm(xe, we, eps)
    ye.backward(g0)

    compiled = torch.compile(rms_norm, fullgraph=True)
    xc, wc = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    yc = compiled(xc, wc, eps)
    yc.backward(g0)

    exp = torch._dynamo.explain(rms_norm)(
        x0.clone().requires_grad_(True), w0.clone().requires_grad_(True), eps
    )
    print(f"graph_count       : {exp.graph_count}")
    print(f"graph_break_count : {exp.graph_break_count}")
    print(f"graph_ops         : {[[str(n.target) for n in g.graph.nodes if n.op == 'call_function'] for g in exp.graphs]}")
    print(f"y      max diff   : {(yc - ye).abs().max().item():.3e}")
    print(f"x.grad max diff   : {(xc.grad - xe.grad).abs().max().item():.3e}")
    print(f"w.grad max diff   : {(wc.grad - we.grad).abs().max().item():.3e}")


if __name__ == "__main__":
    if "--compile" in sys.argv:
        compile_check()
    else:
        main()
