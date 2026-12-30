import torch
import tensors


def show(step, t):
    cpp, python = tensors.counts(t)
    print(f"{step:32} C++ = {cpp}  Python = {python - BASE}")


# 调用 counts 时，参数和局部变量 t 也各占一个 Python 计数，先量出来减掉
probe = torch.ones(3)
BASE = 0


def raw(t):
    return tensors.counts(t)[1]


BASE = raw(probe) - 1

t = torch.ones(3)
t.my_tag = "hello"
address = id(t)
show("t = torch.ones(3)", t)
tensors.keep(t)
show("keep(t)", t)
del t                                  # Python 这边没有名字了，对象还在
print("{:32} C++ = {}  Python = {}".format("del t", *tensors.kept_counts()))
u = tensors.get()
show("u = get()", u)
print("same object:", id(u) == address, " my_tag:", u.my_tag)
tensors.clear()
show("clear()", u)

y = torch.ops.myops.scale(u, 2.0)
show("after the call: input", u)
show("after the call: output", y)
try:
    torch.ops.myops.scale("text", 2.0)
except RuntimeError as e:
    print("RuntimeError:", str(e).splitlines()[0])
