"""examples/demo.py：从 Python 调 mini-c10"""
import _minic10 as mc

a = mc.tensor([1, 2, 3])
b = mc.tensor([10, 20, 30])
c = mc.add(a, b)
print("1. add:", c.tolist(), "shape:", c.shape)
print("   mul:", mc.mul(a, b).tolist())

d = c                       # Python 里多一个名字，C++ 的计数不变
print("2. use_count:", c.use_count(), "same object:", c is d)

try:
    mc.add(a, mc.tensor([1, 2]))
except RuntimeError as e:   # C++ 异常变成 Python 异常
    print("3. RuntimeError:", str(e).splitlines()[0])
try:
    mc.add(a, "text")
except TypeError as e:
    print("   TypeError:", str(e).splitlines()[0])

with mc.no_grad():
    print("4. inside no_grad:", mc.is_grad_enabled())
print("   after:", mc.is_grad_enabled())
