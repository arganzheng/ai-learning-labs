import sys
import torch

name = sys.argv[1]
try:
    torch.ops.load_library(f"build/{name}.so")
    y = getattr(torch.ops, name).scale(torch.tensor([1.0, 2.0]), 3.0)
    print(f"torch {torch.__version__.split('+')[0]}: {name} -> {y.tolist()}")
except OSError as e:
    print(f"torch {torch.__version__.split('+')[0]}: {name} -> OSError: {str(e).split('/')[-1]}")
