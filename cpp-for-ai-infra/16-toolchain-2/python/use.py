import sys
import torch
torch.ops.load_library(sys.argv[1])
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(torch.ops.myops.scale(x, 10.0))
