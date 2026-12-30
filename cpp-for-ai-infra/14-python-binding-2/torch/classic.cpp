// 经典写法：直接用 at::Tensor
#include <ATen/ATen.h>
#include <torch/library.h>

static at::Tensor scale(const at::Tensor& x, double alpha) { return x * alpha; }

TORCH_LIBRARY(classic, m) { m.def("scale(Tensor x, float alpha) -> Tensor", &scale); }
