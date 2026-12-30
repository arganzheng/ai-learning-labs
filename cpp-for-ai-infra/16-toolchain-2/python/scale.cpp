// scale.cpp：用 -g 编的一个小扩展，断点能看到源码和变量
#include <torch/library.h>
#include <ATen/ATen.h>

at::Tensor scale(const at::Tensor& self, double factor) {
  at::IntArrayRef sizes = self.sizes();
  c10::DispatchKeySet keys = self.key_set();
  TORCH_CHECK(self.dim() > 0, "scale: need at least one dimension, got ", sizes);
  (void)keys;
  return self * factor;
}

TORCH_LIBRARY(myops, m) { m.def("scale", &scale); }
