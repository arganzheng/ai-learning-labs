// stable ABI 写法：只经过 C 接口
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

using torch::stable::Tensor;

static Tensor scale(Tensor x, double alpha) {
  Tensor out = torch::stable::empty_like(x);
  const float* in = static_cast<const float*>(x.data_ptr());
  float* o = static_cast<float*>(out.data_ptr());
  for (int64_t i = 0; i < x.numel(); ++i) o[i] = in[i] * static_cast<float>(alpha);
  return out;
}

STABLE_TORCH_LIBRARY(stable, m) { m.def("scale(Tensor x, float alpha) -> Tensor"); }
STABLE_TORCH_LIBRARY_IMPL(stable, CPU, m) { m.impl("scale", TORCH_BOX(&scale)); }
