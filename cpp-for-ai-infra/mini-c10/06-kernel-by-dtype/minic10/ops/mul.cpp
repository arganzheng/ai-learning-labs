// minic10/ops/mul.cpp
#include <stdexcept>
#include "minic10/core/Dispatch.h"
#include "minic10/ops/ops.h"

namespace minic10 {

Tensor mul(const Tensor& a, const Tensor& b) {
  if (!(a.sizes() == b.sizes()) || a.dtype() != b.dtype()) {
    throw std::runtime_error("mul: shape or dtype mismatch");
  }
  Tensor out = empty(a.sizes(), a.dtype());
  // 花括号里的代码会编译两份：scalar_t 是 float 的一份，是 double 的一份
  MINI_DISPATCH_FLOATING_TYPES(a.dtype(), "mul", [&] {
    const scalar_t* pa = a.data_ptr<scalar_t>();
    const scalar_t* pb = b.data_ptr<scalar_t>();
    scalar_t* po = out.data_ptr<scalar_t>();
    for (int64_t i = 0; i < a.numel(); ++i) po[i] = pa[i] * pb[i];
  });
  return out;
}

}  // namespace minic10
