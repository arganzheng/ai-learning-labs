// minic10/ops/add.cpp
#include <stdexcept>
#include "minic10/core/Dispatch.h"
#include "minic10/dispatch/Dispatcher.h"
#include "minic10/ops/ops.h"

namespace minic10 {
namespace {

void check_inputs(const Tensor& a, const Tensor& b) {
  if (!(a.sizes() == b.sizes()) || a.dtype() != b.dtype()) {
    throw std::runtime_error("add: shape or dtype mismatch");
  }
}

Tensor add_cpu(const Tensor& a, const Tensor& b) {
  check_inputs(a, b);
  Tensor out = empty(a.sizes(), a.dtype());
  MINI_DISPATCH_FLOATING_TYPES(a.dtype(), "add", [&] {
    const scalar_t* pa = a.data_ptr<scalar_t>();
    const scalar_t* pb = b.data_ptr<scalar_t>();
    scalar_t* po = out.data_ptr<scalar_t>();
    for (int64_t i = 0; i < a.numel(); ++i) po[i] = pa[i] + pb[i];
  });
  return out;
}

// Meta kernel：只算形状，不碰数据
Tensor add_meta(const Tensor& a, const Tensor& b) {
  check_inputs(a, b);
  return empty_meta(a.sizes(), a.dtype());
}

}  // namespace

void register_add() {
  Dispatcher& d = Dispatcher::singleton();
  d.registerImpl("add", DispatchKey::CPU, KernelFunction::make(&add_cpu));
  d.registerImpl("add", DispatchKey::Meta, KernelFunction::make(&add_meta));
}

}  // namespace minic10
