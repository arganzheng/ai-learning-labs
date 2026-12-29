// minic10/ops/mul.cpp
#include <stdexcept>
#include "minic10/core/Dispatch.h"
#include "minic10/dispatch/Dispatcher.h"
#include "minic10/ops/ops.h"

namespace minic10 {
namespace {

void check_inputs(const Tensor& a, const Tensor& b) {
  if (!(a.sizes() == b.sizes()) || a.dtype() != b.dtype()) {
    throw std::runtime_error("mul: shape or dtype mismatch");
  }
}

Tensor mul_cpu(const Tensor& a, const Tensor& b) {
  check_inputs(a, b);
  Tensor out = empty(a.sizes(), a.dtype());
  MINI_DISPATCH_FLOATING_TYPES(a.dtype(), "mul", [&] {
    const scalar_t* pa = a.data_ptr<scalar_t>();
    const scalar_t* pb = b.data_ptr<scalar_t>();
    scalar_t* po = out.data_ptr<scalar_t>();
    for (int64_t i = 0; i < a.numel(); ++i) po[i] = pa[i] * pb[i];
  });
  return out;
}

// 同样是 Meta kernel，写成 boxed 的：参数从 Stack 里取，结果压回 Stack
void mul_meta(const OperatorHandle&, Stack& stack) {
  Tensor b = std::get<Tensor>(stack.back());
  stack.pop_back();
  Tensor a = std::get<Tensor>(stack.back());
  stack.pop_back();
  check_inputs(a, b);
  stack.push_back(empty_meta(a.sizes(), a.dtype()));
}

}  // namespace

void register_mul() {
  Dispatcher& d = Dispatcher::singleton();
  d.registerImpl("mul", DispatchKey::CPU, KernelFunction::make(&mul_cpu));
  d.registerImpl("mul", DispatchKey::Meta, KernelFunction::makeBoxed(&mul_meta));
}

}  // namespace minic10
