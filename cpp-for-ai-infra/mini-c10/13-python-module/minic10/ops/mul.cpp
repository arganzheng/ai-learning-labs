// minic10/ops/mul.cpp
#include "minic10/Parallel.h"
#include "minic10/core/Dispatch.h"
#include "minic10/library.h"
#include "minic10/util/Exception.h"

namespace minic10 {
namespace {

void check_inputs(const Tensor& a, const Tensor& b) {
  MINI_CHECK(a.sizes() == b.sizes(), "mul: shape mismatch, numel ", a.numel(), " vs ", b.numel());
  MINI_CHECK(a.dtype() == b.dtype(), "mul: ", toString(a.dtype()), " vs ", toString(b.dtype()));
}

Tensor mul_cpu(const Tensor& a, const Tensor& b) {
  check_inputs(a, b);
  Tensor out = empty(a.sizes(), a.dtype());
  MINI_DISPATCH_FLOATING_TYPES(a.dtype(), "mul", [&] {
    const scalar_t* pa = a.data_ptr<scalar_t>();
    const scalar_t* pb = b.data_ptr<scalar_t>();
    scalar_t* po = out.data_ptr<scalar_t>();
    parallel_for(0, a.numel(), /*grain_size=*/32768, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) po[i] = pa[i] * pb[i];
    });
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

// 库加载时，两个静态对象的构造函数把 kernel 注册进 Dispatcher。
// 没有别的文件引用这个 .cpp 里的任何名字。
MINI_LIBRARY_IMPL(CPU, m) { m.impl("mul", &mul_cpu); }
MINI_LIBRARY_IMPL(Meta, m) { m.impl("mul", &mul_meta); }

}  // namespace minic10
