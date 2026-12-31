// minic10/ops/add.cpp
#include "minic10/Parallel.h"
#include "minic10/core/Dispatch.h"
#include "minic10/library.h"
#include "minic10/util/Exception.h"

namespace minic10 {
namespace {

void check_inputs(const Tensor& a, const Tensor& b) {
  MINI_CHECK(a.sizes() == b.sizes(), "add: shape mismatch, numel ", a.numel(), " vs ", b.numel());
  MINI_CHECK(a.dtype() == b.dtype(), "add: ", toString(a.dtype()), " vs ", toString(b.dtype()));
}

Tensor add_cpu(const Tensor& a, const Tensor& b) {
  check_inputs(a, b);
  Tensor out = empty(a.sizes(), a.dtype());
  MINI_DISPATCH_FLOATING_TYPES(a.dtype(), "add", [&] {
    const scalar_t* pa = a.data_ptr<scalar_t>();
    const scalar_t* pb = b.data_ptr<scalar_t>();
    scalar_t* po = out.data_ptr<scalar_t>();
    parallel_for(0, a.numel(), /*grain_size=*/32768, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) po[i] = pa[i] + pb[i];
    });
  });
  return out;
}

// Meta kernel：只算形状，不碰数据
Tensor add_meta(const Tensor& a, const Tensor& b) {
  check_inputs(a, b);
  return empty_meta(a.sizes(), a.dtype());
}

}  // namespace

// 库加载时，两个静态对象的构造函数把 kernel 注册进 Dispatcher。
// 没有别的文件引用这个 .cpp 里的任何名字。
MINI_LIBRARY_IMPL(CPU, m) { m.impl("add", &add_cpu); }
MINI_LIBRARY_IMPL(Meta, m) { m.impl("add", &add_meta); }

}  // namespace minic10
