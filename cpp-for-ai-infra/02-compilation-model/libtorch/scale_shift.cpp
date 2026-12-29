// scale_shift.cpp：C++ 系列总纲开头的那段代码，加上调用它的 main
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>

#include <iostream>

at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta) {
  TORCH_CHECK(x.is_floating_point(), "expected floating point tensor");
  auto x_c = x.contiguous();
  auto out = at::empty_like(x_c);
  AT_DISPATCH_FLOATING_TYPES(x_c.scalar_type(), "scale_shift_cpu", [&] {
    const scalar_t* in = x_c.data_ptr<scalar_t>();
    scalar_t* o = out.data_ptr<scalar_t>();
    at::parallel_for(0, x_c.numel(), 4096, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i)
        o[i] = static_cast<scalar_t>(alpha) * in[i] + static_cast<scalar_t>(beta);
    });
  });
  return out;
}

int main() {
  at::Tensor x = at::arange(1, 4, at::kFloat);      // 1, 2, 3
  std::cout << scale_shift_cpu(x, 2, 10) << '\n';
  std::cout << scale_shift_cpu(x.to(at::kDouble), 2, 10) << '\n';
  try {
    scale_shift_cpu(x.to(at::kLong), 2, 10);
  } catch (const c10::Error& e) {
    std::cout << e.what_without_backtrace() << '\n';
  }
}
