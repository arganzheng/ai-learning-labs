// examples/demo.cpp：逐行看计数怎样变、内存在哪一行归还
#include <cstdio>
#include <utility>
#include "minic10/core/Tensor.h"

using minic10::Tensor;

int main() {
  std::printf("1. x = empty({2, 3})\n");
  Tensor x = minic10::empty({2, 3}, minic10::ScalarType::Float);
  for (int i = 0; i < 6; ++i) x.data()[i] = static_cast<float>(i);
  std::printf("  use_count = %zu\n", x.use_count());

  std::printf("2. y = x\n");
  Tensor y = x;
  std::printf("  use_count = %zu, same impl = %d\n", x.use_count(), x.is_same(y));
  y.data()[0] = 100;                              // 通过 y 改，x 也看得见
  std::printf("  x[0] = %g\n", x.data()[0]);

  {
    std::printf("3. z = y, in an inner scope\n");
    Tensor z = y;
    std::printf("  use_count = %zu\n", x.use_count());
  }
  std::printf("  after the scope: use_count = %zu\n", x.use_count());

  std::printf("4. x = Tensor()\n");
  x = Tensor();
  std::printf("  use_count = %zu\n", y.use_count());

  std::printf("5. w = std::move(y)\n");
  Tensor w = std::move(y);
  std::printf("  use_count = %zu, y.defined() = %d\n", w.use_count(), y.defined());

  std::printf("6. main returns\n");
}
