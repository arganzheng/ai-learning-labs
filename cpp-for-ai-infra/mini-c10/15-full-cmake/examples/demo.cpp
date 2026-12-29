// examples/demo.cpp：一个只用公开接口的 C++ 程序
#include <cstdio>
#include "minic10/core/Version.h"
#include "minic10/ops/ops.h"

using namespace minic10;

int main() {
  Tensor a = empty({2, 3}, ScalarType::Float);
  for (int64_t i = 0; i < a.numel(); ++i) a.data_ptr<float>()[i] = static_cast<float>(i);

  Tensor c = add(a, a);
  std::printf("mini-c10 %s, a + a:", version());
  for (int64_t i = 0; i < c.numel(); ++i) std::printf(" %g", c.data_ptr<float>()[i]);
  std::printf("\n");
}
