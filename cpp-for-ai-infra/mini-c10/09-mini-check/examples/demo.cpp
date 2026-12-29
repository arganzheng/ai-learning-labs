// examples/demo.cpp：报错带上条件原文、文件、行号；消息只在失败时才拼
#include <cstdio>
#include "minic10/ops/ops.h"
#include "minic10/util/Exception.h"

using namespace minic10;

int calls = 0;
int expensive() { return ++calls; }

void check_positive(int x) { MINI_CHECK(x > 0, "got ", x, ", expensive() = ", expensive()); }

int main() {
  register_add();
  register_mul();

  check_positive(1);
  std::printf("1. passed, expensive() ran %d times\n", calls);
  try {
    check_positive(-3);
  } catch (const Error& e) {
    std::printf("2. %s\n   expensive() ran %d times\n", e.what(), calls);
  }

  Tensor a = empty({2, 3}, ScalarType::Float);
  Tensor b = empty({2, 2}, ScalarType::Float);
  try {
    add(a, b);
  } catch (const Error& e) {
    std::printf("3. %s\n", e.what());
  }
  Tensor l = empty({2, 3}, ScalarType::Long);
  try {
    add(l, l);
  } catch (const Error& e) {
    std::printf("4. %s\n", e.what());
  }
}
