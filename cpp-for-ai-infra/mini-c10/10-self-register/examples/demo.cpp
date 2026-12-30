// examples/demo.cpp：没有一行注册代码，算子已经在表里
#include <cstdio>
#include "minic10/dispatch/Dispatcher.h"
#include "minic10/ops/ops.h"

using namespace minic10;

int main() {
  std::printf("1. main starts, %zu operators registered\n", Dispatcher::singleton().size());
  try {
    Tensor a = empty({2, 3}, ScalarType::Float);
    Tensor b = empty({2, 3}, ScalarType::Float);
    for (int i = 0; i < 6; ++i) {
      a.data_ptr<float>()[i] = 2;
      b.data_ptr<float>()[i] = 5;
    }
    std::printf("2. add: %g\n", add(a, b).data_ptr<float>()[0]);
    std::printf("   mul: %g\n", mul(a, b).data_ptr<float>()[0]);

    Tensor m = empty_meta({4, 5}, ScalarType::Float);
    std::printf("3. add on Meta: numel = %d\n", static_cast<int>(add(m, m).numel()));

    Dispatcher::singleton().registerImpl(
        "add", DispatchKey::CPU, KernelFunction::make(+[](const Tensor& t) { return t; }), "demo.cpp");
  } catch (const Error& e) {
    std::printf("4. %s\n", e.what());
  }
}
