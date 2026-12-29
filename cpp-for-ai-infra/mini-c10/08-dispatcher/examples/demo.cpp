// examples/demo.cpp：同一行 add(a, b)，按参数跑到不同的 kernel
#include <cstdio>
#include <exception>
#include "minic10/dispatch/Dispatcher.h"
#include "minic10/ops/ops.h"

using namespace minic10;

Tensor full(IntArrayRef sizes, float value) {
  Tensor t = empty(sizes, ScalarType::Float);
  for (int64_t i = 0; i < t.numel(); ++i) t.data_ptr<float>()[i] = value;
  return t;
}

void print(const char* what, const Tensor& t) {
  std::printf("%s: %s, numel = %d", what, toString(t.key()), static_cast<int>(t.numel()));
  if (t.key() == DispatchKey::CPU) std::printf(", [0] = %g", t.data_ptr<float>()[0]);
  std::printf("\n");
}

int main() {
  register_add();
  register_mul();
  Dispatcher& d = Dispatcher::singleton();

  Tensor a = full({2, 3}, 2), b = full({2, 3}, 5);
  print("1. add, CPU", add(a, b));
  print("   mul, CPU", mul(a, b));

  Tensor m = empty_meta({4, 5}, ScalarType::Float);
  print("2. add, Meta", add(m, m));
  print("   mul, Meta (boxed kernel)", mul(m, m));

  Stack stack{a, b};                              // 不知道签名的调用方：把参数压进 Stack
  d.callBoxed(d.findOp("add"), stack);
  std::printf("3. callBoxed: stack size = %zu\n", stack.size());
  print("   result", std::get<Tensor>(stack[0]));

  try {
    d.call<Tensor, const Tensor&>(d.findOp("add"), a);          // add 要两个参数
  } catch (const std::exception& e) {
    std::printf("4. caught: %s\n", e.what());
  }
  try {
    d.registerImpl("neg", DispatchKey::Meta, KernelFunction::make(+[](const Tensor& t) { return t; }));
    d.call<Tensor, const Tensor&>(d.findOp("neg"), a);          // 只有 Meta，没有 CPU
  } catch (const std::exception& e) {
    std::printf("   caught: %s\n", e.what());
  }
}
