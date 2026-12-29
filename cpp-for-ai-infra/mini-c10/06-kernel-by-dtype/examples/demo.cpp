// examples/demo.cpp：同一个 add，float 和 double 各跑一份代码
#include <cstdio>
#include <exception>
#include "minic10/ops/ops.h"

using namespace minic10;

// 0, 1, 2, ...
template <class T>
Tensor arange(IntArrayRef sizes) {
  Tensor t = empty(sizes, CppTypeToScalarType<T>::value);
  for (int64_t i = 0; i < t.numel(); ++i) t.data_ptr<T>()[i] = static_cast<T>(i);
  return t;
}

template <class T>
void print(const char* name, const Tensor& t) {
  std::printf("%s %s:", name, toString(t.dtype()));
  for (int64_t i = 0; i < t.numel(); ++i) std::printf(" %g", static_cast<double>(t.data_ptr<T>()[i]));
  std::printf("\n");
}

int main() {
  Tensor f = arange<float>({2, 3});
  Tensor d = arange<double>({2, 3});
  Tensor l = arange<int64_t>({2, 3});

  print<float>("add", add(f, f));
  print<double>("add", add(d, d));
  print<float>("mul", mul(f, f));

  try {
    add(l, l);                    // 没有 Long 的 case，走到 default
  } catch (const std::exception& e) {
    std::printf("caught: %s\n", e.what());
  }
  try {
    f.data_ptr<double>();         // 类型和 dtype 对不上
  } catch (const std::exception& e) {
    std::printf("caught: %s\n", e.what());
  }
}
