// examples/use_after_free.cpp：故意写错。Tensor 已经没了，还在用它的指针
#include <cstdio>
#include "minic10/ops/ops.h"

using namespace minic10;

float* make_buffer() {
  Tensor t = empty({4}, ScalarType::Float);
  return t.data_ptr<float>();   // 返回的只是地址；t 在这里析构，内存已经还回去
}

int main() {
  float* p = make_buffer();
  p[0] = 1;                     // 写一块已经释放的内存
  std::printf("p[0] = %g\n", p[0]);
}
