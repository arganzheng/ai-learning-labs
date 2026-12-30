// examples/keep_alive.cpp：改好的版本。返回 Tensor，内存就跟着它活
#include <cstdio>
#include "minic10/ops/ops.h"

using namespace minic10;

Tensor make_buffer() {
  Tensor t = empty({64}, ScalarType::Float);
  t.data_ptr<float>()[0] = 1;
  return t;
}

int main() {
  Tensor buf = make_buffer();
  Tensor other = empty({64}, ScalarType::Float);
  other.data_ptr<float>()[0] = 7;
  std::printf("p[0] = %g\n", buf.data_ptr<float>()[0]);
}
