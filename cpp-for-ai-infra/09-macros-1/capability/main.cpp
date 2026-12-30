#include <cstdio>
#include "sum.h"
int main() {
  float x[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  std::printf("DEFAULT width=%d sum=%g\n", DEFAULT::width(), DEFAULT::sum(x, 10));
  if (__builtin_cpu_supports("avx2"))          // 运行时问一次 CPU
    std::printf("AVX2    width=%d sum=%g\n", AVX2::width(), AVX2::sum(x, 10));
}
