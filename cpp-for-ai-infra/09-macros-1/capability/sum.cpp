// 同一个文件编两遍，-DCAPABILITY=... 不同，函数落进不同的命名空间
#include "sum.h"
namespace CAPABILITY {
float sum(const float* p, int n) {
#if defined(__AVX2__)
  const int width = 8;                 // 一次算 8 个 float
#else
  const int width = 1;
#endif
  float lanes[8] = {};
  int i = 0;
  for (; i + width <= n; i += width)
    for (int j = 0; j < width; ++j) lanes[j] += p[i + j];
  float s = 0;
  for (float x : lanes) s += x;
  for (; i < n; ++i) s += p[i];
  return s;
}
int width() {
#if defined(__AVX2__)
  return 8;
#else
  return 1;
#endif
}
}  // namespace CAPABILITY
