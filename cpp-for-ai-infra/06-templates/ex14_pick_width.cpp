#include <cstdio>

template <int Width, bool HasWeight>
void kernel(const float* x, const float* w, int n) {
  float buf[Width];                    // 数组长度必须在编译时确定
  for (int i = 0; i < n; i += Width) {
    for (int j = 0; j < Width; ++j) {
      if constexpr (HasWeight) buf[j] = x[i + j] * w[i + j];
      else                     buf[j] = x[i + j];
    }
    std::printf("Width=%d HasWeight=%d first=%g\n", Width, HasWeight, buf[0]);
  }
}

void launch(const float* x, const float* w, int n) {
  if (w != nullptr) {
    if (n % 4 == 0) kernel<4, true>(x, w, n);
    else            kernel<1, true>(x, w, n);
  } else {
    if (n % 4 == 0) kernel<4, false>(x, w, n);
    else            kernel<1, false>(x, w, n);
  }
}

int main() {
  float x[4] = {1, 2, 3, 4}, w[4] = {10, 10, 10, 10};
  launch(x, w, 4);          // 能被 4 整除，有权重
  launch(x, nullptr, 2);    // 不能被 4 整除，没有权重
}
