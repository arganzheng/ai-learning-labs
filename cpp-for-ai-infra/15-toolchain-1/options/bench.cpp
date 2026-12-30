#include <chrono>
#include <cstdio>
#include <vector>
void axpy(float a, const float* x, float* y, int n);

int main() {
  std::vector<float> x(4096, 1.0f), y(4096, 0.0f);
  auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < 100000; ++k) axpy(1e-6f, x.data(), y.data(), 4096);
  std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - t0;
  std::printf("%.0f ms (y[0] = %g)\n", ms.count(), y[0]);
}
