#include <cstdio>

float total(const float* p, int n) {
  float s = 0;
  for (int i = 0; i <= n; ++i) {
    s += p[i];
  }
  return s;
}

int main() {
  float data[4] = {1, 2, 3, 100};
  float s = total(data, 3);
  std::printf("%g\n", s);
}
