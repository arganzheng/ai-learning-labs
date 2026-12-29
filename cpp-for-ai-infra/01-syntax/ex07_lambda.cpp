#include <cstdio>

// 把 [begin, end) 切成两半，各调用一次 f
template <class F>
void in_two_halves(int begin, int end, F f) {
  int mid = (begin + end) / 2;
  f(begin, mid);
  f(mid, end);
}

int main() {
  float in[4] = {1, 2, 3, 4};
  float out[4];
  float k = 10;

  in_two_halves(0, 4, [&](int b, int e) {
    std::printf("chunk [%d, %d)\n", b, e);
    for (int i = b; i < e; ++i) out[i] = in[i] * k;
  });

  std::printf("%g %g %g %g\n", out[0], out[1], out[2], out[3]);
}
