#include <cstdio>

template <typename T>
void add(const T* a, const T* b, T* out, int n) {
  for (int i = 0; i < n; ++i) out[i] = a[i] + b[i];
  std::printf("sizeof(T)=%zu out[0]=%g\n", sizeof(T), (double)out[0]);
}

int main() {
  float  fa[2] = {1, 2}, fb[2] = {3, 4}, fo[2];
  double da[2] = {1, 2}, db[2] = {3, 4}, dout[2];
  add(fa, fb, fo, 2);      // T = float
  add(da, db, dout, 2);    // T = double
}
