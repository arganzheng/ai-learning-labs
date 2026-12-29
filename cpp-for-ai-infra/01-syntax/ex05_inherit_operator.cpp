#include <cstdio>

struct Impl {
  int refcount = 1;
};
struct TensorImpl : Impl {           // TensorImpl 继承 Impl
  int numel = 0;
};

struct Vec {
  float x, y;
  Vec operator*(float k) const { return Vec{x * k, y * k}; }   // 定义 v * k 做什么
  float operator[](int i) const { return i == 0 ? x : y; }     // 定义 v[i] 做什么
};

int main() {
  TensorImpl t;
  std::printf("%d %d\n", t.refcount, t.numel);

  Vec v{1, 2};
  Vec w = v * 10;
  std::printf("%g %g\n", w[0], w[1]);
}
