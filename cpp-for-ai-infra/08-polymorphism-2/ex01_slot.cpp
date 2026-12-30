#include <cstdio>

int    add(int a, int b) { return a + b; }
double half(double x)    { return x / 2; }

struct Slot { void (*fn)(); };                   // 签名擦掉了，所有函数都用这一种类型存

template <class R, class... A>
R call(Slot s, A... args) {                      // 调用方报出原来的签名
  auto typed = reinterpret_cast<R (*)(A...)>(s.fn);
  return typed(args...);
}

int main() {
  Slot table[2] = {{reinterpret_cast<void (*)()>(&add)},
                   {reinterpret_cast<void (*)()>(&half)}};
  std::printf("%d\n", call<int, int, int>(table[0], 3, 4));
  std::printf("%g\n", call<double, double>(table[1], 3.0));
}
