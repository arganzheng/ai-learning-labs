#include <cstdio>
#include <type_traits>

int calls = 0;
float load(int i) { ++calls; return 0.5f * i; }

int main() {
  decltype(load(3)) x = 2;      // ① load(3) 返回 float，所以 x 是 float
  decltype(&load) f = &load;    // ② f 是函数指针 float (*)(int)
  static_assert(std::is_same_v<decltype(x), float>);
  static_assert(std::is_same_v<decltype(f), float (*)(int)>);
  std::printf("x=%g calls=%d\n", x, calls);
  float y = f(3);
  std::printf("y=%g calls=%d\n", y, calls);
}
