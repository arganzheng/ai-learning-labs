#include <cstdio>
#include <type_traits>

template <typename T>
T half(T x) {
  if constexpr (std::is_integral_v<T>) {
    return x >> 1;           // 只对整数合法
  } else {
    return x * T(0.5);
  }
}

int main() { std::printf("%d %g\n", half(7), half(7.0)); }
