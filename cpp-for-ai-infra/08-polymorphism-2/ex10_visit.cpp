#include <cstdio>
#include <variant>

using Number = std::variant<int, double>;

Number twice(const Number& v) {
  return std::visit([](auto x) -> Number { return x + x; }, v);
}

int main() {
  Number a = twice(3), b = twice(1.5);
  std::printf("index=%zu value=%d\n", a.index(), std::get<int>(a));
  std::printf("index=%zu value=%g\n", b.index(), std::get<double>(b));
}
