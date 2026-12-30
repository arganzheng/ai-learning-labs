#include <cstdio>
#include <variant>
#include <vector>

using IValue = std::variant<int, double>;
using Stack = std::vector<IValue>;

int    add(int a, int b) { return a + b; }
double half(double x)    { return x / 2; }

void add_boxed(Stack& s) {
  int b = std::get<int>(s.back()); s.pop_back();   // 后压入的先弹出
  int a = std::get<int>(s.back()); s.pop_back();
  s.push_back(add(a, b));
}
void half_boxed(Stack& s) {
  double x = std::get<double>(s.back()); s.pop_back();
  s.push_back(half(x));
}

int main() {
  void (*table[2])(Stack&) = {&add_boxed, &half_boxed};   // 签名统一，不需要 cast
  Stack s{3, 4};
  table[0](s);
  std::printf("size=%zu top=%d\n", s.size(), std::get<int>(s.back()));
}
