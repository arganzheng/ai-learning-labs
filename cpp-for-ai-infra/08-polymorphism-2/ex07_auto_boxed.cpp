#include <cstdio>
#include <variant>
#include <vector>

using IValue = std::variant<int, double>;
using Stack = std::vector<IValue>;
using AnyFn = void (*)();

// 为每种两个参数的签名生成一份；编译时记住了 R、A、B
template <class R, class A, class B>
void boxed2(AnyFn fn, Stack& s) {
  B b = std::get<B>(s.back()); s.pop_back();
  A a = std::get<A>(s.back()); s.pop_back();
  s.push_back(reinterpret_cast<R (*)(A, B)>(fn)(a, b));
}

struct Slot {
  AnyFn fn;                                      // 知道签名的人用
  void (*boxed)(AnyFn, Stack&);                  // 不知道签名的人用
};
template <class R, class A, class B>
Slot make(R (*fn)(A, B)) {
  return {reinterpret_cast<AnyFn>(fn), &boxed2<R, A, B>};
}

int    add(int a, int b)       { return a + b; }
double scale(double x, int k)  { return x * k; }

int main() {
  Slot table[2] = {make(&add), make(&scale)};
  Stack s{3, 4};
  table[0].boxed(table[0].fn, s);
  std::printf("%d\n", std::get<int>(s.back()));
  Stack t{1.5, 2};
  table[1].boxed(table[1].fn, t);
  std::printf("%g\n", std::get<double>(t.back()));
}
