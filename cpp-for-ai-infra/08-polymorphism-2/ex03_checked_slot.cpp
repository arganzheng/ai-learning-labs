#include <cstdio>
#include <stdexcept>
#include <typeinfo>

int add(int a, int b) { return a + b; }

struct Slot {
  void (*fn)();
  const std::type_info* signature;               // 存进来的时候顺手记下签名
};

template <class R, class... A>
Slot make(R (*fn)(A...)) {                       // R 和 A 从参数推导出来
  return {reinterpret_cast<void (*)()>(fn), &typeid(R(A...))};
}

template <class R, class... A>
R call(Slot s, A... args) {
  if (*s.signature != typeid(R(A...))) throw std::runtime_error("wrong signature");
  return reinterpret_cast<R (*)(A...)>(s.fn)(args...);
}

int main() {
  Slot s = make(&add);
  std::printf("%d\n", call<int, int, int>(s, 3, 4));
  try {
    call<double, double>(s, 3.0);
  } catch (const std::exception& e) {
    std::printf("caught: %s\n", e.what());
  }
}
