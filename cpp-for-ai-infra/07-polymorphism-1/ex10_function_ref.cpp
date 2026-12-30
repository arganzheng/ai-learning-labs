#include <cstdio>

// 最小的 function_ref：只接受 int(int)
class FnRef {
  void* obj_;                                     // 指向调用方的 lambda，不拥有它
  int (*call_)(void*, int);                       // 知道怎样把 obj_ 转回原来的类型

 public:
  template <class F>
  FnRef(F& f)
      : obj_(&f),
        call_([](void* obj, int x) { return (*static_cast<F*>(obj))(x); }) {}
  int operator()(int x) const { return call_(obj_, x); }
};

int sum(int n, FnRef f) {                         // 普通函数，不是模板
  int s = 0;
  for (int i = 0; i < n; ++i) s += f(i);
  return s;
}

int main() {
  int k = 10;
  auto scale = [k](int x) { return x * k; };
  auto shift = [k](int x) { return x + k; };
  std::printf("%d %d\n", sum(3, scale), sum(3, shift));
  std::printf("sizeof(FnRef)=%zu\n", sizeof(FnRef));
}
