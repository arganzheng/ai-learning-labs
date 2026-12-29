#include <cstdio>

struct N {
  int v = 7;
  ~N() { std::printf("destroy N\n"); }
};
struct Holder {
  const N& r;
  Holder(const N& n) : r(n) {}
};

void f(const N& n) { std::printf("in f: %d\n", n.v); }

int main() {
  f(N());                    // 临时对象活到这一行的分号
  std::printf("after f\n");
  {
    const N& r = N();        // 局部引用直接绑定：活到花括号结束
    std::printf("r.v = %d\n", r.v);
  }
  std::printf("after the scope\n");
  Holder h(N{});             // 经过构造函数的参数：只活到分号，h.r 从此悬垂
  std::printf("h is still here\n");
  (void)h;
}
