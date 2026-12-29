#include <algorithm>
#include <cstdio>
#include <utility>

struct Buffer {
  int* p;
  int n;

  explicit Buffer(int n_) : p(new int[n_]), n(n_)  { std::printf("new    %p\n", (void*)p); }
  ~Buffer()                                        { if (p) std::printf("delete %p\n", (void*)p); delete[] p; }

  Buffer(const Buffer& o) : p(new int[o.n]), n(o.n) {     // 拷贝：另要一块内存，复制内容
    std::copy(o.p, o.p + n, p);
    std::printf("copy   %p -> %p\n", (void*)o.p, (void*)p);
  }
  Buffer(Buffer&& o) noexcept : p(o.p), n(o.n) {          // 移动：拿走内存，把对方清空
    o.p = nullptr;
    o.n = 0;
    std::printf("move   %p\n", (void*)p);
  }
  Buffer& operator=(Buffer o) noexcept {                  // 赋值：两种都靠它
    std::swap(p, o.p);
    std::swap(n, o.n);
    return *this;
  }
};

int main() {
  Buffer a(4);
  Buffer b = a;               // 拷贝
  Buffer c = std::move(a);    // 移动
  std::printf("a.p is null: %d\n", a.p == nullptr);
  b = c;                      // 拷贝赋值
  std::printf("end of main\n");
}
