#include <cstdio>

struct Box { int v; int n = 0; };        // 数据，加一个计数

struct Ref {
  Box* p;
  Ref(Box* b) : p(b)         { ++p->n; }
  Ref(const Ref& o) : p(o.p) { ++p->n; }
  ~Ref() {
    if (--p->n == 0) { std::printf("delete %d\n", p->v); delete p; }
  }
};

int main() {
  Ref x(new Box{7});
  std::printf("n=%d\n", x.p->n);
  {
    Ref y = x;
    std::printf("n=%d\n", x.p->n);
  }
  std::printf("n=%d\n", x.p->n);
}
