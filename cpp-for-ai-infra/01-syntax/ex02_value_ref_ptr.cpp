// 同一个计数器，三种传法各改一次
#include <cstdio>

struct Counter {
  int n = 0;
  void inc() { n = n + 1; }
};

void byValue(Counter c) { c.inc(); }
void byRef(Counter& c) { c.inc(); }
void byPtr(Counter* c) { c->inc(); }

int main() {
  Counter a;
  byValue(a);
  std::printf("%d ", a.n);
  byRef(a);
  std::printf("%d ", a.n);
  byPtr(&a);
  std::printf("%d ", a.n);

  Counter b = a;
  b.inc();
  std::printf("%d %d\n", a.n, b.n);
}
