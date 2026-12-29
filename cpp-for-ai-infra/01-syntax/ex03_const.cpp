#include <cstdio>

struct Counter {
  int n = 0;
  void inc() { n = n + 1; }
  int get() const { return n; }      // 承诺不改这个对象
};

int read(const Counter& c) {         // 不拷贝，也不许改
  return c.get();
}

int main() {
  Counter a;
  a.inc();
  std::printf("%d\n", read(a));
}
