// 故意编不过：通过 const 引用改对象
struct Counter {
  int n = 0;
  void inc() { n = n + 1; }
};

void f(const Counter& c) { c.inc(); }

int main() {}
