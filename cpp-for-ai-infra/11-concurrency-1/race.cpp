#include <cstdio>
#include <thread>

int n = 0;

void add() {
  for (int i = 0; i < 100000; ++i) ++n;
}

int main() {
  std::thread a(add), b(add);
  a.join();
  b.join();
  std::printf("%d\n", n);
}
