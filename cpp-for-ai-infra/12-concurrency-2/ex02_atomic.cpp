#include <atomic>
#include <cstdio>
#include <thread>

std::atomic<int> n{0};

void add() {
  for (int i = 0; i < 100000; ++i) n.fetch_add(1);
}

int main() {
  std::thread a(add), b(add);
  a.join();
  b.join();
  std::printf("%d\n", n.load());
}
