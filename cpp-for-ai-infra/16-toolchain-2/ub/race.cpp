#include <cstdio>
#include <thread>

int hits = 0;
void work() { for (int i = 0; i < 100000; ++i) ++hits; }

int main() {
  std::thread a(work), b(work);
  a.join();
  b.join();
  std::printf("%d\n", hits);
}
