#include <thread>

void work(int& n) { ++n; }

int main() {
  int n = 0;
  std::thread t(work, n);                // 少了 std::ref
  t.join();
}
