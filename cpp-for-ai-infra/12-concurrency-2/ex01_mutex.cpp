#include <cstdio>
#include <mutex>
#include <thread>

int n = 0;
std::mutex m;                            // 保护 n

void add() {
  for (int i = 0; i < 100000; ++i) {
    std::lock_guard<std::mutex> lock(m); // 构造时加锁，析构时解锁
    ++n;
  }
}

int main() {
  std::thread a(add), b(add);
  a.join();
  b.join();
  std::printf("%d\n", n);
}
