// 八个线程第一次用到两张卡，每张卡只初始化一次
#include <atomic>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

std::once_flag flags[2];                 // 每张卡一个
std::atomic<int> created{0};

void use(int device) {
  std::call_once(flags[device], [] { ++created; });   // 别的线程会等它做完
}

int main() {
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) threads.emplace_back(use, i % 2);
  for (std::thread& t : threads) t.join();
  std::printf("8 threads, 2 devices: initialized %d times\n", created.load());
}
