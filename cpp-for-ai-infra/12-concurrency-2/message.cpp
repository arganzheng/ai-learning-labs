// 一个线程准备好数据，再告诉另一个线程。-DWRITE=... -DREAD=... 指定内存序
#include <atomic>
#include <cstdio>
#include <thread>

#ifndef WRITE
#define WRITE std::memory_order_release
#define READ std::memory_order_acquire
#endif

int payload = 0;                         // 普通变量
std::atomic<bool> ready{false};

void producer() {
  payload = 42;                          // A
  ready.store(true, WRITE);              // B
}
void consumer() {
  while (!ready.load(READ)) {}           // C
  std::printf("%d\n", payload);          // D
}

int main() {
  std::thread c(consumer), p(producer);
  p.join();
  c.join();
}
