#include <cstdio>
#include <functional>
#include <thread>

void work(int copy, int& ref) {
  copy += 10;
  ref += 10;
  std::printf("in the thread: copy=%d ref=%d\n", copy, ref);
}

int main() {
  int a = 1, b = 1;
  std::thread t(work, a, std::ref(b));   // 创建出来就开始运行
  t.join();                              // 等它运行完
  std::printf("in main:       a=%d b=%d\n", a, b);
}
