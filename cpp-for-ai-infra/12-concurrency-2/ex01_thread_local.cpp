#include <cstdio>
#include <thread>

int shared = 0;                          // 全进程一份
thread_local int mine = 0;               // 每个线程一份

void add(const char* name) {
  ++shared;
  ++mine;
  std::printf("%s: shared=%d mine=%d\n", name, shared, mine);
}

int main() {
  add("main  ");
  add("main  ");
  std::thread worker([] { add("worker"); });
  worker.join();
  add("main  ");
}
