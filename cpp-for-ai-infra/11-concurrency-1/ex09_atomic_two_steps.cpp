#include <atomic>
#include <cstdio>
#include <thread>

std::atomic<int> tickets{1};             // 只剩一张票
std::atomic<int> looked{0};

void wrong(int* got) {
  if (tickets.load() > 0) {              // 第一步：看
    ++looked;
    while (looked < 2) {}                // 让两个线程都停在两步中间
    tickets.fetch_sub(1);                // 第二步：减
    *got = 1;
  }
}

void right(int* got) {
  int left = tickets.load();
  while (left > 0 && !tickets.compare_exchange_weak(left, left - 1)) {}   // 没变过才减
  *got = left > 0;
}

void run(const char* name, void (*f)(int*)) {
  int a = 0, b = 0;
  tickets = 1;
  std::thread t1(f, &a), t2(f, &b);
  t1.join();
  t2.join();
  std::printf("%s: sold %d, left %d\n", name, a + b, tickets.load());
}

int main() {
  run("load, then fetch_sub  ", wrong);
  run("compare_exchange      ", right);
}
