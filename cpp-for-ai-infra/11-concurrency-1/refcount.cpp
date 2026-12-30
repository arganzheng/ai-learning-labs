// 三个线程各放掉一个引用，减到 0 的那个负责 delete。-DORDER=... 指定减的内存序
#include <atomic>
#include <cstdio>
#include <thread>

#ifndef ORDER
#define ORDER std::memory_order_acq_rel
#endif

struct Impl {
  std::atomic<int> refcount{3};
  int sizes[2] = {0, 0};
  ~Impl() { std::printf("delete, sizes=[%d, %d]\n", sizes[0], sizes[1]); }
};

void drop(Impl* p) {
  if (p->refcount.fetch_sub(1, ORDER) == 1) delete p;
}

int main() {
  Impl* p = new Impl;
  std::thread t1([p] {
    p->sizes[0] = 2;
    p->sizes[1] = 3;                     // 先写，再放掉引用
    drop(p);
  });
  std::thread t2([p] { drop(p); });
  std::thread t3([p] { drop(p); });
  t1.join();
  t2.join();
  t3.join();
}
