#include <cstdio>
#include <thread>

thread_local bool grad = true;

struct NoGrad {
  bool prev;
  NoGrad() : prev(grad) { grad = false; }   // 记下旧值，再改
  ~NoGrad() { grad = prev; }                // 恢复旧值
};

int main() {
  {
    NoGrad guard;
    std::printf("1. inside the guard: %d\n", grad);
    std::thread worker([] { std::printf("2. another thread:   %d\n", grad); });
    worker.join();
  }
  std::printf("3. after the guard:  %d\n", grad);
}
