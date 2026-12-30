// examples/demo.cpp：守卫只影响自己的线程；parallel_for 怎样分块
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <thread>
#include "minic10/Parallel.h"
#include "minic10/core/GradMode.h"
#include "minic10/ops/ops.h"

using namespace minic10;

void show(const char* where) { std::printf("%s: %d\n", where, GradMode::is_enabled()); }

int main() {
  show("1. main, before the guard");
  {
    NoGradGuard no_grad;
    show("2. main, inside the guard");
    std::thread worker([] { show("3. another thread, at the same time"); });
    worker.join();
    {
      NoGradGuard inner;
    }
    show("4. main, after a nested guard");
  }
  show("5. main, after the guard");

  try {
    NoGradGuard no_grad;
    throw std::runtime_error("stop");
  } catch (const std::exception&) {
    show("6. main, left the guard by an exception");
  }

  NoGradGuard();             // 没有名字：这一行结束就析构了，什么也没保护
  show("7. main, after a guard without a name");

  set_num_threads(4);      // 固定线程数，输出才和机器无关
  int owner[10];
  std::mutex mutex;
  int next = 0;
  const std::thread::id main_id = std::this_thread::get_id();
  bool first_on_main = false;
  parallel_for(0, 10, 1, [&](int64_t b, int64_t e) {
    std::lock_guard<std::mutex> lock(mutex);
    if (b == 0) first_on_main = std::this_thread::get_id() == main_id;
    for (int64_t i = b; i < e; ++i) owner[i] = static_cast<int>(b);
    ++next;
  });
  std::printf("8. %d chunks, each element's chunk starts at:", next);
  for (int o : owner) std::printf(" %d", o);
  std::printf("\n   chunk 0 ran on the calling thread: %d\n", first_on_main);

  std::atomic<int> inner_chunks{0};
  parallel_for(0, 4, 1, [&](int64_t, int64_t) {
    parallel_for(0, 100, 1, [&](int64_t, int64_t) { ++inner_chunks; });
    parallel_for(0, 100, 1, [&](int64_t, int64_t) { ++inner_chunks; });
  });
  std::printf("9. 4 outer chunks x 2 inner loops -> %d inner chunks\n", inner_chunks.load());

  int grad[4];
  {
    NoGradGuard no_grad;                // 只改了 main 这一个线程
    parallel_for(0, 4, 1, [&](int64_t b, int64_t) { grad[b] = GradMode::is_enabled(); });
  }
  std::printf("10. inside no_grad, grad mode seen by each chunk: %d %d %d %d\n", grad[0], grad[1],
              grad[2], grad[3]);

  try {
    parallel_for(0, 4, 1, [](int64_t b, int64_t) {
      if (b == 2) throw std::runtime_error("chunk 2 failed");
    });
  } catch (const std::exception& e) {
    std::printf("11. caught on the calling thread: %s\n", e.what());
  }

  Tensor a = empty({1000, 1000}, ScalarType::Float);
  for (int64_t i = 0; i < a.numel(); ++i) a.data_ptr<float>()[i] = 1;
  Tensor c = add(a, a);
  double sum = 0;
  for (int64_t i = 0; i < c.numel(); ++i) sum += c.data_ptr<float>()[i];
  std::printf("12. sum of add(a, a) = %g\n", sum);
}
