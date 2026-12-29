// minic10/Parallel.cpp
#include "minic10/Parallel.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace minic10 {
namespace {

std::atomic<int> num_threads{static_cast<int>(std::max(1u, std::thread::hardware_concurrency()))};
thread_local bool in_region = false;

// 对照 c10::ParallelGuard：恢复旧值，嵌套时才不会提前清掉
struct RegionGuard {
  bool prev = in_region;
  RegionGuard() { in_region = true; }
  ~RegionGuard() { in_region = prev; }
};

}  // namespace

int get_num_threads() { return num_threads; }
void set_num_threads(int n) { num_threads = n; }
bool in_parallel_region() { return in_region; }

void parallel_for(int64_t begin, int64_t end, int64_t grain_size,
                  const std::function<void(int64_t, int64_t)>& f) {
  const int64_t n = end - begin;
  if (n <= 0) return;
  // 最多切成多少块：每块不少于 grain_size，块数不超过线程数
  const int64_t grain = std::max<int64_t>(grain_size, 1);
  const int64_t chunks = in_region ? 1 : std::min<int64_t>(get_num_threads(), (n + grain - 1) / grain);
  const int64_t size = (n + chunks - 1) / chunks;

  std::mutex mutex;                  // 保护下面的 error
  std::exception_ptr error;
  auto run = [&](int64_t b) {
    RegionGuard guard;
    try {
      f(b, std::min(b + size, end));
    } catch (...) {                  // 异常不能跑出线程，否则整个进程被终止
      std::lock_guard<std::mutex> lock(mutex);
      if (!error) error = std::current_exception();
    }
  };

  std::vector<std::thread> workers;
  for (int64_t b = begin + size; b < end; b += size) workers.emplace_back(run, b);
  run(begin);                        // 第 0 块由调用线程自己跑
  for (std::thread& t : workers) t.join();
  if (error) std::rethrow_exception(error);
}

}  // namespace minic10
