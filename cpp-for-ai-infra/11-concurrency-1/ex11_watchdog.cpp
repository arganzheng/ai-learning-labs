// 缩小版的 ProcessGroupNCCL::Watchdog：后台线程盯着每一次通信有没有超时
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <thread>

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

struct Work {
  int id;
  std::shared_ptr<std::atomic<bool>> finished;   // 真实代码里是查询 CUDA event
  Clock::time_point deadline;
};

class Watchdog {
  std::list<Work> works_;
  std::mutex mutex_;                     // 保护 works_
  std::condition_variable cv_;
  std::atomic<bool> stop_{false};
  std::atomic<int> heartbeat_{0};
  std::promise<int> failed_;             // 第一个超时的编号
  bool reported_ = false;                // 只有后台线程用
  std::thread thread_;

  void loop() {
    bool done = false;
    while (!done || !stop_) {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait_for(lock, milliseconds(10), [&] { return stop_.load(); });
      ++heartbeat_;
      for (auto it = works_.begin(); it != works_.end();) {
        if (it->finished->load()) {
          std::printf("work %d finished\n", it->id);
          it = works_.erase(it);
        } else if (Clock::now() > it->deadline) {
          std::printf("work %d timed out\n", it->id);
          if (!reported_) failed_.set_value(it->id);
          reported_ = true;
          it = works_.erase(it);
        } else {
          ++it;
        }
      }
      done = works_.empty();
    }
  }

 public:
  Watchdog() : thread_([this] { loop(); }) {}
  ~Watchdog() {
    stop_ = true;
    cv_.notify_one();
    thread_.join();
  }
  std::shared_ptr<std::atomic<bool>> enqueue(int id) {
    auto finished = std::make_shared<std::atomic<bool>>(false);
    std::lock_guard<std::mutex> lock(mutex_);
    works_.push_back({id, finished, Clock::now() + milliseconds(100)});
    return finished;
  }
  std::future<int> failed() { return failed_.get_future(); }
  int heartbeat() const { return heartbeat_; }
};

int main() {
  Watchdog dog;
  std::future<int> failed = dog.failed();
  *dog.enqueue(1) = true;                // 很快就完成了
  dog.enqueue(2);                        // 有一张卡没来，永远完不成
  std::printf("main sees: work %d failed\n", failed.get());
  std::printf("watchdog is alive: %d\n", dog.heartbeat() > 0);
}
