#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

class ThreadPool {
  std::queue<std::function<void()>> tasks_;
  bool stop_ = false;
  std::mutex mutex_;                     // 保护上面两个
  std::condition_variable cv_;
  std::vector<std::thread> threads_;

  void loop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      cv_.wait(lock, [&] { return !tasks_.empty() || stop_; });
      if (tasks_.empty()) return;        // 醒来是因为 stop_
      std::function<void()> task = std::move(tasks_.front());
      tasks_.pop();
      lock.unlock();                     // 执行任务时不持有锁
      task();
      lock.lock();
    }
  }

 public:
  explicit ThreadPool(int n) {
    for (int i = 0; i < n; ++i) threads_.emplace_back([this] { loop(); });
  }
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();                    // 叫醒所有线程
    for (std::thread& t : threads_) t.join();
  }
  void run(std::function<void()> task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      tasks_.push(std::move(task));
    }
    cv_.notify_one();                    // 叫醒一个
  }
};

int main() {
  std::atomic<int> sum{0};
  {
    ThreadPool pool(2);
    for (int i = 1; i <= 100; ++i) pool.run([&sum, i] { sum += i; });
  }                                      // 析构：做完剩下的任务，等线程结束
  std::printf("sum=%d\n", sum.load());
}
