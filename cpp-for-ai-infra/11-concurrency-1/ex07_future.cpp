// 从另一个线程拿回结果，或者拿回异常
#include <chrono>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <thread>
#include <utility>

std::future<int> square(int x) {
  std::promise<int> promise;
  std::future<int> future = promise.get_future();
  std::thread worker([promise = std::move(promise), x]() mutable {
    try {
      if (x < 0) throw std::invalid_argument("x is negative");
      promise.set_value(x * x);                          // 交结果
    } catch (...) {
      promise.set_exception(std::current_exception());   // 交异常
    }
  });
  worker.detach();                       // 不等它，结果从 future 拿
  return future;
}

int main() {
  std::printf("%d\n", square(7).get());  // get()：没好就等，好了就取走
  try {
    square(-1).get();                    // 异常在这里重新抛出
  } catch (const std::exception& e) {
    std::printf("caught in main: %s\n", e.what());
  }

  std::promise<int> never;               // 没有人会给它结果
  std::future<int> f = never.get_future();
  bool timeout = f.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout;
  std::printf("timeout: %d\n", timeout);
}
