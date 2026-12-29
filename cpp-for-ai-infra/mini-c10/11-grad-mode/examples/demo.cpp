// examples/demo.cpp：守卫只影响自己的线程，离开作用域就恢复
#include <cstdio>
#include <stdexcept>
#include <thread>
#include "minic10/core/GradMode.h"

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
}
