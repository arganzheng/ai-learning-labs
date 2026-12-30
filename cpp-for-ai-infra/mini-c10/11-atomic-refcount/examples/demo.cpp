// examples/demo.cpp：8 个线程同时拷贝同一个 Tensor
#include <cstdio>
#include <thread>
#include <vector>
#include "minic10/core/Tensor.h"

using namespace minic10;

int main() {
  Tensor t = empty({2, 3}, ScalarType::Float);
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([&t] {
      for (int k = 0; k < 100000; ++k) Tensor copy = t;   // +1，再 -1
    });
  }
  for (std::thread& th : threads) th.join();
  std::printf("use_count after 800000 copies = %zu\n", t.use_count());
}
