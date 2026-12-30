#include <cstdio>
#include <thread>

int main() {
  std::thread t([] {});
  std::puts("end of main");
  std::fflush(stdout);
}                                        // t 在这里析构，还没有 join
