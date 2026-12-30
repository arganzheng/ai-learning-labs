// 登记表：查的多，改的少。读写锁让几个线程同时查
#include <atomic>
#include <cstdio>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>

std::map<std::string, int> registry;     // 名字 -> 通信组编号
std::shared_mutex m;                     // 保护 registry
std::atomic<int> inside{0};

void add(const std::string& name, int id) {
  std::unique_lock lock(m);              // 写：独占
  registry[name] = id;
}

int find(const std::string& name) {
  std::shared_lock lock(m);              // 读：可以和别的读同时进来
  ++inside;
  while (inside < 2) {}                  // 等另一个读者也进来；换成 std::mutex 会永远等下去
  return registry.at(name);
}

int main() {
  add("dp", 0);
  add("tp", 1);
  int a = -1, b = -1;
  std::thread r1([&] { a = find("dp"); });
  std::thread r2([&] { b = find("tp"); });
  r1.join();
  r2.join();
  std::printf("both readers were inside: dp=%d tp=%d\n", a, b);

  std::shared_lock reading(m);           // 还有人在读
  std::thread w([] { std::printf("writer can enter: %d\n", m.try_lock()); });
  w.join();
}
