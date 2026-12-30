#include <cstdio>
#include <mutex>
#include <thread>

struct Table { Table() { std::printf("Table()\n"); } };
Table& table() { static Table t; return t; }     // 造一个对象，只造一次

std::once_flag flag;
void load() { std::printf("load()\n"); }         // 跑一个函数，只跑一次

void work() {
  table();
  std::call_once(flag, load);
}

int main() {
  std::thread a(work), b(work);
  a.join();
  b.join();
}
