#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>

int news = 0;                                     // 数一数堆分配了几次
void* operator new(size_t n) { ++news; return std::malloc(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

int add_ten(int x) { return x + 10; }

int main() {
  int n = 10;
  std::function<int(int)> f = add_ten;            // 普通函数
  std::printf("%d\n", f(1));
  f = [n](int x) { return x + n; };               // 带捕获的 lambda，还是同一个变量
  std::printf("%d, news=%d\n", f(1), news);

  double big[16] = {10};                          // 捕获 128 字节
  f = [big](int x) { return x + static_cast<int>(big[0]); };
  std::printf("%d, news=%d\n", f(1), news);

  f = nullptr;
  try { f(1); } catch (const std::bad_function_call&) { std::printf("bad_function_call\n"); }
}
