// warnings.cpp：每个函数触发 PyTorch 升级成错误的一种警告
#include <cstdio>
#include <string>
#include <vector>

int sign(int x) {            // -Wreturn-type：x == 0 时没有返回值
  if (x > 0) return 1;
  if (x < 0) return -1;
}

struct Base {                // -Wnon-virtual-dtor：有虚函数，析构函数却不是虚的
  virtual void run();
};

int flip(bool b) {           // -Wbool-operation：~ 是按位取反，~true 是 -2，仍然为真
  return ~b;
}

size_t total(const std::vector<std::string>& v) {
  size_t n = 0;
  for (const std::string s : v) n += s.size();   // -Wrange-loop-construct：每一轮拷贝一个 string
  return n;
}

void show(long n) {
  std::printf("%d\n", n);    // -Wformat：long 要用 %ld
}
