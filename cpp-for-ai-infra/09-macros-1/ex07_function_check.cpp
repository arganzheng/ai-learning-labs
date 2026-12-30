#include <cstdio>
#include <stdexcept>
#include <string>

int calls = 0;
std::string describe() { ++calls; return "expensive"; }

void check(bool cond, const std::string& msg) {  // 函数：进来之前参数已经算好了
  if (!cond) throw std::runtime_error(msg + " at line " + std::to_string(__LINE__));
}

int main() {
  check(1 > 0, describe());
  std::printf("calls=%d\n", calls);
  try { check(1 > 2, describe()); } catch (const std::exception& e) { std::printf("%s\n", e.what()); }
}
