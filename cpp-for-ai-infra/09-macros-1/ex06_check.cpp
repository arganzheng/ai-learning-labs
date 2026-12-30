#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>

template <class... Args>
std::string str(const Args&... args) {           // 用 << 把所有参数拼起来
  std::ostringstream ss;
  (ss << ... << args);
  return ss.str();
}

#define CHECK(cond, ...)                                                        \
  if (!(cond)) {                                                                \
    throw std::runtime_error(str("check failed: " #cond " at line ", __LINE__,  \
                                 ": ", __VA_ARGS__));                           \
  }

int calls = 0;
int count() { return ++calls; }

void f(int x) {
  CHECK(x > 0, "got ", x, ", count ", count());
}

int main() {
  f(1);
  std::printf("f(1) ok, calls=%d\n", calls);
  try { f(-3); } catch (const std::exception& e) { std::printf("%s\n", e.what()); }
}
