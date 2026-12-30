#include <cstdio>
#include <stdexcept>

struct File {
  ~File() { throw std::runtime_error("close failed"); }   // 析构函数默认是 noexcept
};

int main() {
  std::setbuf(stdout, nullptr);
  try {
    File f;
    std::printf("using f\n");
  } catch (const std::exception& e) {
    std::printf("caught %s\n", e.what());                 // 走不到这里
  }
}
