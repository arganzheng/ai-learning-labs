#include <cstdio>
#include <cstdlib>

// 条件不成立就打印原文和行号，然后退出
#define CHECK(cond)                                      \
  if (!(cond)) {                                         \
    std::printf("line %d: %s failed\n", __LINE__, #cond); \
    std::exit(1);                                        \
  }

int main() {
  double alpha = 2.7;
  std::printf("%d\n", static_cast<int>(alpha));          // 转换数值：小数部分丢掉

  float f = 1.0f;
  unsigned char* bytes = reinterpret_cast<unsigned char*>(&f);   // 不转换，把同一块内存当成 4 个字节看
  std::printf("%02x %02x %02x %02x\n", bytes[0], bytes[1], bytes[2], bytes[3]);

  int size = 3;
  CHECK(size > 0);
  CHECK(size == 4);
  std::printf("never printed\n");
}
