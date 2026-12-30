#include "registry.h"
int initial() { return 0; }
int num_ops = initial();               // 要运行一段代码才有初值：动态初始化
int& num_ops_fn() {
  static int n = initial();            // 第一次调用时才初始化
  return n;
}
