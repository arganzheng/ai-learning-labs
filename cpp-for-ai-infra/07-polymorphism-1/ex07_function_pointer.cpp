#include <cstdio>

int add(int a, int b) { return a + b; }
int mul(int a, int b) { return a * b; }

using BinOp = int (*)(int, int);      // 从 (*) 往外读：指针，指向 (int, int) 返回 int 的函数

int main() {
  int (*p)(int, int) = &add;          // 不用别名的写法
  std::printf("%d\n", p(3, 4));

  BinOp table[2] = {&add, &mul};      // 签名相同，能放进一个数组
  for (BinOp f : table) std::printf("%d\n", f(3, 4));
  std::printf("sizeof(BinOp)=%zu\n", sizeof(BinOp));
}
