#include <cstdio>
#include <cstdlib>

int main(int argc, char**) {
  int* n = static_cast<int*>(std::malloc(sizeof(int)));
  if (argc > 1) *n = 1;
  std::printf("%s\n", *n > 0 ? "positive" : "not positive");   // 没有参数时，*n 从没写过
}
