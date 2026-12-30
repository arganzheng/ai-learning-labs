#include <cstdio>
#define SQ_BAD(x) x * x
#define SQ(x) ((x) * (x))
int main() {
  std::printf("%d %d\n", SQ_BAD(1 + 2), SQ(1 + 2));
}
