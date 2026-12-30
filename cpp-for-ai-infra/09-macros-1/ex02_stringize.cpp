#include <cstdio>
#define STR1(x) #x
#define STR2(x) STR1(x)
#define JOIN1(a, b) a##b
#define JOIN2(a, b) JOIN1(a, b)

int main() {
  std::printf("%s\n", STR1(1 + 2));
  std::printf("%s %s\n", STR1(__LINE__), STR2(__LINE__));
  int JOIN1(count_, a) = 7;                      // count_a
  int JOIN2(line_, __LINE__) = 8;                // line_11
  std::printf("%d %d\n", count_a, line_11);
}
