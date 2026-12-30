#include <cstdio>
#include <cstdlib>

int main() {
  char* p = static_cast<char*>(std::malloc(13));
  p[13] = 1;                    // 只有 p[0] 到 p[12]
  std::printf("done\n");
  std::free(p);
}
