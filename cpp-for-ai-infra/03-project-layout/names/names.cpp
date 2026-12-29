#include <cstdio>

namespace low { int size() { return 1; }  int ones() { return 10; } }
namespace mid { using namespace low; }
namespace top { using namespace mid;      int ones() { return 30; } }

int main() {
  std::printf("%d %d\n", top::size(), top::ones());
}
