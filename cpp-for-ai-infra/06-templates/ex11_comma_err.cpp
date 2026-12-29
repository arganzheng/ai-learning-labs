#include <utility>
#define RUN(BODY) BODY()

int main() {
  RUN([&] { std::pair<int, int> p{1, 2}; (void)p; });
}
