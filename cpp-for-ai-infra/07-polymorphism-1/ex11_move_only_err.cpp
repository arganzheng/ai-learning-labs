#include <functional>
#include <memory>
int main() {
  auto p = std::make_unique<int>(1);
  std::function<int()> f = [p = std::move(p)] { return *p; };
}
