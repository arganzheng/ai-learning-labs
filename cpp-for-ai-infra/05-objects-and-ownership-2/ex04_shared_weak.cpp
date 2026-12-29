#include <cstdio>
#include <memory>

struct Node {
  ~Node() { std::printf("~Node\n"); }
};

int main() {
  auto a = std::make_shared<Node>();
  std::printf("count = %ld\n", a.use_count());
  {
    auto b = a;
    std::printf("count = %ld\n", a.use_count());
  }
  std::weak_ptr<Node> w = a;
  std::printf("count = %ld, expired = %d\n", a.use_count(), w.expired());
  a.reset();
  std::printf("expired = %d, lock() is empty: %d\n", w.expired(), w.lock() == nullptr);
}
