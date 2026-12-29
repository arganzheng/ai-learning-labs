#include <memory>

int main() {
  std::unique_ptr<int> a(new int(7));
  std::unique_ptr<int> b = a;
}
