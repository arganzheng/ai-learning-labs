#include <cstdio>
#include <cstdlib>
#include <memory>

void my_free(void* p) { std::printf("my_free\n"); std::free(p); }

int main() {
  std::unique_ptr<int> a = std::make_unique<int>(7);
  std::unique_ptr<int> b = std::move(a);
  std::printf("a is empty: %d, *b = %d\n", a == nullptr, *b);

  std::unique_ptr<void, void (*)(void*)> m(std::malloc(16), &my_free);
  std::printf("end of main\n");
}
