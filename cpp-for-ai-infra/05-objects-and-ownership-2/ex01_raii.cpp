#include <cstdio>
#include <stdexcept>

struct Guard {
  const char* name;
  explicit Guard(const char* n) : name(n) { std::printf("acquire %s\n", name); }
  ~Guard()                                { std::printf("release %s\n", name); }
  Guard(const Guard&) = delete;
  Guard& operator=(const Guard&) = delete;
};

void work(bool fail) {
  Guard a("a");
  Guard b("b");
  if (fail) throw std::runtime_error("boom");
  std::printf("work done\n");
}

int main() {
  work(false);
  std::printf("--\n");
  try {
    work(true);
  } catch (const std::exception& e) {
    std::printf("caught %s\n", e.what());
  }
}
