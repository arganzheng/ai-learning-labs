#include <cstdio>
#include <string>
#include <utility>

struct Tracer {
  std::string name;
  Tracer(std::string n) : name(n)              { std::printf("make    %s\n", name.c_str()); }
  Tracer(const Tracer& o) : name(o.name + "'") { std::printf("copy    %s\n", name.c_str()); }
  Tracer(Tracer&& o) noexcept : name(std::move(o.name)) {
    o.name = "(empty)";
    std::printf("move    %s\n", name.c_str());
  }
  ~Tracer()                                    { std::printf("destroy %s\n", name.c_str()); }
};

void take(const Tracer&) { std::printf("  take(const Tracer&)\n"); }
void take(Tracer&&)      { std::printf("  take(Tracer&&)\n"); }

int main() {
  Tracer a("a");
  take(a);
  take(Tracer("tmp"));
  take(std::move(a));
  std::printf("a is still %s\n", a.name.c_str());
  Tracer b = std::move(a);
  std::printf("a is now %s\n", a.name.c_str());
}
