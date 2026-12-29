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

Tracer make()       { Tracer t("t1"); return t; }
Tracer make_moved() { Tracer t("t2"); return std::move(t); }

int main() {
  Tracer x = make();
  std::printf("--\n");
  Tracer y = make_moved();
  std::printf("--\n");
}
