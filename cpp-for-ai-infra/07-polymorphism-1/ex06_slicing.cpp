#include <cstdio>

struct Shape { virtual ~Shape() = default; virtual const char* name() const { return "Shape"; } };
struct Circle : Shape { double r = 1; const char* name() const override { return "Circle"; } };

void by_value(Shape s)      { std::printf("by_value: %s\n", s.name()); }
void by_ref(const Shape& s) { std::printf("by_ref: %s\n", s.name()); }

int main() {
  Circle c;
  by_value(c);
  by_ref(c);
}
