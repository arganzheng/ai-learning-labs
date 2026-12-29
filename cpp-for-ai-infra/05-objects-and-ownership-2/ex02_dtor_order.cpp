#include <cstdio>

struct Tag {
  const char* n;
  Tag(const char* s) : n(s) {}
  ~Tag() { std::printf("  member %s\n", n); }
};
struct Base            { Tag x{"x"};             ~Base()    { std::printf("~Base\n"); } };
struct Derived : Base  { Tag y{"y"}; Tag z{"z"}; ~Derived() { std::printf("~Derived\n"); } };

int main() { Derived d; }
