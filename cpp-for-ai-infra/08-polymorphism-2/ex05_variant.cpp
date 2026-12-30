#include <cstdio>
#include <string>
#include <variant>

using Value = std::variant<int, double, std::string>;

void print(const Value& v) {
  if (const int* p = std::get_if<int>(&v)) std::printf("int %d\n", *p);
  if (const double* p = std::get_if<double>(&v)) std::printf("double %g\n", *p);
  if (const std::string* p = std::get_if<std::string>(&v)) std::printf("string %s\n", p->c_str());
}

int main() {
  Value v = 7;
  print(v);
  v = 1.5;                                       // 换一种类型，旧值先析构
  print(v);
  v = std::string("cpu");
  print(v);
  try {
    std::get<int>(v);
  } catch (const std::bad_variant_access&) {
    std::printf("bad_variant_access, index=%zu\n", v.index());
  }
}
