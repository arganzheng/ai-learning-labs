// 浮点版的 std::from_chars 在 libstdc++.so 里，GCC 11 才有
#include <charconv>
#include <string_view>

double parse(std::string_view s) {
  double v = 0;
  std::from_chars(s.data(), s.data() + s.size(), v);
  return v;
}
