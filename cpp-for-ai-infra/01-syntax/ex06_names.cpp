#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace mini {
template <class T>
T scale(T x, double k) { return static_cast<T>(x * k); }
}  // namespace mini

using Shape = std::vector<int>;      // 给一个长名字起别名

int main() {
  Shape shape{2, 3, 4};              // 装 int 的 vector
  int numel = 1;
  for (int s : shape) numel *= s;    // 依次取出每个元素
  std::printf("numel = %d\n", numel);

  std::printf("%g %d\n", mini::scale<float>(3, 0.5), mini::scale<int>(3, 0.5));

  std::unordered_map<std::string, int> bytes{{"float", 4}};
  auto it = bytes.find("float");     // 类型很长，让编译器推导
  std::printf("%s: %d bytes\n", it->first.c_str(), it->second);
  for (const auto& [name, size] : bytes) std::printf("%s: %d bytes\n", name.c_str(), size);
}
