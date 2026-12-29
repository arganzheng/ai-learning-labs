// 故意编不过：忘了 #include <vector>
#include <cstdio>

int main() {
  std::vector<int> v;
  v.push_back(1);
  std::printf("%d\n", v[0]);
}
