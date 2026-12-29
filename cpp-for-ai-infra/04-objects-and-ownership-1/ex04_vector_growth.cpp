#include <cstdio>
#include <vector>

int main() {
  std::vector<int> v = {1, 2, 3};
  int* first = &v[0];
  std::printf("size=%zu capacity=%zu\n", v.size(), v.capacity());
  v.push_back(4);                     // 放不下：换一块更大的内存，旧的那块释放
  std::printf("size=%zu, moved=%d\n", v.size(), first != &v[0]);
  // *first 现在是悬垂的，不能再读
}
