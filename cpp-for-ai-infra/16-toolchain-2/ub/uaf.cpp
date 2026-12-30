#include <cstdio>
#include <vector>

int main() {
  std::vector<float> v = {1, 2, 3};
  float* p = v.data();
  v.push_back(4);               // 放不下，换一块内存，旧的释放
  float* other = new float[3]{7, 8, 9};
  std::printf("%g\n", p[0]);
  delete[] other;
}
