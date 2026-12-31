#include <utility>

struct Buffer {
  Buffer(float* p, int n) : p_(p), n_(n) {}
  float* begin() { return p_; }
  float* p_;
  int n_;
};

template <typename C>
struct Bad  { using Iter = decltype(C().begin()); };                 // ① 要求 C 有默认构造函数
template <typename C>
struct Good { using Iter = decltype(std::declval<C>().begin()); };   // ② 不要求

Good<Buffer>::Iter a;   // float*
Bad<Buffer>::Iter b;    // 编译失败
int main() {}
