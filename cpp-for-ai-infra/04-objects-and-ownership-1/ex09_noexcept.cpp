#include <cstdio>
#include <vector>

struct Good {
  Good() {}
  Good(const Good&)     { std::printf("copy "); }
  Good(Good&&) noexcept { std::printf("move "); }
};
struct Bad {
  Bad() {}
  Bad(const Bad&) { std::printf("copy "); }
  Bad(Bad&&)      { std::printf("move "); }     // 少了 noexcept
};

template <class T>
void grow() {
  std::vector<T> v(2);
  v.reserve(4);            // 换一块更大的内存，两个旧元素要搬过去
  std::printf("\n");
}

int main() {
  grow<Good>();
  grow<Bad>();
}
