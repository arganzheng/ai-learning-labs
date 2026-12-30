#include <cstdio>
#include <vector>

template <typename T>
struct Describe {                      // 主模板：一般情况
  static void print() { std::printf("a value\n"); }
};
template <typename T>
struct Describe<T*> {                  // 偏特化：T 是什么都行，但必须是指针
  static void print() { std::printf("a pointer to "); Describe<T>::print(); }
};
template <typename T>
struct Describe<std::vector<T>> {      // 偏特化：元素类型不限的 vector
  static void print() { std::printf("a vector of "); Describe<T>::print(); }
};

int main() {
  Describe<float>::print();
  Describe<float*>::print();
  Describe<std::vector<float*>>::print();
}
