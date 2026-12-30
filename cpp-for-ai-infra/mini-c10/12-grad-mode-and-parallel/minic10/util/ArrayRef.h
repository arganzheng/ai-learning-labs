// minic10/util/ArrayRef.h：对照 c10/util/ArrayRef.h
#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace minic10 {

// 一个指针加一个长度。它不拥有数据：按值传参可以，不要存起来。
template <class T>
class ArrayRef {
  const T* data_ = nullptr;
  size_t size_ = 0;

 public:
  ArrayRef() = default;
  ArrayRef(const T* data, size_t size) : data_(data), size_(size) {}
  // 下面两个让 f(vec) 和 f({2, 3}) 都能直接调用 f(ArrayRef)
  ArrayRef(const std::vector<T>& v) : data_(v.data()), size_(v.size()) {}
  // g++ 会提醒：花括号里的数组只活到这条语句结束。直接当参数传没有问题，存成变量就会悬垂
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winit-list-lifetime"
#endif
  ArrayRef(const std::initializer_list<T>& l) : data_(l.begin()), size_(l.size()) {}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

  const T* begin() const { return data_; }
  const T* end() const { return data_ + size_; }
  size_t size() const { return size_; }
  const T& operator[](size_t i) const { return data_[i]; }

  std::vector<T> vec() const { return std::vector<T>(begin(), end()); }   // 需要留下来时，拷一份

  bool operator==(const ArrayRef& rhs) const {
    if (size_ != rhs.size_) return false;
    for (size_t i = 0; i < size_; ++i) {
      if (data_[i] != rhs.data_[i]) return false;
    }
    return true;
  }
};

using IntArrayRef = ArrayRef<int64_t>;

}  // namespace minic10
