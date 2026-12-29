// minic10/core/Tensor.h：对照 aten/src/ATen/core/TensorBase.h
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include "minic10/core/TensorImpl.h"

namespace minic10 {

// Tensor 是句柄：唯一的成员是一个 intrusive_ptr。
// 拷贝 Tensor = 拷贝一个指针，计数 +1，不拷贝数据。
// 拷贝、移动、析构都由 impl_ 自己处理，这里一个都不用写（Rule of Zero）。
class Tensor {
  intrusive_ptr<TensorImpl> impl_;

 public:
  Tensor() = default;                  // 空句柄，不指向任何 TensorImpl
  explicit Tensor(intrusive_ptr<TensorImpl> impl) : impl_(std::move(impl)) {}

  bool defined() const { return impl_.defined(); }
  size_t use_count() const { return impl_.use_count(); }
  bool is_same(const Tensor& other) const { return impl_.get() == other.impl_.get(); }

  IntArrayRef sizes() const { return impl_->sizes(); }
  ScalarType dtype() const { return impl_->dtype(); }
  DispatchKey key() const { return impl_->key(); }
  int64_t numel() const { return impl_->numel(); }

  // 调用时要写出类型：t.data_ptr<float>()。类型和 dtype 对不上就抛异常。
  template <class T>
  T* data_ptr() const {
    if (dtype() != CppTypeToScalarType<T>::value) {
      throw std::runtime_error(std::string("expected ") + toString(CppTypeToScalarType<T>::value) +
                               " but found " + toString(dtype()));
    }
    return static_cast<T*>(impl_->data());
  }
};

Tensor empty(IntArrayRef sizes, ScalarType dtype);
Tensor empty_meta(IntArrayRef sizes, ScalarType dtype);   // 只有形状和 dtype，没有数据

}  // namespace minic10
