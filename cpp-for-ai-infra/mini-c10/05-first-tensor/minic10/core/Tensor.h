// minic10/core/Tensor.h：对照 aten/src/ATen/core/TensorBase.h
#pragma once
#include <cstdint>
#include <utility>
#include <vector>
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

  const std::vector<int64_t>& sizes() const { return impl_->sizes(); }
  ScalarType dtype() const { return impl_->dtype(); }
  int64_t numel() const { return impl_->numel(); }
  float* data() const { return static_cast<float*>(impl_->data()); }   // 先只支持 float
};

Tensor empty(std::vector<int64_t> sizes, ScalarType dtype);

}  // namespace minic10
