// minic10/core/TensorImpl.h：对照 c10/core/TensorImpl.h
#pragma once
#include <cstdint>
#include <utility>
#include <vector>
#include "minic10/core/ScalarType.h"
#include "minic10/core/StorageImpl.h"
#include "minic10/util/ArrayRef.h"
#include "minic10/util/intrusive_ptr.h"

namespace minic10 {

// 形状、dtype，加上对数据的一个引用
class TensorImpl : public intrusive_ptr_target {
  intrusive_ptr<StorageImpl> storage_;
  std::vector<int64_t> sizes_;          // 自己拥有一份；对外只给视图
  ScalarType dtype_;

 public:
  TensorImpl(intrusive_ptr<StorageImpl> storage, IntArrayRef sizes, ScalarType dtype)
      : storage_(std::move(storage)), sizes_(sizes.vec()), dtype_(dtype) {}

  IntArrayRef sizes() const { return sizes_; }
  ScalarType dtype() const { return dtype_; }
  void* data() const { return storage_->data(); }
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t s : sizes_) n *= s;
    return n;
  }
};

}  // namespace minic10
