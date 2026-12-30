// minic10/core/TensorImpl.h：对照 c10/core/TensorImpl.h
#pragma once
#include <cstdint>
#include <utility>
#include <vector>
#include "minic10/core/DispatchKey.h"
#include "minic10/core/ScalarType.h"
#include "minic10/core/StorageImpl.h"
#include "minic10/macros/Export.h"
#include "minic10/util/ArrayRef.h"
#include "minic10/util/intrusive_ptr.h"

namespace minic10 {

// 形状、dtype，加上对数据的一个引用
class MINI_API TensorImpl : public intrusive_ptr_target {
  intrusive_ptr<StorageImpl> storage_;
  std::vector<int64_t> sizes_;          // 自己拥有一份；对外只给视图
  ScalarType dtype_;
  DispatchKey key_;                     // 这个 tensor 归哪个后端

 public:
  TensorImpl(intrusive_ptr<StorageImpl> storage, IntArrayRef sizes, ScalarType dtype,
             DispatchKey key)
      : storage_(std::move(storage)), sizes_(sizes.vec()), dtype_(dtype), key_(key) {}

  IntArrayRef sizes() const { return sizes_; }
  ScalarType dtype() const { return dtype_; }
  DispatchKey key() const { return key_; }
  void* data() const { return storage_.defined() ? storage_->data() : nullptr; }   // Meta 没有数据
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t s : sizes_) n *= s;
    return n;
  }
};

}  // namespace minic10
