// minic10/core/StorageImpl.h：对照 c10/core/StorageImpl.h
#pragma once
#include <cstddef>
#include <cstdio>
#include <utility>
#include "minic10/core/Allocator.h"
#include "minic10/util/intrusive_ptr.h"

namespace minic10 {

// 一段内存。多个 TensorImpl 可以共用同一个 StorageImpl（view 就是这样）。
class StorageImpl : public intrusive_ptr_target {
  DataPtr data_;
  size_t nbytes_;

 public:
  StorageImpl(DataPtr data, size_t nbytes) : data_(std::move(data)), nbytes_(nbytes) {}
  ~StorageImpl() override { std::printf("  ~StorageImpl\n"); }   // 之后成员 data_ 自动析构，调删除器

  void* data() const { return data_.get(); }
  size_t nbytes() const { return nbytes_; }
};

}  // namespace minic10
