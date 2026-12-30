// minic10/core/Allocator.h：对照 c10/core/Allocator.h
#pragma once
#include <cstddef>
#include <memory>
#include "minic10/macros/Export.h"

namespace minic10 {

// 删除器：一个函数的地址，这个函数知道怎么归还这块内存
using DeleterFn = void (*)(void*);

// DataPtr：一块内存和它的删除器。它是这块内存唯一的主人，只能移动，不能拷贝。
class DataPtr {
  std::unique_ptr<void, DeleterFn> ptr_;

 public:
  DataPtr(void* data, DeleterFn deleter) : ptr_(data, deleter) {}
  void* get() const { return ptr_.get(); }
};

MINI_API DataPtr cpu_allocate(size_t nbytes);

}  // namespace minic10
