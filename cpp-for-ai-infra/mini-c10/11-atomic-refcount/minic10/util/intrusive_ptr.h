// minic10/util/intrusive_ptr.h：对照 c10/util/intrusive_ptr.h
#pragma once
#include <atomic>
#include <cstddef>
#include <utility>
#include "minic10/macros/Export.h"

namespace minic10 {

// 计数住在对象里：想被 intrusive_ptr 管理，就继承它。
class MINI_API intrusive_ptr_target {
  template <class T>
  friend class intrusive_ptr;          // 只有 intrusive_ptr 能改计数

  mutable std::atomic<size_t> refcount_{0};

 public:
  intrusive_ptr_target() = default;
  virtual ~intrusive_ptr_target() = default;   // 通过基类指针 delete 时，也能调到子类的析构函数
  // 被管理的对象不许拷贝：计数属于这块内存，不属于里面的值
  intrusive_ptr_target(const intrusive_ptr_target&) = delete;
  intrusive_ptr_target& operator=(const intrusive_ptr_target&) = delete;
};

template <class T>
class intrusive_ptr {
  T* target_ = nullptr;

  void retain() {
    // 手里已经有一个引用，对象不会消失，只要加得准：relaxed 就够
    if (target_) target_->refcount_.fetch_add(1, std::memory_order_relaxed);
  }
  void drop() {
    // 最后减到 0 的线程要 delete，必须看得到别的线程之前的写入：acq_rel
    if (target_ && target_->refcount_.fetch_sub(1, std::memory_order_acq_rel) == 1) delete target_;
    target_ = nullptr;
  }

 public:
  intrusive_ptr() = default;
  ~intrusive_ptr() { drop(); }

  // 拷贝：两个指针指向同一个对象，计数 +1
  intrusive_ptr(const intrusive_ptr& rhs) : target_(rhs.target_) { retain(); }
  // 移动：把指针搬过来，计数不变
  intrusive_ptr(intrusive_ptr&& rhs) noexcept : target_(rhs.target_) { rhs.target_ = nullptr; }
  // 赋值：参数按值传进来，已经拷贝或移动好了；交换之后，旧对象由 rhs 的析构函数放掉
  intrusive_ptr& operator=(intrusive_ptr rhs) noexcept {
    std::swap(target_, rhs.target_);
    return *this;
  }

  T* get() const { return target_; }
  T* operator->() const { return target_; }
  T& operator*() const { return *target_; }
  bool defined() const { return target_ != nullptr; }
  size_t use_count() const { return target_ ? target_->refcount_.load() : 0; }

  template <class... Args>
  static intrusive_ptr make(Args&&... args) {
    intrusive_ptr p;
    p.target_ = new T(std::forward<Args>(args)...);
    p.retain();
    return p;
  }

  // 与裸指针互转（进阶）：release 交出所有权，reclaim 接回来，计数都不变
  T* release() {
    T* p = target_;
    target_ = nullptr;
    return p;
  }
  static intrusive_ptr reclaim(T* owned) {
    intrusive_ptr p;
    p.target_ = owned;
    return p;
  }
};

// make_intrusive<T>(参数...)：new 一个 T，计数从 1 开始
template <class T, class... Args>
intrusive_ptr<T> make_intrusive(Args&&... args) {
  return intrusive_ptr<T>::make(std::forward<Args>(args)...);
}

}  // namespace minic10
