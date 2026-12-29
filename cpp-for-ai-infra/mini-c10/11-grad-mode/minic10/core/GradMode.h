// minic10/core/GradMode.h：对照 c10/core/GradMode.h
#pragma once
#include "minic10/macros/Export.h"

namespace minic10 {

// 每个线程一份的开关，默认开
struct MINI_API GradMode {
  static bool is_enabled();
  static void set_enabled(bool enabled);
};

// 守卫：构造时记下旧值、关掉；析构时恢复旧值（不是写成 true，这样才能嵌套）
class NoGradGuard {
  bool prev_;

 public:
  NoGradGuard() : prev_(GradMode::is_enabled()) { GradMode::set_enabled(false); }
  ~NoGradGuard() { GradMode::set_enabled(prev_); }
  NoGradGuard(const NoGradGuard&) = delete;
  NoGradGuard& operator=(const NoGradGuard&) = delete;
};

}  // namespace minic10
