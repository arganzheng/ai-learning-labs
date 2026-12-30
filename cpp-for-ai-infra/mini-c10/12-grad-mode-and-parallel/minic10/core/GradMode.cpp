// minic10/core/GradMode.cpp
#include "minic10/core/GradMode.h"

namespace minic10 {

// 变量放在 .cpp 里：整个进程只有这一处定义，库和程序看到的是同一个
static thread_local bool grad_enabled = true;

bool GradMode::is_enabled() { return grad_enabled; }
void GradMode::set_enabled(bool enabled) { grad_enabled = enabled; }

}  // namespace minic10
