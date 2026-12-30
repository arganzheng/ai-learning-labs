// minic10/Parallel.h：对照 aten/src/ATen/Parallel.h
#pragma once
#include <cstdint>
#include <functional>
#include "minic10/macros/Export.h"

namespace minic10 {

MINI_API int get_num_threads();
MINI_API void set_num_threads(int n);
MINI_API bool in_parallel_region();

// 把 [begin, end) 切成几块，每块调用一次 f(b, e)，全部做完才返回。
// 每块至少 grain_size 个；太小，或者已经在并行区里，就不再开线程。
MINI_API void parallel_for(int64_t begin, int64_t end, int64_t grain_size,
                           const std::function<void(int64_t, int64_t)>& f);

}  // namespace minic10
