// 库的头文件。V2 比 V1 在中间多了一个字段
#pragma once
#include <cstdint>

struct Shape {
  int64_t numel;
#ifdef V2
  int64_t version;
#endif
  int64_t ndim;
  int64_t get_ndim() const { return ndim; }       // 写在类里：内联，编进调用方
};

extern "C" const Shape* make_shape();             // 库导出的两个函数
extern "C" int64_t shape_ndim(const Shape* s);
