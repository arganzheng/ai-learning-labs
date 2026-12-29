// minic10/ops/RegisterSchema.cpp：有哪些算子。对照 torchgen 生成的 RegisterSchema.cpp
#include "minic10/library.h"

MINI_LIBRARY(m) {
  m.def("add");
  m.def("mul");
}
