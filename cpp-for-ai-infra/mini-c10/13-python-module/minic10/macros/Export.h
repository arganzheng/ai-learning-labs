// minic10/macros/Export.h：对照 c10/macros/Export.h
#pragma once

// 整个库用 -fvisibility=hidden 编译，只有标了 MINI_API 的才给库外用
#define MINI_API __attribute__((visibility("default")))
