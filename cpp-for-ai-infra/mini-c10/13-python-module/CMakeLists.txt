cmake_minimum_required(VERSION 3.18)
project(minic10 CXX)

set(CMAKE_CXX_STANDARD 20)            # 与 PyTorch v2.14.0 一致
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 库：libminic10.so（macOS 上是 libminic10.dylib）
add_library(minic10 SHARED
  minic10/core/Version.cpp
  minic10/util/Exception.cpp
  minic10/core/Allocator.cpp
  minic10/core/Tensor.cpp
  minic10/core/GradMode.cpp
  minic10/dispatch/Dispatcher.cpp
  minic10/Parallel.cpp
  minic10/ops/ops.cpp
  minic10/ops/RegisterSchema.cpp
  minic10/ops/add.cpp
  minic10/ops/mul.cpp
)
# PUBLIC：链接 minic10 的目标也得到这个头文件目录
target_include_directories(minic10 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# 库里的符号默认不给外面用，标了 MINI_API 的才导出
target_compile_options(minic10 PRIVATE -Wall -Wextra -fvisibility=hidden)

# std::thread 要用。PUBLIC：链接 minic10 的目标也得到它
find_package(Threads REQUIRED)
target_link_libraries(minic10 PUBLIC Threads::Threads)

# Python 模块：_minic10.*.so，链接上面的库
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_minic10 python/minic10_python.cpp)
target_link_libraries(_minic10 PRIVATE minic10)
