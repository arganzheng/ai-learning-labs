cmake_minimum_required(VERSION 3.18)
project(minic10 CXX)

# ---- 1. 整个工程的设置 ----
set(CMAKE_CXX_STANDARD 20)                 # 与 PyTorch v2.14.0 一致
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)      # 生成 compile_commands.json，给 clangd 用
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Debug / Release / RelWithDebInfo" FORCE)
endif()

option(BUILD_PYTHON "Build the Python module" OFF)
option(WERROR "Treat warnings as errors" OFF)
option(USE_ASAN "Build with AddressSanitizer and UBSan" OFF)

# 要在所有目标之前：库和程序都得带上同样的选项
if(USE_ASAN)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()

# ---- 2. 库 ----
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
target_include_directories(minic10 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
find_package(Threads REQUIRED)
target_link_libraries(minic10 PUBLIC Threads::Threads)

# PRIVATE：只管编 minic10 自己，不传给链接它的目标
target_compile_options(minic10 PRIVATE -Wall -Wextra -fvisibility=hidden)
if(WERROR)
  target_compile_options(minic10 PRIVATE -Werror)
endif()

# ---- 3. 示例程序 ----
add_executable(demo examples/demo.cpp)
target_link_libraries(demo PRIVATE minic10)

add_executable(use_after_free examples/use_after_free.cpp)   # 故意写错的程序
target_link_libraries(use_after_free PRIVATE minic10)
add_executable(keep_alive examples/keep_alive.cpp)           # 改好的版本
target_link_libraries(keep_alive PRIVATE minic10)

# ---- 4. Python 模块 ----
if(BUILD_PYTHON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_minic10 python/minic10_python.cpp)
  target_link_libraries(_minic10 PRIVATE minic10)
endif()
