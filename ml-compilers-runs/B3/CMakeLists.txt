cmake_minimum_required(VERSION 3.20)
project(MLIRMulToShiftPlugins LANGUAGES CXX)

find_package(MLIR REQUIRED CONFIG)

add_library(MulToShiftWalk MODULE MulToShiftWalk.cpp)
add_library(MulToShift MODULE MulToShift.cpp)

foreach(plugin IN ITEMS MulToShiftWalk MulToShift)
  target_compile_features(${plugin} PRIVATE cxx_std_17)
  target_include_directories(${plugin} SYSTEM PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
  if(NOT LLVM_ENABLE_RTTI)
    target_compile_options(${plugin} PRIVATE -fno-rtti)
  endif()
  if(NOT LLVM_ENABLE_EH)
    target_compile_options(${plugin} PRIVATE -fno-exceptions)
  endif()
endforeach()
