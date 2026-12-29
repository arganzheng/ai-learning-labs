cmake_minimum_required(VERSION 3.25)
project(layers CXX)
set(CMAKE_CXX_STANDARD 20)

option(KEEP_UNUSED_LIBS "keep libraries no symbol is used from" ON)
if(LINUX AND KEEP_UNUSED_LIBS)
  add_link_options(-Wl,--no-as-needed)
endif()

add_library(base SHARED base/device.cpp)
target_include_directories(base PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_library(core SHARED ops/add.cpp front/engine.cpp)
target_link_libraries(core PUBLIC base)

file(WRITE ${CMAKE_BINARY_DIR}/empty.cpp "")
add_library(shell SHARED ${CMAKE_BINARY_DIR}/empty.cpp)
target_link_libraries(shell PUBLIC core)

add_library(binding SHARED front/bind.cpp)
target_include_directories(binding PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(binding PRIVATE shell)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE binding)
