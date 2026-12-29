cmake_minimum_required(VERSION 3.25)
project(layers CXX)
set(CMAKE_CXX_STANDARD 20)

add_library(base SHARED base/device.cpp)
target_include_directories(base PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_library(core SHARED ops/add.cpp front/engine.cpp)
target_link_libraries(core PUBLIC base)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE core)
