cmake_minimum_required(VERSION 3.25)
project(layers CXX)
set(CMAKE_CXX_STANDARD 20)

add_library(base SHARED base/device.cpp)
target_include_directories(base PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(app main.cpp)
target_link_libraries(app PRIVATE base)
