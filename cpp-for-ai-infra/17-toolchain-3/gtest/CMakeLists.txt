cmake_minimum_required(VERSION 3.18)
project(add CXX)
set(CMAKE_CXX_STANDARD 20)
include(FetchContent)
FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz)
FetchContent_MakeAvailable(googletest)

add_library(add add.cpp)
target_include_directories(add PUBLIC .)

enable_testing()
add_executable(add_test add_test.cpp)
target_link_libraries(add_test PRIVATE add GTest::gtest_main)
add_test(NAME add_test COMMAND add_test)

add_executable(more_test more_test.cpp)
target_link_libraries(more_test PRIVATE GTest::gtest_main)
add_library(comma OBJECT EXCLUDE_FROM_ALL comma.cpp)
target_link_libraries(comma PRIVATE GTest::gtest)
