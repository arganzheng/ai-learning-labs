cmake_minimum_required(VERSION 3.18)
project(hello_torch CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Torch REQUIRED)

add_executable(hello main.cpp)
target_link_libraries(hello PRIVATE torch)

if(SHOW)   # 看 find_package 之后多了什么
  message(STATUS "Torch_DIR          = ${Torch_DIR}")
  message(STATUS "Torch_VERSION      = ${Torch_VERSION}")
  message(STATUS "TORCH_INCLUDE_DIRS = ${TORCH_INCLUDE_DIRS}")
  message(STATUS "TORCH_LIBRARIES    = ${TORCH_LIBRARIES}")
  message(STATUS "TORCH_CXX_FLAGS    = '${TORCH_CXX_FLAGS}'")
  foreach(t torch torch_library torch_cpu c10)
    get_target_property(type ${t} TYPE)
    get_target_property(loc ${t} IMPORTED_LOCATION_RELEASE)
    get_target_property(deps ${t} INTERFACE_LINK_LIBRARIES)
    get_target_property(opts ${t} INTERFACE_COMPILE_OPTIONS)
    message(STATUS "[${t}] ${type} ${loc}\n     deps=${deps}\n     opts=${opts}")
  endforeach()
endif()
