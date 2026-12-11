cmake_minimum_required(VERSION 3.21)
project(LarpBench CXX)

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "larp_bench is x64 only")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

add_library(larp_bench SHARED src/larp_bench.cpp)
target_include_directories(larp_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/sdk/inc")
target_link_libraries(larp_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/sdk/lib/ViceHook.lib")
set_target_properties(larp_bench PROPERTIES SUFFIX ".asi")
target_compile_options(larp_bench PRIVATE /W4 /bigobj)
