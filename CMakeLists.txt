cmake_minimum_required(VERSION 3.16)
project(yoke VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_executable(yoke src/main.cpp)
target_include_directories(yoke PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(yoke PRIVATE OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    target_compile_options(yoke PRIVATE /O2 /arch:AVX2 /EHsc /W3)
else()
    target_compile_options(yoke PRIVATE -O3 -mavx2 -mfma -Wall -Wextra -Wno-unused-parameter)
endif()

if(WIN32)
    target_link_libraries(yoke PRIVATE psapi ws2_32)
endif()
