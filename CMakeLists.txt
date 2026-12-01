cmake_minimum_required(VERSION 3.24)

# Pass -DCMAKE_CUDA_ARCHITECTURES=86 for an RTX 3090 (the paper's GPU) or 120 for an RTX 5090.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures to build for")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

project(GJP LANGUAGES CXX CUDA)

option(GJP_BUILD_CUDF "Build the cuDF baselines (needs libcudf 26.02, see third_party/prepare_libcudf.sh)" OFF)
option(GJP_BUILD_TOOLS "Build the microbenchmarks that measure the cost-model parameters" ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)

include(cmake/dependencies.cmake)

# GJP: header-only library.
add_library(gjp INTERFACE)
add_library(gjp::gjp ALIAS gjp)
target_include_directories(gjp INTERFACE ${PROJECT_SOURCE_DIR}/include)
target_compile_features(gjp INTERFACE cxx_std_17 cuda_std_17)
target_compile_options(gjp INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
target_link_libraries(gjp INTERFACE cuco_headers CUDA::cublas CUDA::cublasLt)

add_subdirectory(baselines)
add_subdirectory(bench)
if(GJP_BUILD_TOOLS)
    add_subdirectory(tools)
endif()
