cmake_minimum_required(VERSION 3.24)

# Set the default before project() initializes CUDA architecture detection.
# Override with -DCMAKE_CUDA_ARCHITECTURES=89, for example.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(cuda_mc_pricer VERSION 0.2.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

add_library(qmc_flags INTERFACE)

target_compile_options(qmc_flags INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wextra>
)

add_library(qmc STATIC
  src/black_scholes.cpp
  src/pricer.cu
)

target_include_directories(qmc
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(qmc
  PUBLIC CUDA::cudart CUDA::curand
  PRIVATE qmc_flags
)

add_executable(mc_pricer src/main.cpp)
target_link_libraries(mc_pricer PRIVATE qmc qmc_flags)

add_executable(mc_benchmark benchmarks/benchmark.cu)
target_link_libraries(mc_benchmark PRIVATE qmc qmc_flags)

include(CTest)

if(BUILD_TESTING)
  include(FetchContent)

  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.17.0
    GIT_SHALLOW TRUE
  )

  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  add_executable(test_european
    tests/test_european.cpp
    tests/test_phase2.cpp
  )

  target_link_libraries(test_european
    PRIVATE qmc qmc_flags GTest::gtest_main
  )

  include(GoogleTest)
  gtest_discover_tests(test_european)
endif()
