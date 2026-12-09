cmake_minimum_required(VERSION 3.24)

project(cuda_mc_pricer VERSION 0.9.0 LANGUAGES CXX)

option(QMC_ENABLE_CUDA "Build CUDA pricing and benchmarks" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
include(FetchContent)

# Random123 v1.14.0, fixed commit.
FetchContent_Declare(random123
  GIT_REPOSITORY https://github.com/DEShawResearch/random123.git
  GIT_TAG 726a093cd9a73f3ec3c8d7a70ff10ed8efec8d13
)

FetchContent_MakeAvailable(random123)

add_library(qmc_flags INTERFACE)

target_compile_options(qmc_flags INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wextra>
)

add_library(qmc_cpu STATIC
  src/black_scholes.cpp
  src/paths.cpp
  src/cpu_pricer.cpp
  src/risk.cpp
  src/tree.cpp
  src/bermudan.cpp
)

target_include_directories(qmc_cpu
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_include_directories(qmc_cpu SYSTEM
  PRIVATE ${random123_SOURCE_DIR}/include
)

target_link_libraries(qmc_cpu
  PUBLIC Threads::Threads
  PRIVATE qmc_flags
)

add_executable(exercise_study benchmarks/exercise_study.cpp)
target_link_libraries(exercise_study PRIVATE qmc_cpu qmc_flags)

add_executable(bermudan_demo src/bermudan_demo.cpp)
target_link_libraries(bermudan_demo PRIVATE qmc_cpu qmc_flags)

add_executable(risk_benchmark benchmarks/risk_benchmark.cpp)
target_link_libraries(risk_benchmark PRIVATE qmc_cpu qmc_flags)

add_executable(path_benchmark benchmarks/path_benchmark.cpp)
target_link_libraries(path_benchmark PRIVATE qmc_cpu qmc_flags)

if(QMC_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()

  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)

  add_library(qmc STATIC
    src/pricer.cu
    src/path_pricer.cu
    src/risk.cu
    src/bermudan.cu
  )

  target_compile_options(qmc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  option(QMC_CUDA_RESOURCE_REPORT "Print CUDA kernel resource usage" OFF)

  if(QMC_CUDA_RESOURCE_REPORT)
    target_compile_options(qmc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--resource-usage>)
  endif()

  target_link_libraries(qmc
    PUBLIC qmc_cpu CUDA::cudart CUDA::curand
    PRIVATE qmc_flags
  )

  add_executable(timing_probe benchmarks/timing_probe.cpp)
  target_link_libraries(timing_probe PRIVATE qmc qmc_flags)

  target_link_libraries(exercise_study PRIVATE qmc)
  target_compile_definitions(exercise_study PRIVATE QMC_WITH_CUDA=1)

  target_link_libraries(bermudan_demo PRIVATE qmc)
  target_compile_definitions(bermudan_demo PRIVATE QMC_WITH_CUDA=1)

  add_executable(mc_pricer src/main.cpp)
  target_link_libraries(mc_pricer PRIVATE qmc qmc_flags)

  add_executable(mc_benchmark benchmarks/benchmark.cu)
  target_link_libraries(mc_benchmark PRIVATE qmc qmc_flags)

  target_link_libraries(path_benchmark PRIVATE qmc)
  target_compile_definitions(path_benchmark PRIVATE QMC_WITH_CUDA=1)

  target_link_libraries(risk_benchmark PRIVATE qmc)
  target_compile_definitions(risk_benchmark PRIVATE QMC_WITH_CUDA=1)

  add_executable(path_demo src/path_demo.cpp)
  target_link_libraries(path_demo PRIVATE qmc qmc_flags)
endif()

include(CTest)

if(BUILD_TESTING)
  # GoogleTest v1.17.0, fixed commit.
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG 52eb8108c5bdec04579160ae17225d66034bd723
  )

  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  include(GoogleTest)

  add_executable(test_timing_probe tests/test_timing_probe.cpp)
  target_link_libraries(test_timing_probe
    PRIVATE qmc_cpu qmc_flags GTest::gtest_main
  )
  gtest_discover_tests(test_timing_probe)

  add_executable(test_exercise_study tests/test_exercise_study.cpp)
  target_link_libraries(test_exercise_study
    PRIVATE qmc_cpu qmc_flags GTest::gtest_main
  )
  gtest_discover_tests(test_exercise_study)

  find_package(Python3 QUIET COMPONENTS Interpreter)

  if(Python3_Interpreter_FOUND)
    add_test(NAME ExerciseStudy.SmokeCPU
      COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_exercise_study.py
      $<TARGET_FILE:exercise_study> cpu
    )
  else()
    add_test(NAME ExerciseStudy.SmokeCPU
      COMMAND exercise_study quick cpu atm-put 2
    )
  endif()

  add_executable(test_bermudan_cpu tests/test_bermudan_cpu.cpp)
  target_link_libraries(test_bermudan_cpu
    PRIVATE qmc_cpu qmc_flags GTest::gtest_main
  )
  gtest_discover_tests(test_bermudan_cpu)

  add_executable(test_european_risk tests/test_european_risk.cpp)
  target_include_directories(test_european_risk SYSTEM
    PRIVATE ${random123_SOURCE_DIR}/include
  )
  target_link_libraries(test_european_risk
    PRIVATE qmc_cpu qmc_flags GTest::gtest_main
  )
  gtest_discover_tests(test_european_risk)

  add_executable(test_risk_cpu tests/test_risk_cpu.cpp)
  target_link_libraries(test_risk_cpu
    PRIVATE qmc_cpu qmc_flags GTest::gtest_main
  )
  gtest_discover_tests(test_risk_cpu)

  add_executable(test_paths_cpu tests/test_paths_cpu.cpp)
  target_link_libraries(test_paths_cpu
    PRIVATE qmc_cpu qmc_flags GTest::gtest_main
  )
  gtest_discover_tests(test_paths_cpu)

  if(QMC_ENABLE_CUDA)
    if(Python3_Interpreter_FOUND)
      add_test(NAME TimingProbe.SmokeGPU
        COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_timing_probe.py
        $<TARGET_FILE:timing_probe>
      )
    else()
      add_test(NAME TimingProbe.SmokeGPU
        COMMAND timing_probe 1024 2 1 128
      )
    endif()

    if(Python3_Interpreter_FOUND)
      add_test(NAME ExerciseStudy.SmokeGPU
        COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_exercise_study.py
        $<TARGET_FILE:exercise_study> both
      )
    else()
      add_test(NAME ExerciseStudy.SmokeGPU
        COMMAND exercise_study quick both atm-put 2
      )
    endif()

    add_executable(test_bermudan_gpu tests/test_bermudan_gpu.cpp)
    target_link_libraries(test_bermudan_gpu
      PRIVATE qmc qmc_flags GTest::gtest_main
    )
    gtest_discover_tests(test_bermudan_gpu)

    add_executable(test_european
      tests/test_european.cpp
      tests/test_phase2.cpp
    )
    target_link_libraries(test_european
      PRIVATE qmc qmc_flags GTest::gtest_main
    )
    gtest_discover_tests(test_european)

    add_executable(test_risk_gpu
      tests/test_risk_gpu.cpp
      tests/test_risk_optimized_gpu.cpp
    )
    target_link_libraries(test_risk_gpu
      PRIVATE qmc qmc_flags GTest::gtest_main
    )
    gtest_discover_tests(test_risk_gpu)

    add_executable(test_paths_gpu tests/test_paths_gpu.cpp)
    target_link_libraries(test_paths_gpu
      PRIVATE qmc qmc_flags GTest::gtest_main
    )
    gtest_discover_tests(test_paths_gpu)
  endif()
endif()

include(cmake/Phase7.cmake)

include(cmake/Phase8.cmake)

include(cmake/Phase9A.cmake)

include(cmake/Phase9D.cmake)
