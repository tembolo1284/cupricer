# Included after the base targets and GoogleTest setup.
target_sources(qmc_cpu PRIVATE src/pde.cpp)

add_executable(pde_demo benchmarks/pde_demo.cpp)
target_link_libraries(pde_demo PRIVATE qmc_cpu qmc_flags)

if(QMC_ENABLE_CUDA)
  target_sources(qmc PRIVATE src/pde.cu)
  target_link_libraries(qmc PUBLIC CUDA::cusparse)

  target_link_libraries(pde_demo PRIVATE qmc)
  target_compile_definitions(pde_demo PRIVATE QMC_WITH_CUDA=1)
endif()

if(BUILD_TESTING)
  add_executable(test_pde_cpu tests/test_pde_cpu.cpp)
  target_link_libraries(test_pde_cpu
    PRIVATE qmc_cpu qmc_flags GTest::gtest_main
  )
  gtest_discover_tests(test_pde_cpu)

  if(QMC_ENABLE_CUDA)
    add_executable(test_pde_gpu tests/test_pde_gpu.cpp)
    target_link_libraries(test_pde_gpu
      PRIVATE qmc qmc_flags GTest::gtest_main
    )
    gtest_discover_tests(test_pde_gpu)
  endif()
endif()
