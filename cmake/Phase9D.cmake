# Additive covariance-aware European payoff stencils.
target_sources(cupricer_c PRIVATE src/cup_stencils.cpp)
set_target_properties(cupricer_c PROPERTIES VERSION 1.1.0)

if(QMC_ENABLE_CUDA)
  target_sources(cupricer_c PRIVATE src/cup_stencils.cu)
endif()

install(FILES include/cupricer/cup_stencils.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cupricer
)

if(BUILD_TESTING)
  add_executable(test_cup_risk tests/test_cup_risk.cpp)

  target_link_libraries(test_cup_risk PRIVATE
    cupricer_c qmc_cpu qmc_flags GTest::gtest_main
  )

  if(QMC_ENABLE_CUDA)
    target_compile_definitions(test_cup_risk PRIVATE CUP_TEST_CUDA=1)
  endif()

  gtest_discover_tests(test_cup_risk)
endif()
