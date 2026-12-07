enable_language(C)

add_library(cupricer_c SHARED src/cup.cpp)

target_include_directories(cupricer_c PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_include_directories(cupricer_c SYSTEM PRIVATE
  ${random123_SOURCE_DIR}/include
)

target_compile_definitions(cupricer_c PRIVATE CUP_BUILD=1)
target_link_libraries(cupricer_c PRIVATE Threads::Threads qmc_flags)

set_target_properties(cupricer_c PROPERTIES
  VERSION 1.0.0
  SOVERSION 1
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
)

if(QMC_ENABLE_CUDA)
  target_sources(cupricer_c PRIVATE src/cup_cuda.cu)
  target_compile_definitions(cupricer_c PRIVATE CUP_WITH_CUDA=1)
  target_link_libraries(cupricer_c PRIVATE CUDA::cudart CUDA::curand)
endif()

add_executable(cup_c_example examples/cup_c_example.c)

set_target_properties(cup_c_example PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED YES
)

target_link_libraries(cup_c_example PRIVATE cupricer_c)

include(GNUInstallDirs)

install(TARGETS cupricer_c
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES include/cupricer/cup.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cupricer
)

if(BUILD_TESTING)
  add_executable(test_cup tests/test_cup.cpp)

  target_link_libraries(test_cup PRIVATE
    cupricer_c qmc_cpu qmc_flags GTest::gtest_main
  )

  if(QMC_ENABLE_CUDA)
    target_compile_definitions(test_cup PRIVATE CUP_TEST_CUDA=1)
  endif()

  gtest_discover_tests(test_cup)
  add_test(NAME CupC.PlainCClient COMMAND cup_c_example)
endif()
