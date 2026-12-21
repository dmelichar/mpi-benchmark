cmake_minimum_required(VERSION 3.18.4)
project(benchmark VERSION 0.1 LANGUAGES CXX)

# Default to an optimized Release build so benchmark binaries are never built unoptimized by accident.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(Python3 COMPONENTS Interpreter)

option(MPI_BENCHMARK_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(MPI_BENCHMARK_NATIVE "Enable native CPU tuning (-march=native)" OFF)
option(MPI_BENCHMARK_LTO "Enable link-time/interprocedural optimization" OFF)
option(MPI_BENCHMARK_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(MPI_BENCHMARK_ENABLE_EXPERIMENTAL_TESTS "Register experimental alltoallw CTest cases" OFF)

add_library(mpi_benchmark_core INTERFACE)
target_include_directories(mpi_benchmark_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(mpi_benchmark_core INTERFACE cxx_std_20)
target_link_libraries(mpi_benchmark_core INTERFACE MPI::MPI_CXX)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(mpi_benchmark_core INTERFACE -Wall -Wextra -Wpedantic -Wshadow)
  if(MPI_BENCHMARK_WARNINGS_AS_ERRORS)
    target_compile_options(mpi_benchmark_core INTERFACE -Werror)
  endif()
  if(MPI_BENCHMARK_NATIVE)
    target_compile_options(mpi_benchmark_core INTERFACE -march=native)
  endif()
  if(MPI_BENCHMARK_SANITIZERS)
    target_compile_options(mpi_benchmark_core INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(mpi_benchmark_core INTERFACE -fsanitize=address,undefined)
  endif()
elseif(MSVC)
  target_compile_options(mpi_benchmark_core INTERFACE /W4)
endif()

if(MPI_BENCHMARK_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT MPI_BENCHMARK_IPO_SUPPORTED OUTPUT MPI_BENCHMARK_IPO_ERROR)
  if(MPI_BENCHMARK_IPO_SUPPORTED)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
  else()
    message(WARNING "MPI_BENCHMARK_LTO requested but IPO/LTO is not supported: ${MPI_BENCHMARK_IPO_ERROR}")
  endif()
endif()

function(add_benchmark_executable name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE mpi_benchmark_core)
endfunction()

add_benchmark_executable(scatterv src/scatterv.cpp)
add_benchmark_executable(gatherv src/gatherv.cpp)
add_benchmark_executable(allgatherv src/allgatherv.cpp)
add_benchmark_executable(bcast src/bcast.cpp)

# Experimental / outside the v0.1 acceptance scope.
add_benchmark_executable(alltoallw src/alltoallw.cpp)

# Harness-overhead probe: uses the shared timing/bookkeeping path with a no-op collective.
add_benchmark_executable(harness_probe src/probe.cpp)

add_executable(unit_tests test/unit_tests.cpp)
target_link_libraries(unit_tests PRIVATE mpi_benchmark_core)

add_executable(iteration_mismatch_test test/iteration_mismatch.cpp)
target_link_libraries(iteration_mismatch_test PRIVATE mpi_benchmark_core)

enable_testing()

add_test(NAME unit-tests COMMAND unit_tests)
set_tests_properties(unit-tests PROPERTIES LABELS "unit")

if(Python3_Interpreter_FOUND)
  function(add_benchmark_suite_test test_name config_file)
    if(NOT EXISTS "${config_file}")
      message(FATAL_ERROR "Missing test configuration: ${config_file}")
    endif()
    add_test(NAME ${test_name}
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/suite.py
                     --wd ${CMAKE_BINARY_DIR} ${config_file})
    set_tests_properties(${test_name} PROPERTIES
      LABELS "benchmark;latency;${ARGN}"
      RUN_SERIAL TRUE
      RESOURCE_LOCK benchmark_measurements
      TIMEOUT 180)
  endfunction()

  set(benchmark_collectives scatterv gatherv allgatherv)
  set(benchmark_distributions
      equal
      normal
      exponential
      increasing
      decreasing
      zipfian
      uniform
      bucket
      spikes
      alternating
      two_blocks)

  foreach(collective IN LISTS benchmark_collectives)
    foreach(distribution IN LISTS benchmark_distributions)
      string(REPLACE "_" "-" distribution_slug "${distribution}")
      set(config_file "${CMAKE_CURRENT_SOURCE_DIR}/test/${collective}/${collective}-${distribution_slug}-4p.json")
      add_benchmark_suite_test("${collective}-${distribution_slug}-4p" "${config_file}" "${collective}" "${distribution}")
    endforeach()
  endforeach()

  add_benchmark_suite_test(
    "bcast-1024-4p"
    "${CMAKE_CURRENT_SOURCE_DIR}/test/bcast/bcast-1024-4p.json"
    "bcast")

  set(smoke_extra_args)
  if(MPI_BENCHMARK_ENABLE_EXPERIMENTAL_TESTS)
    list(APPEND smoke_extra_args --include-experimental)
  endif()
  add_test(NAME smoke
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/smoke.py
                   --wd ${CMAKE_BINARY_DIR}
                   --mpirun ${MPIEXEC_EXECUTABLE}
                   ${smoke_extra_args})
  set_tests_properties(smoke PROPERTIES
    LABELS "smoke;correctness"
    RUN_SERIAL TRUE
    RESOURCE_LOCK benchmark_measurements
    TIMEOUT 300)

  add_test(NAME harness-overhead
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/overhead.py
                   --wd ${CMAKE_BINARY_DIR}
                   --mpirun ${MPIEXEC_EXECUTABLE})
  set_tests_properties(harness-overhead PROPERTIES
    LABELS "overhead;analysis"
    RUN_SERIAL TRUE
    RESOURCE_LOCK benchmark_measurements
    TIMEOUT 180)

  if(MPI_BENCHMARK_ENABLE_EXPERIMENTAL_TESTS)
    foreach(distribution IN LISTS benchmark_distributions)
      string(REPLACE "_" "-" distribution_slug "${distribution}")
      set(config_file "${CMAKE_CURRENT_SOURCE_DIR}/test/alltoallw/alltoallw-${distribution_slug}-4p.json")
      add_benchmark_suite_test("alltoallw-${distribution_slug}-4p" "${config_file}" "alltoallw" "experimental" "${distribution}")
    endforeach()
  else()
    message(STATUS "Experimental alltoallw CTest cases are excluded; enable with -DMPI_BENCHMARK_ENABLE_EXPERIMENTAL_TESTS=ON")
  endif()
else()
  message(WARNING "Python 3 interpreter not found; Python-driven CTest cases are not registered.")
endif()

message(STATUS "Run benchmark measurements sequentially (ctest, not ctest -j): parallel execution invalidates latency results.")
