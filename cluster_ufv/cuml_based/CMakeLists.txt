cmake_minimum_required(VERSION 3.20)

project(cuml_based_multi_dbscan LANGUAGES CXX CUDA)

set(DBSCAN_CUDA_ARCH "" CACHE STRING
    "CUDA compute capability without a dot (for example 75, 80 or 90)")
if(NOT DBSCAN_CUDA_ARCH)
  message(FATAL_ERROR
    "DBSCAN_CUDA_ARCH is required; detect the GPU and pass, for example, "
    "-DDBSCAN_CUDA_ARCH=75")
endif()
if(NOT DBSCAN_CUDA_ARCH MATCHES "^[0-9]+$")
  message(FATAL_ERROR "DBSCAN_CUDA_ARCH must contain digits only, for example 75 or 80")
endif()
set(CMAKE_CUDA_ARCHITECTURES "${DBSCAN_CUDA_ARCH}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(cuml_based_dbscan_core STATIC
  src/neighborhood.cu
  src/neighborhood_tiled.cu
  src/neighborhood_cublas.cu
  src/core_points.cu
  src/connected_components.cu
  src/border_assignment.cu
  src/packed_levels.cu
  src/streaming_graph.cu
  src/dbscan_multi.cu
  src/dbscan_single.cu
  src/dbscan_multi_eps.cu
  src/dbscan_multi_minpts.cu
  src/dbscan_multi_both.cu
)
target_include_directories(cuml_based_dbscan_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(cuml_based_dbscan_core PUBLIC CUDA::cublas)
target_compile_options(cuml_based_dbscan_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)
set_target_properties(cuml_based_dbscan_core PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
)

add_executable(cuml_based_dbscan src/main.cu)
target_link_libraries(cuml_based_dbscan PRIVATE cuml_based_dbscan_core)
target_compile_options(cuml_based_dbscan PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

include(CTest)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(BUILD_TESTING AND Python3_Interpreter_FOUND)
  add_test(
    NAME cuml_based_cuda_tests
    COMMAND "${Python3_EXECUTABLE}" -m pytest -q
            "${CMAKE_CURRENT_SOURCE_DIR}/tests"
  )
  set_tests_properties(cuml_based_cuda_tests PROPERTIES
    ENVIRONMENT "DBSCAN_MULTI_BIN=$<TARGET_FILE:cuml_based_dbscan>"
  )
endif()
