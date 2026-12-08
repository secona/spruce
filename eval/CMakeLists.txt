set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ------------------------------------------------------------------------------
# Spruce
# ------------------------------------------------------------------------------

add_executable(spruce-spgemm spgemm/spruce_spgemm.cpp)
target_link_libraries(spruce-spgemm PRIVATE Spruce CUDA::cudart)

add_executable(spruce-spmm spmm/spruce_spmm.cpp)
target_link_libraries(spruce-spmm PRIVATE Spruce CUDA::cudart)

add_executable(spruce-mttkrp mttkrp/spruce_mttkrp.cpp)
target_link_libraries(spruce-mttkrp PRIVATE Spruce CUDA::cudart)

# ------------------------------------------------------------------------------
# cuSPARSE
# ------------------------------------------------------------------------------

if(TARGET CUDA::cudart AND TARGET CUDA::cusparse)
  add_executable(cusparse-spmm spmm/cusparse_spmm.cpp)
  target_link_libraries(cusparse-spmm PRIVATE CUDA::cudart CUDA::cusparse taco)

  add_executable(cusparse-spgemm spgemm/cusparse_spgemm.cpp)
  target_link_libraries(cusparse-spgemm PRIVATE CUDA::cudart CUDA::cusparse taco)
endif()

# ------------------------------------------------------------------------------
# TACO
# ------------------------------------------------------------------------------

add_executable(taco-spgemm spgemm/taco_spgemm.cpp)
target_link_libraries(taco-spgemm PRIVATE taco CUDA::toolkit Spruce)

add_executable(taco-spmm spmm/taco_spmm.cpp)
target_link_libraries(taco-spmm PRIVATE taco)

add_subdirectory(nacho nacho EXCLUDE_FROM_ALL)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
# The compiler check also needs the runtime headers in a split CUDA toolkit.
set(cuda_toolkit_include "${CUDAToolkit_TARGET_DIR}/include")
if(EXISTS "${cuda_toolkit_include}/cuda_runtime.h"
    AND NOT cuda_toolkit_include IN_LIST CUDAToolkit_INCLUDE_DIRS)
  string(APPEND CMAKE_CUDA_FLAGS_INIT " -I\"${cuda_toolkit_include}\"")
endif()
enable_language(CUDA)

set(nacho_generated "${CMAKE_CURRENT_BINARY_DIR}/nacho-generated")
add_custom_command(
  OUTPUT "${nacho_generated}/spgemm_gpu.cu" "${nacho_generated}/spgemm_gpu.h"
  COMMAND $<TARGET_FILE:nacho_compiler> --kernels spgemm
    --output-dir "${nacho_generated}"
  DEPENDS nacho_compiler
  VERBATIM)
add_library(spruce-nacho-spgemm-kernel STATIC
  "${nacho_generated}/spgemm_gpu.cu" "${nacho_generated}/spgemm_gpu.h")
target_include_directories(spruce-nacho-spgemm-kernel PUBLIC
  "${nacho_generated}" "${CMAKE_CURRENT_SOURCE_DIR}/nacho/runtime")
target_link_libraries(spruce-nacho-spgemm-kernel PRIVATE CUDA::cudart)
foreach(operation IN ITEMS spgemm spmm)
  add_executable(nacho-${operation} "${operation}/nacho_${operation}.cu")
  target_link_libraries(nacho-${operation} PRIVATE
    spruce-nacho-spgemm-kernel CUDA::toolkit CUDA::cudart Spruce)
endforeach()
# Use C++17 so nvcc can compile the TACO headers included by Common.h.
foreach(target IN ITEMS spruce-nacho-spgemm-kernel nacho-spgemm nacho-spmm)
  set_target_properties(${target} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>")
endforeach()

# ------------------------------------------------------------------------------
# Triton
# ------------------------------------------------------------------------------

option(SPRUCE_ENABLE_TRITON "Build the Triton matrix multiplication kernels" OFF)
if(SPRUCE_ENABLE_TRITON)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(SPRUCE_TRITON_ARCH "86" CACHE STRING "CUDA compute capability for Triton")
  foreach(triton_source IN ITEMS triton_matmul.py triton_spmm.py spgemm/triton_spgemm.py)
    get_filename_component(triton_name "${triton_source}" NAME_WE)
    string(REPLACE "_" "-" triton_target "${triton_name}")
    set(triton_binary "${CMAKE_CURRENT_BINARY_DIR}/${triton_target}-sm${SPRUCE_TRITON_ARCH}.cubin")
    add_custom_command(
      OUTPUT "${triton_binary}"
      COMMAND "${CMAKE_COMMAND}" -E env "TRITON_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/triton-cache"
        "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/${triton_source}"
        --arch "${SPRUCE_TRITON_ARCH}" --output "${triton_binary}"
      DEPENDS "${triton_source}" spgemm/triton_jit.py
      VERBATIM)
    add_custom_target(${triton_target} ALL DEPENDS "${triton_binary}")
  endforeach()
endif()

add_executable(spruce-selective-uploads selective_uploads.cpp)
target_link_libraries(spruce-selective-uploads PRIVATE Spruce CUDA::cuda_driver)
