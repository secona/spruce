set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ------------------------------------------------------------------------------
# Spruce
# ------------------------------------------------------------------------------

add_executable(spruce-spgemm exec/spgemm/spruce_spgemm.cpp)
target_link_libraries(spruce-spgemm PRIVATE Spruce CUDA::cudart)

add_executable(spruce-spmm exec/spmm/spruce_spmm.cpp)
target_link_libraries(spruce-spmm PRIVATE Spruce CUDA::cudart)

add_executable(spruce-mttkrp exec/mttkrp/spruce_mttkrp.cpp)
target_link_libraries(spruce-mttkrp PRIVATE Spruce CUDA::cudart)

add_executable(spruce-tile-count tile_count/spruce_tile_count.cpp)
target_link_libraries(spruce-tile-count PRIVATE Spruce)

# ------------------------------------------------------------------------------
# cuSPARSE
# ------------------------------------------------------------------------------

if(TARGET CUDA::cudart AND TARGET CUDA::cusparse)
  add_executable(cusparse-spmm exec/spmm/cusparse_spmm.cpp)
  target_link_libraries(cusparse-spmm PRIVATE CUDA::cudart CUDA::cusparse taco)

  add_executable(cusparse-spgemm exec/spgemm/cusparse_spgemm.cpp)
  target_link_libraries(cusparse-spgemm PRIVATE CUDA::cudart CUDA::cusparse taco)
endif()

# ------------------------------------------------------------------------------
# TACO
# ------------------------------------------------------------------------------

add_executable(taco-spgemm exec/spgemm/taco_spgemm.cpp)
target_link_libraries(taco-spgemm PRIVATE taco CUDA::toolkit Spruce)

add_executable(taco-spmm exec/spmm/taco_spmm.cpp)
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
  add_executable(nacho-${operation} "exec/${operation}/nacho_${operation}.cu")
  target_link_libraries(nacho-${operation} PRIVATE
    spruce-nacho-spgemm-kernel CUDA::toolkit CUDA::cudart Spruce)
endforeach()
# Use C++17 so nvcc can compile the TACO headers included by Common.h.
foreach(target IN ITEMS spruce-nacho-spgemm-kernel nacho-spgemm nacho-spmm)
  set_target_properties(${target} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>")
endforeach()

add_executable(spruce-selective-uploads selective_uploads.cpp)
target_link_libraries(spruce-selective-uploads PRIVATE Spruce CUDA::cuda_driver)

add_executable(spruce-jit jit/spruce_jit.cpp)
target_link_libraries(spruce-jit PRIVATE Spruce)
