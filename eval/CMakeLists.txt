set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(spruce-spgemm spgemm/spruce_spgemm.cpp)
target_link_libraries(spruce-spgemm PRIVATE Spruce)

add_executable(spruce-mttkrp mttkrp/spruce_mttkrp.cpp)
target_link_libraries(spruce-mttkrp PRIVATE Spruce)

if(TARGET CUDA::cudart AND TARGET CUDA::cusparse)
  add_executable(cusparse-spgemm spgemm/cusparse_spgemm.cpp)
  target_link_libraries(cusparse-spgemm PRIVATE
    CUDA::toolkit CUDA::cudart CUDA::cusparse taco Spruce)
endif()

add_executable(taco-spgemm spgemm/taco_spgemm.cpp)
target_link_libraries(taco-spgemm PRIVATE taco CUDA::toolkit Spruce)

set(SPRUCE_NACHO_SOURCE_DIR "" CACHE PATH "Nacho checkout for nacho-spgemm")
if(SPRUCE_NACHO_SOURCE_DIR)
  set(SPRUCE_NACHO_COMPILER "${SPRUCE_NACHO_SOURCE_DIR}/build/compiler"
    CACHE FILEPATH "Built Nacho compiler")
  if(NOT EXISTS "${SPRUCE_NACHO_COMPILER}")
    message(FATAL_ERROR "Set SPRUCE_NACHO_COMPILER to the built Nacho compiler")
  endif()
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
    COMMAND "${SPRUCE_NACHO_COMPILER}" --kernels spgemm --output-dir "${nacho_generated}"
    DEPENDS "${SPRUCE_NACHO_COMPILER}"
    VERBATIM)
  add_executable(nacho-spgemm spgemm/nacho_spgemm.cu
    "${nacho_generated}/spgemm_gpu.cu" "${nacho_generated}/spgemm_gpu.h")
  # Use C++17 so nvcc can compile the TACO headers included by Common.h.
  set_target_properties(nacho-spgemm PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_include_directories(nacho-spgemm PRIVATE
    "${nacho_generated}" "${SPRUCE_NACHO_SOURCE_DIR}/runtime")
  target_compile_options(nacho-spgemm PRIVATE
    "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>")
  target_link_libraries(nacho-spgemm PRIVATE CUDA::toolkit CUDA::cudart taco Spruce)
endif()

option(SPRUCE_ENABLE_TRITON "Build the Triton matrix multiplication kernels" OFF)
if(SPRUCE_ENABLE_TRITON)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(SPRUCE_TRITON_ARCH "86" CACHE STRING "CUDA compute capability for Triton")
  foreach(triton_source IN ITEMS triton_matmul.py spgemm/triton_spgemm.py)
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
