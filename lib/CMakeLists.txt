add_mlir_library(SpruceUtils
  EXCLUDE_FROM_LIBMLIR
  PARTIAL_SOURCES_INTENDED
  Utils/SparsityBitset.cpp

  LINK_LIBS PUBLIC
  adlet
)

add_subdirectory(Dialect)
add_subdirectory(Conversions)
add_subdirectory(Pipelines)

add_library(Spruce
  Codegen.cpp
  Kernel.cpp
  Spruce.cpp
  Tensor.cpp
  Timing.cpp
  Analyses/SparsityAnalysis.cpp
)
find_library(SPRUCE_CUDA_RUNTIME_LIBRARY NAMES mlir_cuda_runtime
  HINTS ${LLVM_LIBRARY_DIRS} DOC "MLIR CUDA runtime for JIT-compiled kernels")
if(NOT SPRUCE_CUDA_RUNTIME_LIBRARY)
  set(SPRUCE_CUDA_RUNTIME_LIBRARY
    "${CMAKE_SHARED_LIBRARY_PREFIX}mlir_cuda_runtime${CMAKE_SHARED_LIBRARY_SUFFIX}")
endif()
target_compile_definitions(Spruce PRIVATE
  SPRUCE_CUDA_RUNTIME_LIBRARY="${SPRUCE_CUDA_RUNTIME_LIBRARY}")
target_include_directories(Spruce PUBLIC
  "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_BINARY_DIR}/include"
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
)
target_link_libraries(Spruce
  PUBLIC
  adlet
  CUDA::toolkit
  SprucePipeline
  SpruceTransforms
  SpruceUtils
  PRIVATE
  CUDA::cuda_driver
  MLIRExecutionEngine
  MLIRParser
  MLIRRegisterAllDialects
  MLIRRegisterAllExtensions
  MLIRToLLVMIRTranslationRegistration
)
