add_library(Spruce
  CodegenHost.cpp
  CodegenPTX.cpp
  Kernel.cpp
  Spruce.cpp
  Tensor.cpp
  Timing.cpp
  Analyses/SparsityAnalysis.cpp
)
target_include_directories(Spruce PUBLIC
  "${PROJECT_SOURCE_DIR}/include"
  ${LLVM_INCLUDE_DIRS}
)
if(LLVM_LINK_LLVM_DYLIB)
  set(spruce_llvm_libraries LLVM)
else()
  llvm_map_components_to_libnames(spruce_llvm_libraries
    OrcJIT ${LLVM_TARGETS_TO_BUILD})
endif()
target_link_libraries(Spruce
  PUBLIC adlet CUDA::toolkit
  PRIVATE CUDA::cuda_driver CudaTileDialect ${spruce_llvm_libraries}
)
