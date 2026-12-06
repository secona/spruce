add_library(Spruce
  CodegenPTX.cpp
  CodegenTiles.cpp
  Einsum.cpp
  Kernel.cpp
  SparsityPropagation.cpp
  TileTransfer.cpp
  Spruce.cpp
  Tensor.cpp
  Timing.cpp
)
target_include_directories(Spruce PUBLIC
  "${PROJECT_SOURCE_DIR}/include"
  ${LLVM_INCLUDE_DIRS}
)
if(LLVM_LINK_LLVM_DYLIB)
  set(spruce_llvm_libraries LLVM)
else()
  llvm_map_components_to_libnames(spruce_llvm_libraries
    OrcJIT native NVPTX)
endif()
target_link_libraries(Spruce
  PUBLIC taco CUDA::toolkit CudaTileDialect
  PRIVATE spruce_adlet CUDA::cuda_driver CudaTileBytecodeWriter ${spruce_llvm_libraries}
)
