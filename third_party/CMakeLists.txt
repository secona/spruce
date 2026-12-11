set(SPRUCE_CUDA_TILE_BUILD_DIR "${PROJECT_SOURCE_DIR}/../cuda-tile/build"
  CACHE PATH "Configured CUDA Tile build directory")
# Use the source headers that produced the library alongside its generated headers.
load_cache("${SPRUCE_CUDA_TILE_BUILD_DIR}" READ_WITH_PREFIX spruce_
  CUDA_TILE_SOURCE_DIR CUDA_TILE_ENABLE_TESTING)
foreach(component IN ITEMS CudaTileDialect CudaTileBytecodeCommon CudaTileBytecodeWriter)
  unset(spruce_tile_library CACHE)
  find_library(spruce_tile_library ${component} REQUIRED
    PATHS "${SPRUCE_CUDA_TILE_BUILD_DIR}/lib"
    NO_DEFAULT_PATH
  )
  add_library(${component} UNKNOWN IMPORTED GLOBAL)
  set_target_properties(${component} PROPERTIES IMPORTED_LOCATION "${spruce_tile_library}")
endforeach()
target_include_directories(CudaTileDialect INTERFACE
  "${spruce_CUDA_TILE_SOURCE_DIR}/include"
  "${SPRUCE_CUDA_TILE_BUILD_DIR}/include"
  ${MLIR_INCLUDE_DIRS}
)
target_link_libraries(CudaTileDialect INTERFACE
  MLIRIR
  MLIRControlFlowInterfaces
  MLIRFunctionInterfaces
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
  MLIRViewLikeInterface
)
if(spruce_CUDA_TILE_ENABLE_TESTING)
  target_compile_definitions(CudaTileDialect INTERFACE TILE_IR_INCLUDE_TESTS=1)
endif()

target_link_libraries(CudaTileBytecodeWriter INTERFACE CudaTileBytecodeCommon)
target_link_libraries(CudaTileBytecodeCommon INTERFACE CudaTileDialect)

set(TACO_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/taco/src")
set(TACO_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/taco/include")
add_subdirectory("${TACO_SRC_DIR}" taco EXCLUDE_FROM_ALL)
target_include_directories(taco SYSTEM PUBLIC "${TACO_INCLUDE_DIR}")
target_compile_definitions(taco PRIVATE CUDA_BUILT=1)
target_link_libraries(taco PUBLIC CUDA::toolkit CUDA::cudart PRIVATE ${CMAKE_DL_LIBS})

add_library(spruce_adlet
  adlet/src/graph.cpp
  adlet/src/node.cpp
  adlet/src/tensor.cpp
  adlet/src/utils.cpp
)
target_include_directories(spruce_adlet SYSTEM INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/adlet/include")
target_link_libraries(spruce_adlet PRIVATE taco)
