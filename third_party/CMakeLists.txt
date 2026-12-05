set(SPRUCE_CUDA_TILE_BUILD_DIR "${PROJECT_SOURCE_DIR}/../cuda-tile/build"
  CACHE PATH "Configured CUDA Tile build directory")
# Use the source headers that produced the library alongside its generated headers.
load_cache("${SPRUCE_CUDA_TILE_BUILD_DIR}" READ_WITH_PREFIX spruce_
  CUDA_TILE_SOURCE_DIR CUDA_TILE_ENABLE_TESTING)
unset(spruce_cuda_tile_dialect CACHE)
find_library(spruce_cuda_tile_dialect CudaTileDialect REQUIRED
  PATHS "${SPRUCE_CUDA_TILE_BUILD_DIR}/lib" NO_DEFAULT_PATH)
add_library(CudaTileDialect UNKNOWN IMPORTED GLOBAL)
set_target_properties(CudaTileDialect PROPERTIES
  IMPORTED_LOCATION "${spruce_cuda_tile_dialect}"
  INTERFACE_INCLUDE_DIRECTORIES "${spruce_CUDA_TILE_SOURCE_DIR}/include;${SPRUCE_CUDA_TILE_BUILD_DIR}/include;${MLIR_INCLUDE_DIRS}")
target_link_libraries(CudaTileDialect INTERFACE
  MLIRIR MLIRControlFlowInterfaces MLIRFunctionInterfaces
  MLIRInferTypeOpInterface MLIRSideEffectInterfaces MLIRViewLikeInterface)
if(spruce_CUDA_TILE_ENABLE_TESTING)
  target_compile_definitions(CudaTileDialect INTERFACE TILE_IR_INCLUDE_TESTS=1)
endif()

foreach(component IN ITEMS CudaTileBytecodeCommon CudaTileBytecodeWriter)
  unset(spruce_tile_library CACHE)
  find_library(spruce_tile_library ${component} REQUIRED
    PATHS "${SPRUCE_CUDA_TILE_BUILD_DIR}/lib" NO_DEFAULT_PATH)
  add_library(${component} UNKNOWN IMPORTED GLOBAL)
  set_target_properties(${component} PROPERTIES IMPORTED_LOCATION "${spruce_tile_library}")
endforeach()
target_link_libraries(CudaTileBytecodeWriter INTERFACE CudaTileBytecodeCommon)
target_link_libraries(CudaTileBytecodeCommon INTERFACE CudaTileDialect)

set(ADLET_SOURCE_DIR "${PROJECT_SOURCE_DIR}/third_party/adlet")
set(TACO_PROJECT_DIR "${PROJECT_SOURCE_DIR}/third_party/taco")

set(TACO_SRC_DIR "${TACO_PROJECT_DIR}/src")
set(TACO_INCLUDE_DIR "${TACO_PROJECT_DIR}/include")
add_subdirectory("${TACO_SRC_DIR}" taco EXCLUDE_FROM_ALL)
target_include_directories(taco SYSTEM PUBLIC "${TACO_INCLUDE_DIR}")
target_link_libraries(taco PRIVATE ${CMAKE_DL_LIBS})

add_library(adlet STATIC
  "${ADLET_SOURCE_DIR}/src/einsum.cpp"
  "${ADLET_SOURCE_DIR}/src/graph.cpp"
  "${ADLET_SOURCE_DIR}/src/node.cpp"
  "${ADLET_SOURCE_DIR}/src/tensor.cpp"
  "${ADLET_SOURCE_DIR}/src/utils.cpp"
  "${ADLET_SOURCE_DIR}/src/viz.cpp"
)
set(ADLET_INCLUDE_ROOT "${CMAKE_CURRENT_BINARY_DIR}/include")
file(MAKE_DIRECTORY "${ADLET_INCLUDE_ROOT}")
file(CREATE_LINK "${ADLET_SOURCE_DIR}/include" "${ADLET_INCLUDE_ROOT}/adlet"
  SYMBOLIC)
target_include_directories(adlet SYSTEM PUBLIC "${ADLET_INCLUDE_ROOT}")
target_compile_definitions(adlet PUBLIC SIZE_MACRO=2048)
target_link_libraries(adlet PUBLIC taco)
