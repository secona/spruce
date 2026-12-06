add_executable(TestEinsum TestEinsum.cpp)
target_link_libraries(TestEinsum PRIVATE Spruce)
add_test(NAME TestEinsum COMMAND TestEinsum)

add_executable(TestTensor TestTensor.cpp)
target_link_libraries(TestTensor PRIVATE Spruce)
target_compile_definitions(TestTensor PRIVATE
  TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
add_test(NAME TestTensor COMMAND TestTensor)

add_executable(TestCodegenTiles TestCodegenTiles.cpp)
target_link_libraries(TestCodegenTiles PRIVATE Spruce CUDA::cuda_driver)
target_compile_definitions(TestCodegenTiles PRIVATE
  TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
add_test(NAME TestCodegenTiles COMMAND TestCodegenTiles)
set_tests_properties(TestCodegenTiles PROPERTIES TIMEOUT 10 SKIP_RETURN_CODE 77)
