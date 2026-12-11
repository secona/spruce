foreach(test_target IN ITEMS
    TestEinsum TestTensor TestCodegenTiles TestSparsityPropagation TestTileTransfer)
  add_executable(${test_target} ${test_target}.cpp)
  target_link_libraries(${test_target} PRIVATE Spruce)
  add_test(NAME ${test_target} COMMAND ${test_target})
endforeach()

foreach(test_target IN ITEMS TestTensor TestCodegenTiles TestSparsityPropagation)
  target_compile_definitions(${test_target} PRIVATE
    TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
endforeach()

foreach(test_target IN ITEMS TestCodegenTiles TestTileTransfer)
  target_link_libraries(${test_target} PRIVATE CUDA::cuda_driver)
  set_tests_properties(${test_target} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()
set_tests_properties(TestCodegenTiles PROPERTIES TIMEOUT 10)
