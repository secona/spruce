add_executable(spruce-spgemm spgemm.cpp)
set_target_properties(spruce-spgemm PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${LLVM_RUNTIME_OUTPUT_INTDIR}")
target_link_libraries(spruce-spgemm PRIVATE Spruce)

if(TARGET CUDA::cudart AND TARGET CUDA::cusparse)
  add_executable(cusparse-spgemm cusparse_spgemm.cpp)
  set_target_properties(cusparse-spgemm PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${LLVM_RUNTIME_OUTPUT_INTDIR}")
  target_link_libraries(cusparse-spgemm PRIVATE
    CUDA::toolkit CUDA::cudart CUDA::cusparse taco)
endif()
