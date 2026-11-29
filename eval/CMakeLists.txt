add_executable(spruce-spgemm spgemm.cpp)
set_target_properties(spruce-spgemm PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${LLVM_RUNTIME_OUTPUT_INTDIR}")
target_link_libraries(spruce-spgemm PRIVATE Spruce)

find_package(CUDAToolkit QUIET)
if(TARGET CUDA::cudart AND TARGET CUDA::cusparse)
  add_executable(cusparse-spgemm cusparse_spgemm.cpp)
  set_target_properties(cusparse-spgemm PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${LLVM_RUNTIME_OUTPUT_INTDIR}")
  target_link_libraries(cusparse-spgemm PRIVATE CUDA::cudart CUDA::cusparse taco)

  # In split toolkits, nvcc can report its own include directory instead.
  if(IS_DIRECTORY "${CUDAToolkit_TARGET_DIR}/include")
    target_include_directories(cusparse-spgemm SYSTEM PRIVATE
      "${CUDAToolkit_TARGET_DIR}/include")
  endif()
endif()
