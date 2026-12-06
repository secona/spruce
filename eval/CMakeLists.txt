set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(spruce-spgemm spgemm.cpp)
target_link_libraries(spruce-spgemm PRIVATE Spruce)

if(TARGET CUDA::cudart AND TARGET CUDA::cusparse)
  add_executable(cusparse-spgemm cusparse_spgemm.cpp)
  target_link_libraries(cusparse-spgemm PRIVATE
    CUDA::toolkit CUDA::cudart CUDA::cusparse taco)
endif()

add_executable(spruce-selective-uploads selective_uploads.cpp)
target_link_libraries(spruce-selective-uploads PRIVATE Spruce CUDA::cuda_driver)
