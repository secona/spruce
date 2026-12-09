if(TARGET CUDA::cudart AND TARGET CUDA::cusparse)
  add_executable(check-spgemm check_spgemm.cpp)
  target_link_libraries(check-spgemm PRIVATE Spruce CUDA::cudart CUDA::cusparse taco)

  add_executable(check-spmm check_spmm.cpp)
  target_link_libraries(check-spmm PRIVATE Spruce CUDA::cudart CUDA::cusparse taco)
endif()

add_executable(check-mttkrp check_mttkrp.cpp)
target_link_libraries(check-mttkrp PRIVATE Spruce CUDA::cudart)
