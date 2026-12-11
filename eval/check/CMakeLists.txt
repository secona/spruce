if(TARGET CUDA::cudart AND TARGET CUDA::cusparse)
  foreach(operation IN ITEMS spgemm spmm)
    add_executable(check-${operation} check_${operation}.cpp)
    target_link_libraries(check-${operation} PRIVATE Spruce CUDA::cudart CUDA::cusparse taco)
  endforeach()
endif()

add_executable(check-mttkrp check_mttkrp.cpp)
target_link_libraries(check-mttkrp PRIVATE Spruce CUDA::cudart)
