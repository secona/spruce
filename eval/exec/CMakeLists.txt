set(benchmark_operations spgemm spmm mttkrp)

foreach(operation IN LISTS benchmark_operations)
  add_executable(spruce-${operation} ${operation}/spruce_${operation}.cpp)
  target_link_libraries(spruce-${operation} PRIVATE Spruce CUDA::cudart)
endforeach()

if(TARGET CUDA::cudart AND TARGET CUDA::cusparse)
  foreach(operation IN LISTS benchmark_operations)
    add_executable(cusparse-${operation} ${operation}/cusparse_${operation}.cpp)
    target_link_libraries(cusparse-${operation} PRIVATE CUDA::cudart CUDA::cusparse taco)
  endforeach()
endif()

add_executable(taco-spgemm spgemm/taco_spgemm.cpp)
target_link_libraries(taco-spgemm PRIVATE taco CUDA::toolkit Spruce)

add_executable(taco-spmm spmm/taco_spmm.cpp)
target_link_libraries(taco-spmm PRIVATE taco)

add_executable(taco-mttkrp mttkrp/taco_mttkrp.cpp)
target_link_libraries(taco-mttkrp PRIVATE taco CUDA::cudart)
