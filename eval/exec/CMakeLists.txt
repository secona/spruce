# ------------------------------------------------------------------------------
# Spruce
# ------------------------------------------------------------------------------

add_executable(spruce-spgemm spgemm/spruce_spgemm.cpp)
target_link_libraries(spruce-spgemm PRIVATE Spruce CUDA::cudart)

add_executable(spruce-spmm spmm/spruce_spmm.cpp)
target_link_libraries(spruce-spmm PRIVATE Spruce CUDA::cudart)

add_executable(spruce-mttkrp mttkrp/spruce_mttkrp.cpp)
target_link_libraries(spruce-mttkrp PRIVATE Spruce CUDA::cudart)

# ------------------------------------------------------------------------------
# cuSPARSE
# ------------------------------------------------------------------------------

if(TARGET CUDA::cudart AND TARGET CUDA::cusparse)
  add_executable(cusparse-spmm spmm/cusparse_spmm.cpp)
  target_link_libraries(cusparse-spmm PRIVATE CUDA::cudart CUDA::cusparse taco)

  add_executable(cusparse-spgemm spgemm/cusparse_spgemm.cpp)
  target_link_libraries(cusparse-spgemm PRIVATE CUDA::cudart CUDA::cusparse taco)

  add_executable(cusparse-mttkrp mttkrp/cusparse_mttkrp.cpp)
  target_link_libraries(cusparse-mttkrp PRIVATE CUDA::cudart CUDA::cusparse taco)
endif()

# ------------------------------------------------------------------------------
# TACO
# ------------------------------------------------------------------------------

add_executable(taco-spgemm spgemm/taco_spgemm.cpp)
target_link_libraries(taco-spgemm PRIVATE taco CUDA::toolkit Spruce)

add_executable(taco-spmm spmm/taco_spmm.cpp)
target_link_libraries(taco-spmm PRIVATE taco)

add_executable(taco-mttkrp mttkrp/taco_mttkrp.cpp)
target_link_libraries(taco-mttkrp PRIVATE taco CUDA::cudart)
