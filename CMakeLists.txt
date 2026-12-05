cmake_minimum_required(VERSION 3.20.0)
project(Spruce LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG HINTS "${LLVM_DIR}/../mlir")
find_package(CUDAToolkit REQUIRED)
# NixOS exposes the installed runtime driver outside the toolkit.
if(EXISTS "/run/opengl-driver/lib/libcuda.so.1")
  list(PREPEND CMAKE_BUILD_RPATH "/run/opengl-driver/lib")
endif()

# In split toolkits, nvcc can report its own include directory instead.
if(EXISTS "${CUDAToolkit_TARGET_DIR}/include/cuda.h")
  target_include_directories(CUDA::toolkit SYSTEM INTERFACE
    "${CUDAToolkit_TARGET_DIR}/include")
endif()

message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

set(LLVM_RUNTIME_OUTPUT_INTDIR "${CMAKE_BINARY_DIR}/bin")
set(LLVM_LIBRARY_OUTPUT_INTDIR "${CMAKE_BINARY_DIR}/lib")

add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(third_party)
add_subdirectory(lib)
add_subdirectory(eval)
