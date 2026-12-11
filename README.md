# Spruce

Spruce is an attempt to improve sparse tensor compilation using NVIDIA Tensor
Cores. It uses Adlet for sparsity propagation and CUDA Tile IR to generate GPU kernels.

The main focus of Spruce is the `f16` type with static matrix sizes and `sm_86`
compute capability. The CUDA driver must support Tile IR JIT for the target GPU.

## How to Build

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_DIR="$PWD/../llvm-project/build/lib/cmake/llvm"

cmake --build build
```

Build the `CudaTileBytecodeWriter` target in a compatible NVIDIA cuda-tile
checkout against the same LLVM and MLIR build. Spruce looks for it in
`../cuda-tile/build`. Set `SPRUCE_CUDA_TILE_BUILD_DIR` to override that path.

## Running Scripts from Docker

Run these from the root of Spruce.

```
docker run -d --gpus all --cap-add=SYS_ADMIN -v "$PWD/eval:/src/spruce/eval" spruce-eval bash /src/spruce/eval/run_all.sh
docker run -d --gpus all --cap-add=SYS_ADMIN -v "$PWD/eval:/src/spruce/eval" spruce-eval bash /src/spruce/eval/plot_all.sh
```
