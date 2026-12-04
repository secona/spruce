# Spruce

Spruce is an attempt to improve sparse tensor compilation using NVIDIA Tensor
Cores. It uses Adlet for sparsity propagation and LLVM to generate PTX.

The main focus of Spruce is the `f16` type with static matrix sizes and `sm_86`
compute capability, which should work for newer GPUs.

## How to Build

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_DIR="$PWD/../llvm-project/build/lib/cmake/llvm"

cmake --build build
```

Adjust `LLVM_DIR` as needed.
