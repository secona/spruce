# syntax=docker/dockerfile:1
FROM nvidia/cuda:13.2.0-devel-ubuntu24.04@sha256:f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a

# ------------------------------------------------------------------------------
# Install required packages
# ------------------------------------------------------------------------------

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        ninja-build \
        python3-dev \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/spruce-venv \
    && /opt/spruce-venv/bin/python -m pip install --no-cache-dir cmake==3.31.6
ENV PATH="/opt/spruce-venv/bin:${PATH}"

# ------------------------------------------------------------------------------
# Install LLVM 23.1.6
# ------------------------------------------------------------------------------

ARG BUILD_JOBS

RUN git clone --depth 1 --branch llvmorg-23.1.6 \
        https://github.com/llvm/llvm-project.git \
        /src/llvm-project

RUN cmake \
        -S /src/llvm-project/llvm \
        -B /tmp/build \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/llvm \
        -DLLVM_ENABLE_PROJECTS=mlir \
        -DLLVM_ENABLE_EH=ON \
        -DLLVM_ENABLE_RTTI=ON \
        -DLLVM_TARGETS_TO_BUILD='X86;NVPTX' \
    && cmake \
        --build /tmp/build \
        --parallel "${BUILD_JOBS:-$(nproc)}" \
        --target install \
    && rm -rf /tmp/build /src/llvm-project

ENV LLVM_DIR=/opt/llvm/lib/cmake/llvm
ENV PATH="/opt/llvm/bin:${PATH}"

# ------------------------------------------------------------------------------
# Build the CUDA Tile dialect against the same LLVM and MLIR installation
# ------------------------------------------------------------------------------

RUN git clone --depth 1 --branch v13.3.3 \
        https://github.com/NVIDIA/cuda-tile.git /src/cuda-tile \
    && cmake \
        -S /src/cuda-tile \
        -B /src/cuda-tile/build \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCUDA_TILE_USE_LLVM_INSTALL_DIR=/opt/llvm \
    && cmake \
        --build /src/cuda-tile/build \
        --parallel "${BUILD_JOBS:-$(nproc)}" \
        --target CudaTileBytecodeWriter

# ------------------------------------------------------------------------------
# Benchmark dependencies
# ------------------------------------------------------------------------------

ARG NACHO_REVISION=5d1f7b22114d9395075da4d97166cfdd1a9bab4c
RUN git init /src/nacho \
    && git -C /src/nacho fetch --depth 1 https://github.com/rootjalex/nacho.git "${NACHO_REVISION}" \
    && git -C /src/nacho checkout --detach FETCH_HEAD \
    && cmake -S /src/nacho -B /src/nacho/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTING=OFF \
    && cmake --build /src/nacho/build \
        --parallel "${BUILD_JOBS:-$(nproc)}" \
        --target nacho_compiler

RUN python -m pip install --no-cache-dir \
    triton==3.9.0 cupy-cuda13x==14.2.0 scipy==1.16.3

# ------------------------------------------------------------------------------
# Prepare Spruce source
# ------------------------------------------------------------------------------

COPY --exclude=build --exclude=compile_commands.json . /src/spruce
RUN git -C /src/spruce submodule update --init --recursive

# ------------------------------------------------------------------------------
# Build
# ------------------------------------------------------------------------------

ARG CUDA_ARCH=86
RUN cmake \
        -S /src/spruce \
        -B /src/spruce/build \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=/opt/llvm \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        -DSPRUCE_NACHO_SOURCE_DIR=/src/nacho \
        -DSPRUCE_ENABLE_TRITON=ON \
        -DSPRUCE_TRITON_ARCH="${CUDA_ARCH}" \
        -DPython3_EXECUTABLE=/opt/spruce-venv/bin/python \
    && cmake \
        --build /src/spruce/build \
        --parallel "${BUILD_JOBS:-$(nproc)}" \
        --target all cusparse-spgemm

ENV PATH="/src/spruce/build/bin:${PATH}"
WORKDIR /src/spruce/eval

CMD ["bash"]
