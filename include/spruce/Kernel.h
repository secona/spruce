#pragma once

#include "spruce/CUDA.h"
#include "spruce/CodegenTiles.h"
#include "spruce/SparsityPropagation.h"
#include "spruce/TileTransfer.h"
#include "spruce/Timing.h"

#include <cuda.h>
#include <memory>
#include <string>
#include <vector>

namespace spruce {

class Kernel {
public:
  struct DeviceMemory {
    size_t inputBytes = 0;
    size_t outputBytes = 0;
    size_t metadataBytes = 0;
  };

private:
  struct Compiled {
    TileLayout layout;

    std::vector<std::vector<__half>> packedInputs;
    std::vector<__half> packedOutput;

    std::vector<DeviceTiles> inputs;
    DeviceTiles output;

    CUdeviceptr schedule = 0;
    CUmodule module = nullptr;
    CUfunction function = nullptr;

    Compiled(TileLayout layout, std::vector<std::vector<__half>> packedInputs);
    ~Compiled();

    /// Loads the generated Tile IR bytecode into the device.
    void load(const std::string &bytecode, Timing &timing);

    /// Uploads the input into the device.
    void upload();

    /// Launch the kernel.
    void launch();
    void download();
    void unpack(std::vector<__half> &result) const;

    DeviceMemory getDeviceMemory() const;
  };

  /// The Einstein summation this kernel wants to be.
  Einsum einsum;
  std::vector<Tensor> ins;
  TileSizes tileSizes;

  CUdevice device{};
  CUcontext context = nullptr;
  std::unique_ptr<Compiled> compiled;

public:
  Kernel(std::string einsum, std::vector<Tensor> ins, TileSizes tileSizes = {});
  Kernel(const Kernel &) = delete;
  Kernel &operator=(const Kernel &) = delete;

  ~Kernel();

  /// Compiles and packs the current operand values. Recompile after edits.
  Timing compile();

  void upload();
  void launch();
  void download();
  void unpack(std::vector<__half> &result) const;

  [[nodiscard]] CurrentContextGuard makeCtxCurrent() const;

  /// Device bytes allocated for tile data and coordinate metadata.
  DeviceMemory getDeviceMemory() const;

  /// Packed device bytes for one input in the compiled layout.
  size_t getInputBytes(size_t operand) const;
};

} // namespace spruce
