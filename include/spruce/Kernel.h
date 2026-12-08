#pragma once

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
    CUevent launchStart = nullptr;
    CUevent launchStop = nullptr;

    Compiled(TileLayout layout, std::vector<std::vector<__half>> packedInputs);
    ~Compiled();

    /// Loads the generated Tile IR bytecode into the device.
    void load(const std::string &bytecode, Timing &timing);

    /// Uploads the input into the device.
    void upload();

    /// Launch the kernel.
    void launch(Timing *deviceTiming);

    DeviceMemory getDeviceMemory() const;
  };

  /// The Einstein summation this kernel wants to be.
  Einsum einsum;
  std::vector<Tensor> ins;
  TileSizes tileSizes;

  CUdevice device{};
  CUcontext context = nullptr;
  std::unique_ptr<Compiled> compiled;

  Timing run(std::vector<__half> *result, bool timeDevice = false);

public:
  Kernel(std::string einsum, std::vector<Tensor> ins, TileSizes tileSizes = {});
  Kernel(const Kernel &) = delete;
  Kernel &operator=(const Kernel &) = delete;

  ~Kernel();

  /// Compiles and packs the current operand values. Recompile after edits.
  Timing compile();
  /// Launches the compiled kernel.
  Timing run();
  /// Also reconstructs the result in row-major order.
  Timing run(std::vector<__half> &result);
  /// Reconstructs the result and measures the launch with CUDA events.
  Timing runTimed(std::vector<__half> &result);
  /// Device bytes allocated for tile data and coordinate metadata.
  DeviceMemory getDeviceMemory() const;
  /// Packed device bytes for one input in the compiled layout.
  size_t getInputBytes(size_t operand) const;
};

} // namespace spruce
