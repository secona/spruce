#pragma once

#include "spruce/SparsityPropagation.h"

#include <cuda.h>

namespace spruce {

/// Compact f16 device storage. Keep its CUDA context current during use and
/// destruction. Pointer indices follow TileSelection::getTiles().
class DeviceTiles {
  // Points to device memory.
  CUdeviceptr data = 0;

  size_t tileElements;
  size_t nElements;

public:
  explicit DeviceTiles(const TileSelection &selection);
  DeviceTiles(size_t tileElements, size_t tileCount);
  DeviceTiles(DeviceTiles &&other) noexcept;

  DeviceTiles(const DeviceTiles &) = delete;
  DeviceTiles &operator=(const DeviceTiles &) = delete;

  ~DeviceTiles();

  CUdeviceptr getTilePointer(size_t index) const;
  size_t getBytesize() const { return nElements * sizeof(__half); }

  /// Copy data from host to device.
  void upload(llvm::ArrayRef<__half> packed);

  /// Copy data from device to host.
  void download(llvm::MutableArrayRef<__half> packed) const;
};

} // namespace spruce
