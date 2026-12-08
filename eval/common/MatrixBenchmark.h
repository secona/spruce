#pragma once

#include "./CUDAEvent.h"
#include "./CSRMatrix.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace spruce::eval {

struct DeviceFree {
  void operator()(void *ptr) const { cudaFree(ptr); }
};

template <typename T> using DevicePtr = std::unique_ptr<T, DeviceFree>;

template <typename T> DevicePtr<T> allocateDevice(std::size_t count) {
  void *ptr = nullptr;
  if (count != 0)
    checkCuda(cudaMalloc(&ptr, count * sizeof(T)));
  return DevicePtr<T>(static_cast<T *>(ptr));
}

template <typename T> DevicePtr<T> upload(const std::vector<T> &host) {
  auto device = allocateDevice<T>(host.size());
  if (!host.empty())
    checkCuda(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice));
  return device;
}

template <typename T>
std::vector<T> download(const T *device, std::size_t count) {
  std::vector<T> host(count);
  if (count != 0)
    checkCuda(cudaMemcpy(host.data(), device, count * sizeof(T),
                         cudaMemcpyDeviceToHost));
  return host;
}

struct DeviceCSR {
  DevicePtr<int> rowOffsets;
  DevicePtr<int> colIndices;
  DevicePtr<float> values;

  CSRMatrix download(int rows, int cols, std::size_t nnz) const {
    return {rows, cols, eval::download(rowOffsets.get(), std::size_t(rows) + 1),
            eval::download(colIndices.get(), nnz),
            eval::download(values.get(), nnz)};
  }
};

inline DeviceCSR uploadCSR(const CSRMatrix &matrix) {
  return {upload(matrix.rowOffsets), upload(matrix.colIndices),
          upload(matrix.values)};
}

} // namespace spruce::eval
