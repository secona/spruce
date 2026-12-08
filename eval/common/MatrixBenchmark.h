#pragma once

#include "./CUDAEvent.h"
#include "./CSRMatrix.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace spruce::eval {

inline void checkCuda(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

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

} // namespace spruce::eval
