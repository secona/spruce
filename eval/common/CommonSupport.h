#pragma once

#include "taco/tensor.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace spruce::eval {

inline int strToInt(const char *arg) {
  return std::atoi(arg);
}

inline float denseRhsValue(int row, int col) {
  return 0.25f * (1 + (row % 4 + col % 4) % 4);
}

/// Fill and pack a tensor using the dense RHS pattern on its first two axes.
inline void fillDense(taco::Tensor<float> &tensor) {
  const auto &shape = tensor.getDimensions();
  std::vector<int> coordinate(shape.size());
  auto visit = [&](auto &&self, std::size_t axis) -> void {
    if (axis == shape.size()) {
      int row = coordinate.empty() ? 0 : coordinate[0];
      int col = coordinate.size() < 2 ? 0 : coordinate[1];
      tensor.insert(coordinate, denseRhsValue(row, col));
      return;
    }
    for (int i = 0; i < shape[axis]; ++i) {
      coordinate[axis] = i;
      self(self, axis + 1);
    }
  };
  visit(visit, 0);
  tensor.pack();
}

inline void checkCuda(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

/// Wrapper around CUDA events. This is used to time kernels.
///
/// https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-events
class CudaEventTimer {
  using CudaEvent = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>,
                                    decltype(&cudaEventDestroy)>;

  /// Helper to create a CUDA event.
  static CudaEvent createEvent() {
    cudaEvent_t event;
    checkCuda(cudaEventCreate(&event));
    // Create CudaEvent with destroy as the clean up function.
    return CudaEvent(event, cudaEventDestroy);
  }

  /// The start of the timer.
  CudaEvent begin = createEvent();
  /// The end of the timer.
  CudaEvent end = createEvent();

public:
  /// Starts the timer by recording the begin event.
  void start() { checkCuda(cudaEventRecord(begin.get(), nullptr)); }

  /// Stops the timer by recording the end event and subtracting end and begin.
  double stop() {
    checkCuda(cudaEventRecord(end.get(), nullptr));
    checkCuda(cudaEventSynchronize(end.get()));
    float milliseconds;
    checkCuda(cudaEventElapsedTime(&milliseconds, begin.get(), end.get()));
    return milliseconds;
  }
};

struct CSRMatrix {
  int rows;
  int cols;
  std::vector<int> rowOffsets;
  std::vector<int> colIndices;
  std::vector<float> values;
};

inline CSRMatrix emptyProduct(const CSRMatrix &a, const CSRMatrix &b) {
  return {a.rows, b.cols, std::vector<int>(std::size_t(a.rows) + 1), {}, {}};
}

template <typename T> CSRMatrix copyCSR(const taco::Tensor<T> &tensor) {
  int *rowOffsets, *colIndices;
  T *values;
  taco::getCSRArrays(tensor, &rowOffsets, &colIndices, &values);
  int rows = tensor.getDimension(0);
  int nnz = rowOffsets[rows];
  CSRMatrix matrix{
      rows, tensor.getDimension(1),
      std::vector<int>(rowOffsets, rowOffsets + std::size_t(rows) + 1),
      std::vector<int>(nnz), std::vector<float>(nnz)};
  if (nnz != 0) {
    std::copy_n(colIndices, nnz, matrix.colIndices.begin());
    std::copy_n(values, nnz, matrix.values.begin());
  }
  return matrix;
}


class BenchmarkResults {
public:
  using Sample = std::vector<std::pair<std::string, double>>;

  BenchmarkResults(std::string operation, std::string backend)
      : operation(std::move(operation)), backend(std::move(backend)) {}

  void add(const std::string &phase, double milliseconds) {
    samples[phase].push_back(milliseconds);
  }

  void add(const Sample &sample) {
    for (const auto &[phase, milliseconds] : sample)
      add(phase, milliseconds);
  }

  void print() const {
    std::cout << std::setprecision(9);
    for (const auto &[phase, values] : samples) {
      for (const auto &value : values) {
        std::cout << operation << ',' << backend << ',' << phase << ',' << value
                  << '\n';
      }
    }
  }

private:
  std::string operation;
  std::string backend;
  std::map<std::string, std::vector<double>> samples;
};

template <typename Measure>
void benchmark(int warmup, int iterations, BenchmarkResults &results,
               Measure measure) {
  for (int i = 0; i < warmup; ++i)
    measure();
  for (int i = 0; i < iterations; ++i)
    results.add(measure());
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

template <typename T>
void copyInput(const std::vector<T> &host, T *device) {
  if (!host.empty())
    checkCuda(cudaMemcpy(device, host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice));
}

template <typename T> DevicePtr<T> upload(const std::vector<T> &host) {
  auto device = allocateDevice<T>(host.size());
  copyInput(host, device.get());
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

template <typename T> struct DeviceCSRData {
  DevicePtr<int> rowOffsets;
  DevicePtr<int> colIndices;
  DevicePtr<T> values;

  CSRMatrix download(int rows, int cols, std::size_t nnz) const {
    return {rows, cols, eval::download(rowOffsets.get(), std::size_t(rows) + 1),
            eval::download(colIndices.get(), nnz),
            eval::download(values.get(), nnz)};
  }
};

using DeviceCSR = DeviceCSRData<float>;

inline DeviceCSR allocCSR(int nRowOffset) {
  return {allocateDevice<int>(std::size_t(nRowOffset) + 1), {}, {}};
}

inline DeviceCSR uploadCSR(const CSRMatrix &matrix) {
  return {upload(matrix.rowOffsets), upload(matrix.colIndices),
          upload(matrix.values)};
}

template <typename T>
DeviceCSRData<T> uploadCSR(const CSRMatrix &matrix,
                           const std::vector<T> &values) {
  return {upload(matrix.rowOffsets), upload(matrix.colIndices), upload(values)};
}

} // namespace spruce::eval
