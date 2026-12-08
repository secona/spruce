#pragma once

#include "taco/tensor.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace spruce::eval {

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

template <typename T> CSRMatrix copyCSR(const taco::Tensor<T> &tensor) {
  if (tensor.getOrder() != 2)
    throw std::invalid_argument("expected a matrix in CSR format");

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

template <std::size_t Count> struct BenchmarkOptions {
  std::array<const char *, Count> paths;
  int warmup = 5;
  int iterations = 30;
  bool jit = false;
  bool help = false;
};

template <std::size_t Count>
BenchmarkOptions<Count>
benchmarkOptions(int argc, char **argv, std::string_view operands,
                 bool allowJit, std::array<const char *, Count> defaults = {}) {
  BenchmarkOptions<Count> options{defaults};
  const bool pathsOptional = defaults.front() != nullptr;
  const std::string operandUsage = pathsOptional
                                       ? " [" + std::string(operands) + "]"
                                       : " " + std::string(operands);
  const std::string usage =
      "usage: " + std::string(argv[0]) + " [--warmup N] [--iterations N]" +
      operandUsage +
      (allowJit ? "\n       " + std::string(argv[0]) + " --jit" + operandUsage
                : "");
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage << '\n';
    options.help = true;
    return options;
  }

  std::size_t paths = 0;
  bool positionalOnly = false;
  bool hasRepeatOptions = false;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (!positionalOnly && arg == "--") {
      positionalOnly = true;
    } else if (!positionalOnly &&
               (arg == "--warmup" || arg == "--iterations")) {
      if (++i == argc)
        throw std::invalid_argument(usage);
      std::string_view value(argv[i]);
      int count;
      auto end = value.data() + value.size();
      auto parsed = std::from_chars(value.data(), end, count);
      int minimum = arg == "--warmup" ? 0 : 1;
      if (parsed.ec != std::errc{} || parsed.ptr != end || count < minimum)
        throw std::invalid_argument(
            std::string(arg) +
            " requires an integer >= " + std::to_string(minimum));
      (arg == "--warmup" ? options.warmup : options.iterations) = count;
      hasRepeatOptions = true;
    } else if (!positionalOnly && allowJit && arg == "--jit") {
      options.jit = true;
    } else {
      if ((!positionalOnly && !arg.empty() && arg.front() == '-') ||
          paths == options.paths.size())
        throw std::invalid_argument(usage);
      options.paths[paths++] = argv[i];
    }
  }
  if ((paths != Count && !(paths == 0 && pathsOptional)) ||
      (options.jit && hasRepeatOptions))
    throw std::invalid_argument(usage);
  return options;
}

using BenchmarkClock = std::chrono::steady_clock;
using BenchmarkSample = std::vector<std::pair<std::string, double>>;

inline double
elapsedMilliseconds(BenchmarkClock::time_point start,
                    BenchmarkClock::time_point stop = BenchmarkClock::now()) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

class BenchmarkResults {
  std::map<std::string, std::vector<double>> samples;

public:
  void add(const std::string &phase, double milliseconds) {
    samples[phase].push_back(milliseconds);
  }

  void add(const BenchmarkSample &sample) {
    for (const auto &[phase, milliseconds] : sample)
      add(phase, milliseconds);
  }

  void print() const {
    for (const auto &[phase, values] : samples) {
      auto sorted = values;
      std::sort(sorted.begin(), sorted.end());
      const std::size_t middle = sorted.size() / 2;
      const double median =
          (sorted[(sorted.size() - 1) / 2] + sorted[middle]) / 2;
      std::cout << "phase=" << phase << " median_ms=" << median
                << " min_ms=" << sorted.front() << " max_ms=" << sorted.back()
                << " n=" << sorted.size() << '\n';
    }
  }
};

template <std::size_t Count, typename Measure>
void benchmark(const BenchmarkOptions<Count> &options,
               BenchmarkResults &results, Measure measure) {
  for (int i = 0; i < options.warmup; ++i)
    measure();
  for (int i = 0; i < options.iterations; ++i)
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
  if (values.size() != matrix.values.size())
    throw std::invalid_argument("CSR values size does not match matrix nnz");
  return {upload(matrix.rowOffsets), upload(matrix.colIndices), upload(values)};
}

} // namespace spruce::eval
