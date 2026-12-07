#pragma once

#include "../Benchmark.h"
#include "spruce/CUDA.h"
#include "taco/tensor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace spruce::eval {

struct CSRMatrix {
  int rows;
  int cols;
  std::vector<int> rowOffsets;
  std::vector<int> colIndices;
  std::vector<float> values;
};

inline BenchmarkOptions<2> benchmarkOptions(int argc, char **argv,
                                            bool allowJit = false) {
  return benchmarkOptions<2>(argc, argv, "A.mtx B.mtx", allowJit,
                             {"./data/G11-real.mtx", "./data/G11-real.mtx"});
}

template <typename T> CSRMatrix copyCSR(const taco::Tensor<T> &tensor) {
  if (tensor.getOrder() != 2)
    throw std::invalid_argument("SpGEMM requires matrices");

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

inline std::pair<CSRMatrix, CSRMatrix>
readSpGEMMInputs(const std::array<const char *, 2> &paths) {
  auto [aPath, bPath] = paths;
  auto a = copyCSR(taco::Tensor<double>(taco::read(aPath, taco::CSR)));
  auto b = copyCSR(taco::Tensor<double>(taco::read(bPath, taco::CSR)));
  if (a.cols != b.rows)
    throw std::invalid_argument("A's columns must match B's rows");
  return {std::move(a), std::move(b)};
}

inline CSRMatrix emptyProduct(const CSRMatrix &a, const CSRMatrix &b) {
  return {a.rows, b.cols, std::vector<int>(std::size_t(a.rows) + 1), {}, {}};
}

inline void printProduct(const CSRMatrix &result) {
  double sum = std::accumulate(result.values.begin(), result.values.end(), 0.0);
  std::cout << result.rows << 'x' << result.cols
            << " stored=" << result.values.size() << " sum=" << sum << '\n';
}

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

template <typename Multiply>
void benchmarkCUDA(const BenchmarkOptions<2> &options, const char *backend,
                   Multiply multiply) {
  const auto inputs = readSpGEMMInputs(options.paths);
  const auto &a = inputs.first;
  const auto &b = inputs.second;
  std::optional<CudaEventTimer> timer;
  if (!a.values.empty() && !b.values.empty()) {
    checkCuda(cudaSetDevice(0));
    timer.emplace();
  }

  CSRMatrix result;
  BenchmarkResults timings;
  std::optional<double> firstResult;
  benchmark(options, timings, [&] {
    BenchmarkSample sample;
    sample.reserve(6);
    auto start = BenchmarkClock::now();
    if (timer)
      result = multiply(a, b, *timer, sample);
    else
      result = emptyProduct(a, b);
    const auto wholeMultiply = elapsedMilliseconds(start);
    if (!firstResult)
      firstResult = wholeMultiply;
    if (!timer)
      sample.emplace_back("gpu-operation", 0);
    sample.emplace_back("whole-multiply", wholeMultiply);
    return sample;
  });
  timings.add("first-result", *firstResult);
  printProduct(result);
  std::cout << "backend=" << backend << " device=cuda dtype=fp32 output=csr\n";
  timings.print();
}

} // namespace spruce::eval
