#pragma once

#include "../common/Benchmark.h"
#include "../common/MatrixBenchmark.h"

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

inline BenchmarkOptions<2> benchmarkOptions(int argc, char **argv,
                                            bool allowJit = false) {
  return benchmarkOptions<2>(argc, argv, "A.mtx B.mtx", allowJit,
                             {"./data/G11-real.mtx", "./data/G11-real.mtx"});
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
