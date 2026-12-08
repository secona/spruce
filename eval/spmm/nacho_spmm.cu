#include "../common/NachoBenchmark.h"
#include "Common.h"

#include <limits>

using namespace spruce::eval;

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions<2>(argc, argv, "A.mtx N", false);
  if (options.help)
    return 0;
  const auto [path, width] = options.paths;
  const int n = spmmWidth(width);
  const auto a = readSpmmLhs(path);
  const int m = a.rows, k = a.cols;
  const auto rhsSize = std::size_t(k) * n;
  if (std::max({rhsSize, std::size_t(m) * n, a.values.size() * n}) >
      static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("Nacho SpMM exceeds 32-bit indexing");

  // The existing Nacho kernel takes CSR for both operands.
  CSRMatrix b{k, n, std::vector<int>(std::size_t(k) + 1),
              std::vector<int>(rhsSize), std::vector<float>(rhsSize)};
  for (int row = 0; row < k; ++row) {
    b.rowOffsets[row] = row * n;
    for (int col = 0; col < n; ++col) {
      b.colIndices[row * n + col] = col;
      b.values[row * n + col] = denseRhsValue(row, col);
    }
  }
  b.rowOffsets[k] = static_cast<int>(rhsSize);

  std::optional<spruce::eval::CudaEventTimer> timer;
  if (!a.values.empty()) {
    checkCuda(cudaSetDevice(0));
    timer.emplace();
  }
  std::vector<float> result;
  BenchmarkResults timings;
  std::optional<double> firstResult;
  benchmark(options, timings, [&] {
    BenchmarkSample sample;
    const auto start = BenchmarkClock::now();
    auto csr = timer ? nachoMultiply(a, b, *timer, sample) : emptyProduct(a, b);
    const auto unpackStart = BenchmarkClock::now();
    result.assign(std::size_t(m) * n, 0.0f);
    for (int row = 0; row < m; ++row)
      for (int p = csr.rowOffsets[row]; p < csr.rowOffsets[row + 1]; ++p)
        result[std::size_t(row) * n + csr.colIndices[p]] = csr.values[p];
    const auto stop = BenchmarkClock::now();
    const auto whole = elapsedMilliseconds(start, stop);
    if (!firstResult)
      firstResult = whole;
    if (!timer)
      sample.emplace_back("gpu-operation", 0);
    sample.emplace_back("unpack", elapsedMilliseconds(unpackStart, stop));
    sample.emplace_back("whole-multiply", whole);
    return sample;
  });
  timings.add("first-result", *firstResult);
  printSpmmProduct(m, n, k, result);
  std::cout << "backend=nacho device=cuda dtype=fp32 rhs=full-csr"
               " kernel=spgemm kernel_output=csr output=dense\n"
            << "rhs_dense_bytes=" << rhsSize * sizeof(float)
            << " rhs_csr_bytes=" << rhsSize * sizeof(float) +
                                       (b.rowOffsets.size() + rhsSize) *
                                           sizeof(int)
            << '\n';
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
