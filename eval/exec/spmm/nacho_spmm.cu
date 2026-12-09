#include "../../common/NachoBenchmark.h"
#include "../../common/CommonSupport.h"
#include "Common.h"

using namespace spruce::eval;

int main(int, char **argv) try {
  int warmup = strToInt(argv[1]);
  int iterations = strToInt(argv[2]);
  const char *path = argv[3];
  const char *width = argv[4];

  const auto a = copyCSR(taco::Tensor<double>(taco::read(path, taco::CSR)));

  const int n = strToInt(width);
  const int m = a.rows;
  const int k = a.cols;

  const auto rhsSize = std::size_t(k) * n;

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

  checkCuda(cudaSetDevice(0));
  CudaEventTimer timer;

  std::vector<float> result;
  BenchmarkResults timings;
  benchmark(warmup, iterations, timings, [&] {
    BenchmarkResults::Sample sample;

    auto csr = nachoMultiply(a, b, timer, sample);
    result.assign(std::size_t(m) * n, 0.0f);
    for (int row = 0; row < m; ++row)
      for (int p = csr.rowOffsets[row]; p < csr.rowOffsets[row + 1]; ++p)
        result[std::size_t(row) * n + csr.colIndices[p]] = csr.values[p];

    return sample;
  });
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
