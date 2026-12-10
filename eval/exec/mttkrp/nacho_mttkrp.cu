#include "MttkrpInputs.h"
#include "../../common/NachoBenchmark.h"

using namespace spruce::eval;

int main(int argc, char **argv) try {
  useHostMttkrpPreparation();
  const auto inputs = readMttkrpInputs(argc, argv);
  const auto unfolded = unfoldMttkrp(inputs);
  const int rank = inputs.b.getDimension(1);
  const auto entries = std::size_t(unfolded.cols) * rank;
  if (entries > std::size_t(std::numeric_limits<int>::max()))
    throw std::overflow_error("MTTKRP Khatri-Rao product exceeds 32-bit CSR offsets");

  CSRMatrix factors{unfolded.cols, rank,
                    std::vector<int>(std::size_t(unfolded.cols) + 1),
                    std::vector<int>(entries), mttkrpKhatriRao(inputs)};
  for (int row = 0; row < factors.rows; ++row) {
    factors.rowOffsets[row] = row * rank;
    for (int col = 0; col < rank; ++col)
      factors.colIndices[row * rank + col] = col;
  }
  factors.rowOffsets.back() = static_cast<int>(entries);

  checkCuda(cudaSetDevice(0));
  CudaEventTimer timer;
  BenchmarkResults timings("mttkrp", "nacho");
  std::vector<float> result;
  benchmark(strToInt(argv[1]), strToInt(argv[2]), timings, [&] {
    BenchmarkResults::Sample sample;
    const auto csr = nachoMultiply(unfolded, factors, timer, sample);
    result.assign(std::size_t(unfolded.rows) * rank, 0.0f);
    for (int row = 0; row < csr.rows; ++row)
      for (int p = csr.rowOffsets[row]; p < csr.rowOffsets[row + 1]; ++p)
        result[std::size_t(row) * rank + csr.colIndices[p]] = csr.values[p];
    return sample;
  });
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
