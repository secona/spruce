#include "Common.h"
#include "taco/tensor.h"
#include "taco/index_notation/transformations.h"
#include "../common/CommonSupport.h"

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

  taco::Tensor<float> A(
      taco::makeCSR("A", {m, k}, a.rowOffsets, a.colIndices, a.values));

  taco::Tensor<float> B("B", {k, n}, taco::Dense);
  for (int row = 0; row < k; ++row)
    for (int col = 0; col < n; ++col)
      B.insert({row, col}, denseRhsValue(row, col));
  B.pack();

  taco::Tensor<float> C("C", {m, n}, taco::Dense);

  taco::IndexVar i("i"), j("j"), l("k");
  C(i, l) = A(i, j) * B(j, l);

  auto stmt = C.getAssignment().concretize();
  stmt = stmt.parallelize(i, taco::ParallelUnit::GPUBlock,
                          taco::OutputRaceStrategy::NoRaces)
             .parallelize(l, taco::ParallelUnit::GPUThread,
                          taco::OutputRaceStrategy::NoRaces);
  C.compile(stmt);
  C.assemble();

  std::vector<float> result(std::size_t(m) * n);
  checkCuda(cudaSetDevice(0));
  CudaEventTimer timer;
  BenchmarkResults timings;
  benchmark(warmup, iterations, timings, [&] {
    BenchmarkResults::Sample sample;

    C.setNeedsCompute(true);
    timer.start();
    C.compute();
    sample.emplace_back("gpu-operation", timer.stop());
    const auto *values =
        static_cast<const float *>(C.getStorage().getValues().getData());
    std::copy_n(values, result.size(), result.begin());

    return sample;
  });
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
