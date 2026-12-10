#include "../../common/CommonSupport.h"
#include "taco/tensor.h"
#include "taco/index_notation/transformations.h"
#include <iostream>

using namespace spruce::eval;

int main(int, char **argv) try {
  int warmup = strToInt(argv[1]);
  int iterations = strToInt(argv[2]);
  const char *aPath = argv[3];
  const char *bPath = argv[4];

  checkCuda(cudaSetDevice(0));
  const auto a = copyCSR(taco::Tensor<double>(taco::read(aPath, taco::CSR)));
  const auto b = copyCSR(taco::Tensor<double>(taco::read(bPath, taco::CSR)));

  taco::Tensor<float> A(taco::makeCSR("A", {a.rows, a.cols}, a.rowOffsets,
                                      a.colIndices, a.values));
  taco::Tensor<float> B(taco::makeCSR("B", {b.rows, b.cols}, b.rowOffsets,
                                      b.colIndices, b.values));
  taco::Tensor<float> C("C", {a.rows, b.cols}, taco::Dense);

  taco::IndexVar i("i"), j("j"), k("k");
  C(i, k) = A(i, j) * B(j, k);

  auto stmt = C.getAssignment().concretize();
  stmt = taco::reorderLoopsTopologically(stmt);
  // Each GPU thread accumulates into a distinct dense output row.
  taco::IndexVar rowBlock("row_block"), rowThread("row_thread");
  constexpr int rowsPerBlock = 32;
  stmt = stmt.split(i, rowBlock, rowThread, rowsPerBlock)
             .parallelize(rowBlock, taco::ParallelUnit::GPUBlock,
                          taco::OutputRaceStrategy::NoRaces)
             .parallelize(rowThread, taco::ParallelUnit::GPUThread,
                          taco::OutputRaceStrategy::NoRaces);
  C.compile(stmt);
  C.assemble();

  CudaEventTimer timer;

  std::vector<float> result(std::size_t(a.rows) * b.cols);
  BenchmarkResults timings("spgemm", "taco");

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
