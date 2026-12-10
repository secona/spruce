#include "MttkrpInputs.h"
#include "taco/index_notation/transformations.h"

using namespace spruce::eval;

int main(int argc, char **argv) try {
  checkCuda(cudaSetDevice(0));
  auto [x, b, c] = readMttkrpInputs(argc, argv);
  const int rows = x.getDimension(0);
  const int rank = b.getDimension(1);
  taco::Tensor<float> result("result", {rows, rank}, taco::Dense);
  taco::IndexVar i("i"), j("j"), k("k"), r("r");
  result(i, r) = x(i, j, k) * b(j, r) * c(k, r);

  auto stmt = result.getAssignment().concretize();
  stmt = stmt.parallelize(i, taco::ParallelUnit::GPUBlock,
                          taco::OutputRaceStrategy::NoRaces)
             .parallelize(r, taco::ParallelUnit::GPUThread,
                          taco::OutputRaceStrategy::NoRaces);
  result.compile(stmt);
  result.assemble();

  std::vector<float> hostResult(std::size_t(rows) * rank);
  CudaEventTimer timer;
  BenchmarkResults timings("mttkrp", "taco");
  benchmark(strToInt(argv[1]), strToInt(argv[2]), timings, [&] {
    result.setNeedsCompute(true);
    timer.start();
    result.compute();
    BenchmarkResults::Sample sample{{"gpu-operation", timer.stop()}};
    const auto *values =
        static_cast<const float *>(result.getStorage().getValues().getData());
    std::copy_n(values, hostResult.size(), hostResult.begin());
    return sample;
  });
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
