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

  const auto a = copyCSR(taco::Tensor<double>(taco::read(aPath, taco::CSR)));
  const auto b = copyCSR(taco::Tensor<double>(taco::read(bPath, taco::CSR)));

  taco::Tensor<float> A(taco::makeCSR("A", {a.rows, a.cols}, a.rowOffsets,
                                      a.colIndices, a.values));
  taco::Tensor<float> B(taco::makeCSR("B", {b.rows, b.cols}, b.rowOffsets,
                                      b.colIndices, b.values));
  taco::Tensor<float> C("C", {a.rows, b.cols}, taco::CSR);

  taco::IndexVar i("i"), j("j"), k("k");
  C(i, k) = A(i, j) * B(j, k);

  auto stmt = C.getAssignment().concretize();
  stmt = taco::reorderLoopsTopologically(stmt);
  const auto resultTensor =
      C.getAssignment().getLhs().getTensorVar();
  stmt = stmt.assemble(resultTensor, taco::AssembleStrategy::Insert, true);
  auto queryStatement = stmt.as<taco::Assemble>().getQueries();
  taco::IndexVar query;
  if (taco::isa<taco::Where>(queryStatement)) {
    query = queryStatement.as<taco::Where>().getConsumer().as<taco::Forall>()
                .getIndexVar();
  } else {
    query = queryStatement.as<taco::Forall>().getIndexVar();
  }
  stmt = stmt.parallelize(i, taco::ParallelUnit::GPUBlock,
                          taco::OutputRaceStrategy::NoRaces)
             .parallelize(query, taco::ParallelUnit::GPUThread,
                          taco::OutputRaceStrategy::NoRaces);
  C.compile(stmt);
  C.assemble();

  checkCuda(cudaSetDevice(0));
  CudaEventTimer timer;

  CSRMatrix result;
  BenchmarkResults timings;

  benchmark(warmup, iterations, timings, [&] {
    BenchmarkResults::Sample sample;

    C.setNeedsCompute(true);
    timer.start();
    C.compute();
    sample.emplace_back("gpu-operation", timer.stop());
    result = copyCSR(C);

    return sample;
  });
  timings.print();

} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
