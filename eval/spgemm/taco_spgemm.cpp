#include "Common.h"
#include "taco/tensor.h"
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
  C.compile();
  C.assemble();

  CSRMatrix result;
  BenchmarkResults timings;

  benchmark(warmup, iterations, timings, [&] {
    BenchmarkSample sample;

    C.setNeedsCompute(true);
    C.compute();
    result = copyCSR(C);

    return sample;
  });

} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
