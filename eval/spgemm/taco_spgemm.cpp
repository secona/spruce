#include "Common.h"
#include "taco/tensor.h"
#include <iostream>

using namespace spruce::eval;

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions(argc, argv);
  if (options.help)
    return 0;
  auto [a, b] = readSpGEMMInputs(options.paths);
  if (a.values.empty() || b.values.empty()) {
    printProduct(emptyProduct(a, b));
    return 0;
  }

  const auto setupStart = BenchmarkClock::now();
  taco::Tensor<float> A(taco::makeCSR("A", {a.rows, a.cols}, a.rowOffsets,
                                      a.colIndices, a.values));
  taco::Tensor<float> B(taco::makeCSR("B", {b.rows, b.cols}, b.rowOffsets,
                                      b.colIndices, b.values));
  taco::Tensor<float> C("C", {a.rows, b.cols}, taco::CSR);

  taco::IndexVar i("i"), j("j"), k("k");
  C(i, k) = A(i, j) * B(j, k);
  const auto compileStart = BenchmarkClock::now();
  C.compile();
  const auto assembleStart = BenchmarkClock::now();
  C.assemble();
  const auto assemble = elapsedMilliseconds(assembleStart);

  CSRMatrix result;
  BenchmarkResults timings;
  std::optional<double> firstResult;
  benchmark(options, timings, [&] {
    C.setNeedsCompute(true);
    const auto computeStart = BenchmarkClock::now();
    C.compute();
    const auto copyStart = BenchmarkClock::now();
    result = copyCSR(C);
    const auto stop = BenchmarkClock::now();
    if (!firstResult)
      firstResult = elapsedMilliseconds(setupStart, stop);
    return BenchmarkSample{
        {"compute", elapsedMilliseconds(computeStart, copyStart)},
        {"output-copy", elapsedMilliseconds(copyStart, stop)},
        {"prepared-multiply", elapsedMilliseconds(computeStart, stop)}};
  });

  timings.add("input-setup", elapsedMilliseconds(setupStart, compileStart));
  const auto compile = elapsedMilliseconds(compileStart, assembleStart);
  timings.add("compile", compile);
  timings.add("assemble", assemble);
  timings.add("first-result", *firstResult);
  timings.add("whole-multiply", *firstResult - compile);
  printProduct(result);
  std::cout << "backend=taco device=cpu dtype=fp32 output=csr\n";
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
