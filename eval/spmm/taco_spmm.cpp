#include "Common.h"

#include <optional>

using namespace spruce::eval;

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions<2>(argc, argv, "A.mtx N", false);
  if (options.help)
    return 0;
  const auto [path, width] = options.paths;
  const int n = spmmWidth(width);
  const auto a = readSpmmLhs(path);
  const int m = a.rows, k = a.cols;

  const auto setupStart = BenchmarkClock::now();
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
  const auto compileStart = BenchmarkClock::now();
  C.compile();
  const auto assembleStart = BenchmarkClock::now();
  C.assemble();
  const auto assemble = elapsedMilliseconds(assembleStart);

  std::vector<float> result(std::size_t(m) * n);
  BenchmarkResults timings;
  std::optional<double> firstResult;
  benchmark(options, timings, [&] {
    C.setNeedsCompute(true);
    const auto start = BenchmarkClock::now();
    C.compute();
    const auto copyStart = BenchmarkClock::now();
    const auto *values =
        static_cast<const float *>(C.getStorage().getValues().getData());
    std::copy_n(values, result.size(), result.begin());
    const auto stop = BenchmarkClock::now();
    if (!firstResult)
      firstResult = elapsedMilliseconds(setupStart, stop);
    return BenchmarkSample{
        {"compute", elapsedMilliseconds(start, copyStart)},
        {"output-copy", elapsedMilliseconds(copyStart, stop)},
        {"prepared-multiply", elapsedMilliseconds(start, stop)}};
  });

  const auto compile = elapsedMilliseconds(compileStart, assembleStart);
  timings.add("input-setup", elapsedMilliseconds(setupStart, compileStart));
  timings.add("compile", compile);
  timings.add("assemble", assemble);
  timings.add("first-result", *firstResult);
  timings.add("whole-multiply", *firstResult - compile);
  printSpmmProduct(m, n, k, result);
  std::cout << "backend=taco device=cpu dtype=fp32 rhs=dense output=dense\n"
            << "rhs_dense_bytes=" << std::size_t(k) * n * sizeof(float)
            << '\n';
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
