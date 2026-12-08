#include "../common/NachoBenchmark.h"
#include "Common.h"

using namespace spruce::eval;

int main(int, char **argv) try {
  int warmup = strToInt(argv[1]);
  int iterations = strToInt(argv[2]);
  const std::array<const char *, 2> paths{argv[3], argv[4]};
  auto [a, b] = readSpGEMMInputs(paths);

  std::optional<CudaEventTimer> timer;
  if (!a.values.empty() && !b.values.empty()) {
    checkCuda(cudaSetDevice(0));
    timer.emplace();
  }

  CSRMatrix result;
  BenchmarkResults timings;
  std::optional<double> firstResult;
  benchmark(warmup, iterations, timings, [&] {
    BenchmarkSample sample;
    const auto start = BenchmarkClock::now();
    if (timer)
      result = nachoMultiply(a, b, *timer, sample);
    else
      result = emptyProduct(a, b);
    const auto stop = BenchmarkClock::now();
    const auto whole = elapsedMilliseconds(start, stop);
    if (!firstResult)
      firstResult = whole;
    if (!timer)
      sample.emplace_back("gpu-operation", 0);
    sample.emplace_back("whole-multiply", whole);
    return sample;
  });
  timings.add("first-result", *firstResult);
  printSpGEMMProduct(result);
  std::cout << "backend=nacho device=cuda dtype=fp32 output=csr\n";
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
