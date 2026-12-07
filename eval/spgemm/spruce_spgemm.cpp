#include "Common.h"
#include "spruce/Spruce.h"

#include <cstdlib>
#include <iostream>

using namespace spruce::eval;

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions(argc, argv, true);
  if (options.help)
    return 0;
  if (options.jit && setenv("CUDA_CACHE_DISABLE", "1", 1) != 0)
    throw std::runtime_error("failed to disable the CUDA JIT cache");
  auto [aPath, bPath] = options.paths;
  spruce::init();

  spruce::Tensor A("A"), B("B");
  A.read(aPath);
  B.read(bPath);

  spruce::Kernel kernel("ij,jk->ik", {A, B});
  const auto setupStart = BenchmarkClock::now();
  const auto compilation = kernel.compile();
  const auto setup = elapsedMilliseconds(setupStart);
  const auto shape = A.getSizes();

  BenchmarkResults timings;
  if (options.jit) {
    double codegen = 0;
    std::optional<double> jitLoad;
    for (const auto &[label, milliseconds] : compilation.getEntries()) {
      if (label == "codegen-device")
        codegen = milliseconds;
      else if (label == "jit-load")
        jitLoad = milliseconds;
      timings.add(label, milliseconds);
    }
    if (!jitLoad)
      throw std::invalid_argument(
          "JIT timing requires a nonempty tile schedule");
    timings.add("jit-total", codegen + *jitLoad);
    std::cout << "backend=spruce mode=jit dtype=fp16 m=" << shape[0]
              << " n=" << B.getSizes()[1] << " k=" << shape[1] << '\n';
    timings.print();
    return 0;
  }

  std::vector<__half> result;
  std::optional<double> firstResult;
  benchmark(options, timings, [&] {
    const auto start = BenchmarkClock::now();
    const auto phases = kernel.runTimed(result);
    const auto stop = BenchmarkClock::now();
    if (!firstResult)
      firstResult = elapsedMilliseconds(setupStart, stop);
    BenchmarkSample sample;
    sample.reserve(phases.getEntries().size() + 1);
    for (const auto &[label, milliseconds] : phases.getEntries())
      sample.emplace_back(label, milliseconds);
    sample.emplace_back("prepared-multiply", elapsedMilliseconds(start, stop));
    return sample;
  });
  double compilerTime = 0;
  for (const auto &[label, milliseconds] : compilation.getEntries()) {
    if (label == "codegen-device" || label == "jit-load")
      compilerTime += milliseconds;
    timings.add(label, milliseconds);
  }
  timings.add("setup", setup);
  timings.add("first-result", *firstResult);
  timings.add("whole-multiply", *firstResult - compilerTime);

  size_t nnz = 0;
  double sum = 0;
  for (__half value : result) {
    float entry = __half2float(value);
    nnz += entry != 0.0f;
    sum += entry;
  }
  std::cout << A.getSizes()[0] << 'x' << B.getSizes()[1] << " nonzero=" << nnz
            << " sum=" << sum << '\n';
  std::cout << "backend=spruce device=cuda dtype=fp16 output=dense\n";
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
