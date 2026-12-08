#pragma once

#include "./Benchmark.h"
#include "spruce/Kernel.h"

#include <optional>

namespace spruce::eval {

inline void printDenseProduct(int rows, int cols,
                              const std::vector<__half> &result) {
  std::size_t nnz = 0;
  double sum = 0;
  for (__half value : result) {
    float entry = __half2float(value);
    nnz += entry != 0.0f;
    sum += entry;
  }
  std::cout << rows << 'x' << cols << " nonzero=" << nnz << " sum=" << sum
            << '\n';
}

template <std::size_t Count>
void benchmarkSpruce(const BenchmarkOptions<Count> &options, Kernel &kernel,
                     int rows, int cols, std::string_view dimensions) {
  const auto setupStart = BenchmarkClock::now();
  const auto compilation = kernel.compile();
  const auto setup = elapsedMilliseconds(setupStart);

  BenchmarkResults timings;
  std::vector<__half> result;
  std::optional<double> firstResult;
  if (!options.jit) {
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
      sample.emplace_back("prepared-multiply",
                          elapsedMilliseconds(start, stop));
      return sample;
    });
  }

  double compilerTime = 0;
  bool hasJitLoad = false;
  for (const auto &[label, milliseconds] : compilation.getEntries()) {
    if (label == "codegen-device" || label == "jit-load")
      compilerTime += milliseconds;
    hasJitLoad = hasJitLoad || label == "jit-load";
    timings.add(label, milliseconds);
  }
  if (options.jit) {
    if (!hasJitLoad)
      throw std::invalid_argument(
          "JIT timing requires a nonempty tile schedule");
    timings.add("jit-total", compilerTime);
    std::cout << "backend=spruce mode=jit dtype=fp16 " << dimensions << '\n';
    timings.print();
    return;
  }

  timings.add("setup", setup);
  timings.add("first-result", *firstResult);
  timings.add("whole-multiply", *firstResult - compilerTime);

  printDenseProduct(rows, cols, result);
  std::cout << "backend=spruce device=cuda dtype=fp16 output=dense\n";
  timings.print();
}

} // namespace spruce::eval
