#pragma once

#include "./CommonSupport.h"
#include "spruce/Kernel.h"

#include <cuda.h>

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

void benchmarkSpruce(const char *operation, int warmup, int iterations,
                     Kernel &kernel, int rows,
                     int cols, std::string_view dimensions) {
  const auto compilation = kernel.compile();

  BenchmarkResults timings(operation, "spruce");
  std::vector<__half> result;
  {
    auto guard = kernel.makeCtxCurrent();
    CudaEventTimer timer;
    benchmark(warmup, iterations, timings, [&] {
      BenchmarkResults::Sample sample;

      kernel.upload();
      timer.start();
      kernel.launch();
      sample.emplace_back("gpu-operation", timer.stop());
      kernel.download();
      kernel.unpack(result);

      return sample;
    });
  }
  timings.print();
}

} // namespace spruce::eval
