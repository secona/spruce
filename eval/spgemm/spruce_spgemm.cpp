#include "../common/SpruceBenchmark.h"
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
  const auto &shape = A.getSizes();
  int n = B.getSizes()[1];
  benchmarkSpruce(options, kernel, shape[0], n,
                  "m=" + std::to_string(shape[0]) + " n=" + std::to_string(n) +
                      " k=" + std::to_string(shape[1]));
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
