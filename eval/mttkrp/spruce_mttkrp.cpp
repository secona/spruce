#include "../common/SpruceBenchmark.h"
#include "spruce/Spruce.h"

#include <cstdlib>
#include <iostream>

using namespace spruce::eval;

int main(int argc, char **argv) try {
  const auto options =
      benchmarkOptions<3>(argc, argv, "X.tns B.mtx C.mtx", true);
  if (options.help)
    return 0;
  if (options.jit && setenv("CUDA_CACHE_DISABLE", "1", 1) != 0)
    throw std::runtime_error("failed to disable the CUDA JIT cache");
  auto [xPath, bPath, cPath] = options.paths;
  spruce::init();

  spruce::Tensor X("X"), B("B"), C("C");
  X.read(xPath);
  B.read(bPath);
  C.read(cPath);

  spruce::Kernel kernel("ijk,jr,kr->ir", {X, B, C});
  const auto &shape = X.getSizes();
  int rank = B.getSizes()[1];
  benchmarkSpruce(
      options, kernel, shape[0], rank,
      "i=" + std::to_string(shape[0]) + " j=" + std::to_string(shape[1]) +
          " k=" + std::to_string(shape[2]) + " r=" + std::to_string(rank));
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
