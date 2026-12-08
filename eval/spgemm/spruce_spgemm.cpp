#include "../common/SpruceBenchmark.h"
#include "Common.h"
#include "spruce/Spruce.h"

using namespace spruce::eval;

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions(argc, argv, true);

  auto [aPath, bPath] = options.paths;
  spruce::init();

  spruce::Tensor A("A");
  A.read(aPath);

  spruce::Tensor B("B");
  B.read(bPath);

  spruce::Kernel kernel("ij,jk->ik", {A, B});
  const auto &shape = A.getSizes();

  const int n = B.getSizes()[1];

  benchmarkSpruce(options, kernel, shape[0], n,
                  "m=" + std::to_string(shape[0]) + " n=" + std::to_string(n) +
                      " k=" + std::to_string(shape[1]));
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
