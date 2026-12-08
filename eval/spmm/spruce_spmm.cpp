#include "../common/SpruceBenchmark.h"
#include "Common.h"
#include "spruce/Spruce.h"

using namespace spruce::eval;

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions<2>(argc, argv, "A.mtx N", true);

  const auto [path, width] = options.paths;
  spruce::init();

  const int n = spmmWidth(width);

  spruce::Tensor a("A");
  a.read(path);

  const int m = a.getSizes()[0];
  const int k = a.getSizes()[1];

  spruce::Tensor b("B", {k, n});
  b.fillDensely();

  const spruce::TileSizes sizes;
  spruce::Kernel kernel("ij,jk->ik", {a, b}, sizes);

  benchmarkSpruce(options, kernel, m, n,
                  "m=" + std::to_string(m) + " n=" + std::to_string(n) +
                      " k=" + std::to_string(k));
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
