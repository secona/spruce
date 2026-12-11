#include "../../common/SpruceBenchmark.h"
#include "spruce/Spruce.h"

using namespace spruce::eval;

int main(int, char **argv) try {
  int warmup = strToInt(argv[1]);
  int iterations = strToInt(argv[2]);
  const char *aPath = argv[3];
  const char *bPath = argv[4];

  spruce::init();

  spruce::Tensor A("A");
  A.read(aPath);

  spruce::Tensor B("B");
  B.read(bPath);

  spruce::Kernel kernel("ij,jk->ik", {A, B}, spruce::TileSizes{32});
  const auto &shape = A.getSizes();

  const int n = B.getSizes()[1];

  benchmarkSpruce("spgemm", warmup, iterations, kernel, shape[0], n,
                  "m=" + std::to_string(shape[0]) + " n=" + std::to_string(n) +
                      " k=" + std::to_string(shape[1]));
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
