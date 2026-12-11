#include "../../common/SpruceBenchmark.h"
#include "spruce/Spruce.h"

using namespace spruce::eval;

int main(int, char **argv) try {
  int warmup = strToInt(argv[1]);
  int iterations = strToInt(argv[2]);
  const char *xPath = argv[3];
  const char *bPath = argv[4];
  const char *cPath = argv[5];

  spruce::init();

  spruce::Tensor X("X");
  X.read(xPath);

  spruce::Tensor B("B");
  B.read(bPath);

  spruce::Tensor C("C");
  C.read(cPath);

  const spruce::TileSizes sizes{32, {{'j', 1}}};
  spruce::Kernel kernel("ijk,jr,kr->ir", {X, B, C}, sizes);
  const auto &shape = X.getSizes();
  int rank = B.getSizes()[1];

  benchmarkSpruce(
      "mttkrp", warmup, iterations, kernel, shape[0], rank,
      "i=" + std::to_string(shape[0]) + " j=" + std::to_string(shape[1]) +
          " k=" + std::to_string(shape[2]) + " r=" + std::to_string(rank));
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
