#include "../common/SpruceBenchmark.h"
#include "spruce/Spruce.h"

using namespace spruce::eval;

int main(int argc, char **argv) try {
  const auto options =
      benchmarkOptions<3>(argc, argv, "X.tns B.mtx C.mtx", true);

  auto [xPath, bPath, cPath] = options.paths;
  spruce::init();

  spruce::Tensor X("X");
  X.read(xPath);

  spruce::Tensor B("B");
  B.read(bPath);

  spruce::Tensor C("C");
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
