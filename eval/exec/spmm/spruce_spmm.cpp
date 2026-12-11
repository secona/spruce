#include "../../common/SpruceBenchmark.h"
#include "spruce/Spruce.h"

using namespace spruce::eval;

int main(int, char **argv) try {
  int warmup = strToInt(argv[1]);
  int iterations = strToInt(argv[2]);
  const char *path = argv[3];
  const char *width = argv[4];

  spruce::init();

  spruce::Tensor a("A");
  a.read(path);

  const int m = a.getSizes()[0];
  const int n = strToInt(width);
  const int k = a.getSizes()[1];

  spruce::Tensor b("B", {k, n});
  b.fillDensely();

  const spruce::TileSizes sizes{32};
  spruce::Kernel kernel("ij,jk->ik", {a, b}, sizes);

  benchmarkSpruce("spmm", warmup, iterations, kernel, m, n,
                  "m=" + std::to_string(m) + " n=" + std::to_string(n) +
                      " k=" + std::to_string(k));
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
