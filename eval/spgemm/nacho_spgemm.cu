#include "../common/NachoBenchmark.h"
#include "Common.h"

using namespace spruce::eval;

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions(argc, argv);
  if (!options.help)
    benchmarkCUDA(options, "nacho", nachoMultiply);
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
