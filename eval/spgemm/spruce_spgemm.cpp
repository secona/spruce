#include "SpGEMM.h"
#include "spruce/Spruce.h"
#include <iostream>

int main(int argc, char **argv) try {
  auto [aPath, bPath] = spruce::eval::matrixPaths(argc, argv);
  spruce::init();

  spruce::Tensor A("A"), B("B");
  A.read(aPath);
  B.read(bPath);

  spruce::Kernel kernel("ij,jk->ik", {A, B});
  kernel.compile();
  std::vector<__half> result;
  kernel.run(result);

  size_t nnz = 0;
  double sum = 0;
  for (__half value : result) {
    float entry = __half2float(value);
    nnz += entry != 0.0f;
    sum += entry;
  }
  std::cout << A.getSizes()[0] << 'x' << B.getSizes()[1] << " nonzero=" << nnz
            << " sum=" << sum << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
