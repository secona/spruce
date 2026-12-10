#include "../../common/NachoBenchmark.h"
#include "../../common/CommonSupport.h"

using namespace spruce::eval;

int main(int, char **argv) try {
  int warmup = strToInt(argv[1]);
  int iterations = strToInt(argv[2]);
  const char *aPath = argv[3];
  const char *bPath = argv[4];

  auto a = copyCSR(taco::Tensor<double>(taco::read(aPath, taco::CSR)));
  auto b = copyCSR(taco::Tensor<double>(taco::read(bPath, taco::CSR)));

  checkCuda(cudaSetDevice(0));
  CudaEventTimer timer;

  CSRMatrix result;
  BenchmarkResults timings("spgemm", "nacho");
  benchmark(warmup, iterations, timings, [&] {
    BenchmarkResults::Sample sample;

    result = nachoMultiply(a, b, timer, sample);

    return sample;
  });
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
