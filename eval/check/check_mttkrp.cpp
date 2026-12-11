#include "common.h"
#include "spruce/Spruce.h"
#include "taco/cuda.h"

#include <stdexcept>

namespace {

std::vector<double> referenceMttkrp(const spruce::Tensor &x,
                                    const spruce::Tensor &b,
                                    const spruce::Tensor &c) {
  const int rows = x.getSizes()[0];
  const int rank = b.getSizes()[1];
  const auto left = b.densifyHalfPrecision(false);
  const auto right = c.densifyHalfPrecision(false);
  std::vector<double> result(std::size_t(rows) * rank, 0.0);

  for (const auto &[coordinate, value] : x.getData()) {
    const double entry = __half2float(__float2half(value));
    const auto i = std::size_t(coordinate[0]) * rank;
    const auto j = std::size_t(coordinate[1]) * rank;
    const auto k = std::size_t(coordinate[2]) * rank;
    for (int r = 0; r < rank; ++r)
      result[i + r] += entry * __half2float(left[j + r]) *
                       __half2float(right[k + r]);
  }
  return result;
}

} // namespace

int main(int argc, char **argv) try {
  if (argc != 4) {
    std::cerr << "Usage: check-mttkrp X.tns B.mtx C.mtx\n";
    return 1;
  }

  taco::set_CUDA_codegen_enabled(false);
  if (taco::should_use_CUDA_unified_memory())
    taco::set_CUDA_unified_memory_enabled(false);
  spruce::init();

  spruce::Tensor x("X"), b("B"), c("C");
  x.read(argv[1]);
  b.read(argv[2]);
  c.read(argv[3]);
  const auto &xShape = x.getSizes();
  const auto &bShape = b.getSizes();
  const auto &cShape = c.getSizes();
  if (xShape.size() != 3 || bShape.size() != 2 || cShape.size() != 2 ||
      xShape[1] != bShape[0] || xShape[2] != cShape[0] ||
      bShape[1] != cShape[1] || bShape[1] <= 0)
    throw std::invalid_argument("Incompatible MTTKRP input shapes");

  const auto expected = referenceMttkrp(x, b, c);
  const spruce::TileSizes sizes{32, {{'j', 1}}};
  spruce::Kernel kernel("ijk,jr,kr->ir", {x, b, c}, sizes);
  kernel.compile();
  std::vector<__half> actual;
  {
    auto guard = kernel.makeCtxCurrent();
    kernel.upload();
    kernel.launch();
    kernel.download();
    kernel.unpack(actual);
  }
  if (actual.size() != expected.size())
    throw std::runtime_error("Unexpected MTTKRP output shape");

  const int rank = bShape[1];
  for (std::size_t index = 0; index < expected.size(); ++index)
    assertCorrect(__half2float(actual[index]), expected[index], index / rank,
                  index % rank, "CPU reference");
  std::cout << "MTTKRP OK (" << xShape[0] << 'x' << rank << ")\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
