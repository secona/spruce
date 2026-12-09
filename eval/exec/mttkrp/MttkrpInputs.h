#pragma once

#include "../../common/CommonSupport.h"
#include "taco/cuda.h"

#include <limits>

namespace spruce::eval {

inline void useHostMttkrpPreparation() {
  taco::set_CUDA_codegen_enabled(false);
  if (taco::should_use_CUDA_unified_memory())
    taco::set_CUDA_unified_memory_enabled(false);
}

inline taco::Tensor<float> readMttkrpTensor(const char *path, const char *name,
                                           taco::Format format) {
  const taco::Tensor<double> source(taco::read(path, format));
  taco::Tensor<float> tensor(name, source.getDimensions(), format);
  for (const auto &[coordinate, value] : source)
    tensor.insert(coordinate.toVector(), static_cast<float>(value));
  tensor.pack();
  return tensor;
}

struct MttkrpInputs {
  taco::Tensor<float> x;
  taco::Tensor<float> b;
  taco::Tensor<float> c;
};

inline MttkrpInputs readMttkrpInputs(int argc, char **argv) {
  if (argc != 6)
    throw std::invalid_argument("Expected WARMUP ITERATIONS X.tns B.mtx C.mtx");
  auto x = readMttkrpTensor(argv[3], "X", {taco::Dense, taco::Sparse, taco::Sparse});
  auto b = readMttkrpTensor(argv[4], "B", {taco::Dense, taco::Dense});
  auto c = readMttkrpTensor(argv[5], "C", {taco::Dense, taco::Dense});
  if (x.getOrder() != 3 || b.getOrder() != 2 || c.getOrder() != 2 ||
      x.getDimension(1) != b.getDimension(0) ||
      x.getDimension(2) != c.getDimension(0) ||
      b.getDimension(1) != c.getDimension(1) ||
      x.getDimension(0) <= 0 || x.getDimension(1) <= 0 ||
      x.getDimension(2) <= 0 || b.getDimension(1) <= 0)
    throw std::invalid_argument("Incompatible MTTKRP input shapes");
  return {std::move(x), std::move(b), std::move(c)};
}

inline CSRMatrix unfoldMttkrp(const MttkrpInputs &inputs) {
  const auto &x = inputs.x;
  const int rows = x.getDimension(0);
  const int kSize = x.getDimension(2);
  const auto cols = std::size_t(x.getDimension(1)) * kSize;
  const auto maxIndex = std::size_t(std::numeric_limits<int>::max());
  if (cols > maxIndex)
    throw std::overflow_error("MTTKRP unfolding exceeds 32-bit CSR dimensions");

  taco::Tensor<float> unfolded({rows, static_cast<int>(cols)}, taco::CSR);
  std::size_t nnz = 0;
  for (const auto &[coordinate, value] : x) {
    if (value == 0)
      continue;
    if (++nnz > maxIndex)
      throw std::overflow_error("MTTKRP unfolding exceeds 32-bit CSR offsets");
    unfolded.insert({coordinate[0], coordinate[1] * kSize + coordinate[2]}, value);
  }
  unfolded.pack();
  return copyCSR(unfolded);
}

inline std::vector<float> mttkrpKhatriRao(const MttkrpInputs &inputs) {
  const int jSize = inputs.x.getDimension(1);
  const int kSize = inputs.x.getDimension(2);
  const int rank = inputs.b.getDimension(1);
  const auto *b = static_cast<const float *>(inputs.b.getStorage().getValues().getData());
  const auto *c = static_cast<const float *>(inputs.c.getStorage().getValues().getData());
  std::vector<float> product(std::size_t(jSize) * kSize * rank);
  for (int j = 0; j < jSize; ++j)
    for (int k = 0; k < kSize; ++k)
      for (int r = 0; r < rank; ++r)
        product[(std::size_t(j) * kSize + k) * rank + r] =
            b[std::size_t(j) * rank + r] * c[std::size_t(k) * rank + r];
  return product;
}

} // namespace spruce::eval
