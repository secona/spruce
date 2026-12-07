#include "SpGEMM.h"
#include "taco/tensor.h"
#include <iostream>

using namespace spruce::eval;

static CSRMatrix spgemm(const CSRMatrix &a, const CSRMatrix &b) {
  if (a.values.empty() || b.values.empty())
    return emptyProduct(a, b);

  taco::Tensor<float> A(taco::makeCSR("A", {a.rows, a.cols}, a.rowOffsets,
                                      a.colIndices, a.values));
  taco::Tensor<float> B(taco::makeCSR("B", {b.rows, b.cols}, b.rowOffsets,
                                      b.colIndices, b.values));
  taco::Tensor<float> C("C", {a.rows, b.cols}, taco::CSR);

  taco::IndexVar i("i"), j("j"), k("k");
  C(i, k) = A(i, j) * B(j, k);
  C.compile();
  C.assemble();
  C.compute();
  return copyCSR(C);
}

int main(int argc, char **argv) try {
  auto [a, b] = readSpGEMMInputs(argc, argv);
  printProduct(spgemm(a, b));
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
