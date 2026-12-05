#include "spruce/Einsum.h"
#include "Utils.h"

#include <stdexcept>
#undef NDEBUG
#include <cassert>

using namespace spruce;

void testMatmul() {
  auto A = Tensor("A", {1, 2});
  auto B = Tensor("B", {2, 3});
  auto einsum = Einsum("ij,jk->ik", {A, B});

  assert(einsum.ins.size() == 2);
  assert(einsum.ins[0] == "ij");
  assert(einsum.ins[1] == "jk");

  assert(einsum.insSizes.size() == 2);
  assert(einsum.insSizes[0].size() == 2);
  assert(einsum.insSizes[0][0] == 1);
  assert(einsum.insSizes[0][1] == 2);
  assert(einsum.insSizes[1].size() == 2);
  assert(einsum.insSizes[1][0] == 2);
  assert(einsum.insSizes[1][1] == 3);

  assert(einsum.out == "ik");

  assert(einsum.outSizes.size() == 2);
  assert(einsum.outSizes[0] == 1);
  assert(einsum.outSizes[1] == 3);
}

void testMatmulChained() {
  auto A = Tensor("A", {1, 2});
  auto B = Tensor("B", {2, 3});
  auto C = Tensor("C", {3, 4});
  auto einsum = Einsum("ij,jk,kl->il", {A, B, C});

  assert((einsum.indices == llvm::SmallVector<char>{'i', 'j', 'k', 'l'}));
  assert((einsum.parallelIndices == llvm::SmallVector<char>{'i', 'l'}));
  assert((einsum.reductionIndices == llvm::SmallVector<char>{'j', 'k'}));

  assert(einsum.ins.size() == 3);
  assert(einsum.ins[0] == "ij");
  assert(einsum.ins[1] == "jk");
  assert(einsum.ins[2] == "kl");

  assert(einsum.insSizes.size() == 3);
  assert(einsum.insSizes[0].size() == 2);
  assert(einsum.insSizes[0][0] == 1);
  assert(einsum.insSizes[0][1] == 2);
  assert(einsum.insSizes[1].size() == 2);
  assert(einsum.insSizes[1][0] == 2);
  assert(einsum.insSizes[1][1] == 3);
  assert(einsum.insSizes[2].size() == 2);
  assert(einsum.insSizes[2][0] == 3);
  assert(einsum.insSizes[2][1] == 4);

  assert(einsum.out == "il");

  assert(einsum.outSizes.size() == 2);
  assert(einsum.outSizes[0] == 1);
  assert(einsum.outSizes[1] == 4);
}

void testMatvec() {
  auto A = Tensor("A", {1, 2});
  auto v = Tensor("v", {2});
  auto einsum = Einsum("ij,j->i", {A, v});

  assert(einsum.ins.size() == 2);
  assert(einsum.ins[0] == "ij");
  assert(einsum.ins[1] == "j");

  assert(einsum.insSizes.size() == 2);
  assert(einsum.insSizes[0].size() == 2);
  assert(einsum.insSizes[0][0] == 1);
  assert(einsum.insSizes[0][1] == 2);
  assert(einsum.insSizes[1].size() == 1);
  assert(einsum.insSizes[1][0] == 2);

  assert(einsum.out == "i");

  assert(einsum.outSizes.size() == 1);
  assert(einsum.outSizes[0] == 1);
}

void testTranspose() {
  auto A = Tensor("A", {2, 3});
  auto einsum = Einsum("ji->ij", {A});

  assert((einsum.indices == llvm::SmallVector<char>{'j', 'i'}));
  assert((einsum.parallelIndices == llvm::SmallVector<char>{'i', 'j'}));
  assert(einsum.reductionIndices.empty());
}

void testTrace() {
  auto A = Tensor("A", {3, 3});
  auto einsum = Einsum("ii->", {A});

  assert(einsum.indices == llvm::SmallVector<char>{'i'});
  assert(einsum.parallelIndices.empty());
  assert(einsum.reductionIndices == llvm::SmallVector<char>{'i'});
}

void testInvalids() {
  assertThrows<std::invalid_argument>(
      "inconsistent extent for einsum label", [] {
        auto A = Tensor("A", {1, 2});
        auto B = Tensor("B", {3, 3});
        auto einsum = Einsum("ij,jk->ik", {A, B});
      });
}

int main() {
  testMatmul();
  testMatmulChained();
  testMatvec();
  testTranspose();
  testTrace();
  testInvalids();
}
