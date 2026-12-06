#include "spruce/SparsityPropagation.h"

#include "Utils.h"

using namespace spruce;
using Tiles = std::vector<TileCoordinate>;

static void put(const Tensor &tensor, std::vector<int> coord, float value) {
  auto data = tensor.getData();
  data.insert(coord, value);
}

void testMatmul() {
  // -- A --
  // . x . . . . . . | . x . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // ----------------+-----------------+--
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | x
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // . . . . . . . . | . . . . . . . . | .
  // ----------------+-----------------+--
  // . . . . . . . . | . . . . . . . . | .
  // . x . . . . . . | . . . . . . . . | .
  Tensor a("A", {18, 17});

  put(a, {0, 1}, 2);
  put(a, {17, 1}, 3);
  put(a, {0, 9}, 4);
  put(a, {9, 16}, 5);

  // -- B --
  // . . . . . . . . | . . . . . . . . | . . .
  // x . . . . . . . | . . . . . . . . | . . x
  // . . . . . . . . | . . x . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . .
  // ----------------+-----------------+------
  // . . . . . . . . | . . . . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . x
  // . . . . . . . . | . . . . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . .
  // . . . . . . . . | . . . . . . . . | . . .
  // ----------------+-----------------+------
  // . . . . . . . . | . . . . . . . . | . . .
  Tensor b("B", {17, 19});

  put(b, {1, 0}, 6);
  put(b, {1, 18}, 7);
  put(b, {9, 18}, 8);
  put(b, {2, 10}, 9);

  Einsum einsum("ij,jk->ik", {a, b});
  SparsityPropagation spa(einsum, {a, b});

  assert((spa.inputs[0].getTiles() == Tiles{{0, 0}, {0, 1}, {2, 0}}));
  assert((spa.inputs[1].getTiles() == Tiles{{0, 0}, {0, 2}, {1, 2}}));
  assert((spa.output.getTiles() == Tiles{{0, 0}, {0, 2}, {2, 0}, {2, 2}}));
  assert((spa.output.getShape() == std::vector<int>{18, 19}));

  std::vector<__half> expected(3 * 64, __float2half(0));
  expected[1] = 2;
  expected[64 + 1] = 4;
  expected[128 + 8 + 1] = 3;
  assert(spa.inputs[0].pack(a) == expected);

  TileSizes sizes{4, {{'j', 2}, {'k', 8}}};
  SparsityPropagation custom(einsum, {a, b}, sizes);
  assert((custom.inputs[0].getTileShape() == std::vector<int>{4, 2}));
  assert((custom.inputs[1].getTileShape() == std::vector<int>{2, 8}));
  assert((custom.output.getTiles() == Tiles{{0, 0}, {0, 2}, {4, 0}, {4, 2}}));
}

void testDenseOperand() {
  // -- A --
  // x x x x x x x x | x x x x x x x x
  // x x x x x x x x | x x x x x x x x
  // x x x x x x x x | x x x x x x x x
  // x x x x x x x x | x x x x x x x x
  // x x x x x x x x | x x x x x x x x
  // x x x x x x x x | x x x x x x x x
  // x x x x x x x x | x x x x x x x x
  // x x x x x x x x | x x x x x x x x
  Tensor a("A", {8, 16});

  // -- B --
  // . . . . . . . . | . x . . . . . .
  Tensor b("B", {16});

  // -- C --
  // x x x x x x x x
  Tensor c("C", {8});

  for (int i = 0; i < 8; ++i) {
    put(c, {i}, 1);
    for (int j = 0; j < 16; ++j)
      put(a, {i, j}, j + 1);
  }
  put(b, {9}, 3);

  SparsityPropagation spa(Einsum("ij,j,i->i", {a, b, c}), {a, b, c});

  assert((spa.inputs[0].getTiles() == Tiles{{0, 1}}));
  assert((spa.inputs[1].getTiles() == Tiles{{1}}));
  assert((spa.inputs[2].getTiles() == Tiles{{0}}));
  assert((spa.output.getTiles() == Tiles{{0}}));

  auto packed = spa.inputs[0].pack(a);
  assert(packed.size() == 64);
  for (size_t i = 0; i < packed.size(); ++i)
    assert(__half2float(packed[i]) == 9 + i % 8);
}

void testSparseInput() {
  // -- A --
  // . x .
  // . . .

  // -- A^T --
  // . .
  // x .
  // . .

  Tensor a("A");
  a.read(TEST_DATA_DIR "/base.mtx");

  SparsityPropagation spa(Einsum("ij->ji", {a}), {a}, {1});

  assert(spa.inputs[0].getTileElements() == 1);
  assert((spa.inputs[0].getTiles() == Tiles{{0, 1}}));
  assert((spa.output.getTiles() == Tiles{{1, 0}}));
  assert((spa.inputs[0].pack(a) == std::vector<__half>{1}));
}

void testEmptyContraction() {
  // -- A --
  // . . . . . . . .
  // . . . x . . . .
  // . . . . . . . .
  // . . . . . . . .
  // . . . . . . . .
  // . . . . . . . .
  // . . . . . . . .
  // . . . . . . . .

  // -- B --
  // . . . . . . . .
  // . . . . . . . .
  // . . . . . . . .
  // . . . . . . . .
  // . x . . . . . .
  // . . . . . . . .
  // . . . . . . . .
  // . . . . . . . .

  Tensor a("A", {8, 8}), b("B", {8, 8});
  put(a, {1, 3}, 2);
  put(b, {4, 1}, 3);
  SparsityPropagation spa(Einsum("ij,jk->ik", {a, b}), {a, b});
  assert(spa.inputs[0].getTiles().empty());
  assert(spa.inputs[1].getTiles().empty());
  assert(spa.output.getTiles().empty());
  assert(spa.inputs[0].pack(a).empty());

  Tensor v("V", {0});
  SparsityPropagation sum(Einsum("i->", {v}), {v});
  assert(sum.output.getTiles().empty());
}

void testDisjointOutputRows() {
  // -- A --
  // x . .
  // . x .

  // -- B --
  // . . x
  // x . .

  Tensor a("A", {2, 3}), b("B", {2, 3});
  put(a, {0, 0}, 1);
  put(a, {1, 1}, 1);
  put(b, {1, 0}, 1);
  put(b, {0, 2}, 1);
  // Only reduction index 0 survives. Its entries occupy different rows.
  SparsityPropagation spa(Einsum("ij,ij->i", {a, b}), {a, b});
  assert(spa.output.getTiles().empty());
  assert(spa.inputs[0].getTiles().empty());
  assert(spa.inputs[1].getTiles().empty());
}

void testDiagonalAndScalars() {
  // -- A --
  // . . . . . . . . | . .
  // . . . . . . . . | x .
  // . . . . . . . . | . .
  // . . . . . . . . | . .
  // . . . . . . . . | . .
  // . . . . . . . . | . .
  // . . . . . . . . | . .
  // . . . . . . . . | . .
  // ----------------+-----
  // . . . . . . . . | . .
  // . . . . . . . . | . x

  // -- S --
  // x

  // -- output --
  // x

  Tensor a("A", {10, 10}), s("S", {});
  put(a, {1, 8}, 1);
  put(a, {9, 9}, 5);
  put(s, {}, 2);
  SparsityPropagation spa(Einsum("ii,->", {a, s}), {a, s});
  assert((spa.inputs[0].getTiles() == Tiles{{1, 1}}));
  assert((spa.inputs[1].getTiles() == Tiles{{}}));
  assert((spa.inputs[1].pack(s) == std::vector<__half>{2}));
  assert((spa.output.getTiles() == Tiles{{}}));

  Tensor zero("Z", {});
  SparsityPropagation empty(Einsum("ii,->", {a, zero}), {a, zero});
  assert(empty.output.getTiles().empty());
}

void testInvalidOptions() {
  Tensor a("A", {8, 8});
  Einsum einsum("ij->ji", {a});

  assertThrows<std::invalid_argument>(
      "tile sizes must be positive powers of two",
      [&] { SparsityPropagation spa(einsum, {a}, {3}); });

  assertThrows<std::invalid_argument>("unknown tile size label", [&] {
    SparsityPropagation spa(einsum, {a}, {8, {{'x', 2}}});
  });

  Tensor large("L", {4097});

  assertThrows<std::invalid_argument>(
      "tensor extent outside Adlet mask capacity",
      [&] { SparsityPropagation spa(Einsum("i->i", {large}), {large}); });
}

int main() {
  testMatmul();
  testDenseOperand();
  testSparseInput();
  testEmptyContraction();
  testDisjointOutputRows();
  testDiagonalAndScalars();
  testInvalidOptions();
}
