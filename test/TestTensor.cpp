#include "spruce/Tensor.h"

#include <string>
#undef NDEBUG
#include <cassert>

using namespace spruce;

static Tensor readMatrix(const char *filename) {
  Tensor matrix("A");
  matrix.read(std::string(TEST_DATA_DIR) + "/" + filename);
  return matrix;
}

void testEqualValuesAcrossStorageFormats() {
  auto sparse = readMatrix("base.mtx");
  Tensor dense("dense", {2, 3});
  auto data = dense.getData();
  data.insert({0, 1}, 1.0f);

  assert(dense == sparse);
  assert(sparse == dense);
}

void testDifferentShapes() {
  auto a = readMatrix("base.mtx");
  auto b = readMatrix("different_shape.mtx");
  assert(!(a == b));
}

void testDifferentValues() {
  auto a = readMatrix("base.mtx");
  auto b = readMatrix("different_value.mtx");
  assert(!(a == b));
}

void testDifferentCoordinates() {
  auto a = readMatrix("base.mtx");
  auto b = readMatrix("different_coordinate.mtx");
  assert(!(a == b));
}

void testExtraNonzero() {
  auto a = readMatrix("base.mtx");
  auto b = readMatrix("extra_nonzero.mtx");
  assert(!(a == b));
  assert(!(b == a));
}

int main() {
  testEqualValuesAcrossStorageFormats();
  testDifferentShapes();
  testDifferentValues();
  testDifferentCoordinates();
  testExtraNonzero();
}
