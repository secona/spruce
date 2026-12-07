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

void testReadThirdOrderTensor() {
  Tensor tensor("X");
  tensor.read(TEST_DATA_DIR "/mttkrp/x.tns");

  Tensor expected("expected", {17, 9, 10});
  auto data = expected.getData();
  data.insert({0, 0, 0}, 2.0f);
  data.insert({0, 0, 9}, 1.0f);
  data.insert({0, 8, 0}, -3.0f);
  data.insert({16, 1, 9}, 4.0f);
  assert(tensor == expected);
}

int main() {
  testEqualValuesAcrossStorageFormats();
  testDifferentShapes();
  testDifferentValues();
  testDifferentCoordinates();
  testExtraNonzero();
  testReadThirdOrderTensor();
}
