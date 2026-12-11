#include "spruce/CUDA.h"
#include "spruce/Kernel.h"
#include "taco/cuda.h"

#include <iostream>
#include <vector>
#undef NDEBUG
#include <cassert>

using namespace spruce;

static std::vector<__half> runCompiledKernel(Kernel &kernel) {
  std::vector<__half> result;
  {
    auto guard = kernel.makeCtxCurrent();
    kernel.upload();
    kernel.launch();
    kernel.download();
  }
  kernel.unpack(result);
  return result;
}

static std::vector<__half> runKernel(Kernel &kernel) {
  kernel.compile();
  return runCompiledKernel(kernel);
}

void testMatmul() {
  Tensor A("A"), B("B");
  A.read(TEST_DATA_DIR "/tiles_a.mtx");
  B.read(TEST_DATA_DIR "/tiles_b.mtx");

  Kernel kernel("ij,jk->ik", {A, B});
  auto result = runKernel(kernel);

  assert((result == std::vector<__half>{4, 6, 3, 10, 12, 5, 16, 18, 7}));
}

void testMatvec() {
  Tensor A("A"), v("v", {2});
  A.read(TEST_DATA_DIR "/tiles_a.mtx");

  auto data = v.getData();
  data.insert({0}, 2.0f);
  data.insert({1}, -3.0f);

  Kernel kernel("ij,j->i", {A, v}, {4, {{'i', 2}, {'j', 1}}});
  auto result = runKernel(kernel);

  assert((result == std::vector<__half>{-4, -6, -8}));
}

void testMTTKRP() {
  Tensor X("X"), B("B"), C("C");
  X.read(TEST_DATA_DIR "/mttkrp/x.tns");
  B.read(TEST_DATA_DIR "/mttkrp/b.mtx");
  C.read(TEST_DATA_DIR "/mttkrp/c.mtx");

  Kernel kernel("ijk,jr,kr->ir", {X, B, C});
  auto result = runKernel(kernel);

  std::vector<__half> expected(17 * 2, __float2half(0.0f));
  expected[0] = __float2half(-5.0f);
  expected[1] = __float2half(5.0f);
  expected[32] = __float2half(16.0f);
  expected[33] = __float2half(12.0f);
  assert(result == expected);
}

void testSparseMatmul() {
  Tensor A("A", {17, 17}), B("B", {17, 19});

  auto lhs = A.getData();
  lhs.insert({1, 1}, 2.0f);
  lhs.insert({16, 9}, 3.0f);
  lhs.insert({8, 16}, 7.0f); // B has no entries at reduction index 16.

  auto rhs = B.getData();
  rhs.insert({1, 2}, 4.0f);
  rhs.insert({9, 18}, -2.0f);
  rhs.insert({7, 9}, 5.0f); // A has no entries at reduction index 7.

  Kernel kernel("ij,jk->ik", {A, B});
  auto result = runKernel(kernel);

  std::vector<__half> expected(17 * 19, __float2half(0.0f));
  expected[1 * 19 + 2] = __float2half(8.0f);
  expected[16 * 19 + 18] = __float2half(-6.0f);
  assert(result == expected);

  constexpr size_t tileBytes = 8 * 8 * sizeof(__half);
  auto bytes = kernel.getDeviceMemory();
  assert(bytes.inputBytes == 4 * tileBytes);
  assert(bytes.outputBytes == 2 * tileBytes);
  assert(bytes.metadataBytes > 0);
  assert(bytes.inputBytes + bytes.outputBytes + bytes.metadataBytes <
         (17 * 17 + 2 * 17 * 19) * sizeof(__half));
}

void testEmptySelection() {
  Tensor A("A", {8, 8}), B("B", {8, 8});
  auto lhs = A.getData();
  lhs.insert({1, 3}, 2.0f);
  auto rhs = B.getData();
  rhs.insert({4, 1}, 3.0f);

  Kernel kernel("ij,jk->ik", {A, B});
  auto result = runKernel(kernel);
  assert(result == std::vector<__half>(8 * 8, __float2half(0.0f)));

  auto bytes = kernel.getDeviceMemory();
  assert(bytes.inputBytes == 0 && bytes.outputBytes == 0 &&
         bytes.metadataBytes == 0);
}

void testNoMatchingInputTiles() {
  Tensor A("A", {16, 16}), B("B", {16, 16});
  auto lhs = A.getData();
  lhs.insert({0, 0}, 2.0f);
  lhs.insert({8, 8}, 3.0f);
  auto rhs = B.getData();
  rhs.insert({0, 8}, 4.0f);
  rhs.insert({8, 0}, 5.0f);

  // The axis masks overlap, but no pair of selected tiles has both coordinates
  // in common.
  Kernel kernel("ij,ij->", {A, B});
  auto result = runKernel(kernel);
  assert((result == std::vector<__half>{0}));

  auto bytes = kernel.getDeviceMemory();
  assert(bytes.inputBytes == 0 && bytes.outputBytes == 0 &&
         bytes.metadataBytes == 0);
}

void testScalarReduction() {
  Tensor A("A", {2, 2, 9}), s("s", {});
  auto matrix = A.getData();
  matrix.insert({0, 0, 8}, 2.0f);
  matrix.insert({1, 1, 1}, -1.0f);
  matrix.insert({0, 1, 0}, 20.0f);
  auto scalar = s.getData();
  scalar.insert({}, 3.0f);

  Kernel kernel("iij,->", {A, s});
  auto result = runKernel(kernel);
  assert((result == std::vector<__half>{3}));
}

void testRecompile() {
  Tensor v("v", {17});
  auto data = v.getData();
  data.insert({1}, 3.0f);

  Kernel kernel("i->i", {v});
  auto result = runKernel(kernel);

  std::vector<__half> expected(17, __float2half(0.0f));
  expected[1] = __float2half(3.0f);
  assert(result == expected);

  data.insert({16}, -2.0f);
  result = runCompiledKernel(kernel);
  assert(result == expected);

  result = runKernel(kernel);
  expected[16] = __float2half(-2.0f);
  assert(result == expected);
}

int main() {
  const auto initResult = cuInit(0);
  if (initResult == CUDA_ERROR_NO_DEVICE) {
    std::cerr << "TestCodegenTiles requires a CUDA device\n";
    return 77;
  }
  CHECK_CUDA(initResult);

  // TACO packs host tensors. Spruce compiles and runs the CUDA Tile kernels.
  taco::set_CUDA_codegen_enabled(false);
  if (taco::should_use_CUDA_unified_memory())
    taco::set_CUDA_unified_memory_enabled(false);

  testMatmul();
  testMatvec();
  testMTTKRP();
  testSparseMatmul();
  testEmptySelection();
  testNoMatchingInputTiles();
  testScalarReduction();
  testRecompile();
}
