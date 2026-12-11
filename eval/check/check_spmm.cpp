// Adapted from:
// https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuSPARSE/spmm_csr/spmm_csr_example.c

#include "../common/CuSparseSupport.h"
#include "common.h"
#include "spruce/Spruce.h"

#include <cmath>

using namespace spruce::eval;

namespace {

constexpr float alpha = 1.0f;
constexpr float beta = 0.0f;
constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto alg = CUSPARSE_SPMM_ALG_DEFAULT;

std::vector<__half> runCuSparse(const CSRMatrix &a,
                                const std::vector<__half> &b, int n) {
  if (a.values.empty())
    return std::vector<__half>(std::size_t(a.rows) * n, __float2half(0.0f));

  std::vector<__half> aValues(a.values.size());
  std::transform(a.values.begin(), a.values.end(), aValues.begin(),
                 [](float value) { return __float2half(value); });

  const int m = a.rows;
  const int k = a.cols;
  std::vector<__half> result(std::size_t(m) * n);

  checkCuda(cudaSetDevice(0));

  // -- Allocate memory in device
  auto dA = uploadCSR(a, aValues);
  auto dB = upload(b);
  auto dC = allocateDevice<__half>(result.size());

  // -- Create cuSPARSE handle
  cusparseHandle_t rawHandle;
  checkCuSparse(cusparseCreate(&rawHandle));
  CuSparseHandle handle(rawHandle, cusparseDestroy);

  // -- Create inputs
  auto matA = createCuSparseCSR(m, k, aValues.size(), dA, CUDA_R_16F);
  auto matB = createCuSparseDense(k, n, dB.get());
  auto matC = createCuSparseDense(m, n, dC.get());

  size_t workspaceBytes = 0;
  checkCuSparse(cusparseSpMM_bufferSize(
      handle.get(), op, op, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      CUDA_R_32F, alg, &workspaceBytes));
  auto workspace = allocateDevice<std::byte>(workspaceBytes);

  checkCuSparse(cusparseSpMM(handle.get(), op, op, &alpha, matA.get(),
                             matB.get(), &beta, matC.get(), CUDA_R_32F, alg,
                             workspace.get()));
  checkCuda(cudaMemcpy(result.data(), dC.get(), result.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost));
  return result;
}

std::vector<__half> runSpruce(const spruce::Tensor &a,
                              const spruce::Tensor &b) {
  spruce::Kernel kernel("ij,jk->ik", {a, b}, spruce::TileSizes{32});
  kernel.compile();

  std::vector<__half> result;
  auto guard = kernel.makeCtxCurrent();
  kernel.upload();
  kernel.launch();
  kernel.download();
  kernel.unpack(result);
  return result;
}

} // namespace

int main(int argc, char **argv) try {
  if (argc != 3) {
    std::cerr << "Usage: check-spmm A.mtx width\n";
    return 1;
  }

  const int cols = strToInt(argv[2]);

  spruce::init();

  spruce::Tensor a("A");
  a.read(argv[1]);

  const int rows = a.getSizes()[0];
  const int inner = a.getSizes()[1];

  spruce::Tensor b("B", {inner, cols});
  b.fillDensely();

  const auto referenceA =
      copyCSR(taco::Tensor<double>(taco::read(argv[1], taco::CSR)));
  if (referenceA.rows != rows || referenceA.cols != inner)
    throw std::runtime_error("SpMM input shapes disagree");

  const auto expected =
      runCuSparse(referenceA, b.densifyHalfPrecision(false), cols);
  const auto actual = runSpruce(a, b);
  if (actual.size() != std::size_t(rows) * cols ||
      actual.size() != expected.size())
    throw std::runtime_error("unexpected SpMM output shape");

  for (std::size_t i = 0; i < expected.size(); ++i) {
    const float reference = __half2float(expected[i]);
    const float value = __half2float(actual[i]);
    assertCorrect(value, reference, i / cols, i % cols);
  }
  std::cout << "SpMM OK (" << rows << 'x' << cols << ")\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
