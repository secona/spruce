// Adapted from:
// https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuSPARSE/spgemm/spgemm_example.c

#include "../common/CuSparseSupport.h"
#include "common.h"
#include "spruce/Spruce.h"

#include <cmath>

using namespace spruce::eval;

namespace {

constexpr float alpha = 1.0f;
constexpr float beta = 0.0f;
constexpr auto opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto computeType = CUDA_R_32F;
constexpr auto alg = CUSPARSE_SPGEMM_DEFAULT;

CSRMatrix runCuSparse(const CSRMatrix &a, const CSRMatrix &b) {
  checkCuda(cudaSetDevice(0));

  // -- Allocate memory in device
  auto dA = uploadCSR(a);
  auto dB = uploadCSR(b);
  auto dC = allocCSR(std::size_t(a.rows) + 1);
  checkCuda(cudaStreamSynchronize(nullptr));

  // -- Create cuSPARSE handle
  cusparseHandle_t rawHandle;
  checkCuSparse(cusparseCreate(&rawHandle));
  CuSparseHandle handle(rawHandle, cusparseDestroy);

  // -- Create inputs
  auto matA = createCuSparseCSR(a.rows, a.cols, a.values.size(), dA);
  auto matB = createCuSparseCSR(b.rows, b.cols, b.values.size(), dB);
  auto matC = createCuSparseCSR(a.rows, b.cols, 0, dC);

  // -- Create SpGEMM descriptor
  cusparseSpGEMMDescr_t rawSpGEMMDesc;
  checkCuSparse(cusparseSpGEMM_createDescr(&rawSpGEMMDesc));
  CuSparseSpGEMM spgemmDesc(rawSpGEMMDesc, cusparseSpGEMM_destroyDescr);

  // Query the workspace size, then inspect A and B.
  std::size_t bufferSize1 = 0;
  checkCuSparse(cusparseSpGEMM_workEstimation(
      handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      computeType, alg, spgemmDesc.get(), &bufferSize1, nullptr));
  // Both execution calls need a non-null buffer even for a zero-byte query.
  auto dBuffer1 =
      allocateDevice<std::byte>(std::max<std::size_t>(1, bufferSize1));
  checkCuSparse(cusparseSpGEMM_workEstimation(
      handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      computeType, alg, spgemmDesc.get(), &bufferSize1, dBuffer1.get()));

  // Query the second workspace size, then compute the intermediate product.
  std::size_t bufferSize2 = 0;
  checkCuSparse(cusparseSpGEMM_compute(
      handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      computeType, alg, spgemmDesc.get(), &bufferSize2, nullptr));
  auto dBuffer2 =
      allocateDevice<std::byte>(std::max<std::size_t>(1, bufferSize2));
  checkCuSparse(cusparseSpGEMM_compute(
      handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      computeType, alg, spgemmDesc.get(), &bufferSize2, dBuffer2.get()));

  // Size the output CSR storage before copying the product into it.
  std::int64_t rows, cols, nnz;
  checkCuSparse(cusparseSpMatGetSize(matC.get(), &rows, &cols, &nnz));
  if (nnz != 0) {
    dC.colIndices = allocateDevice<int>(nnz);
    dC.values = allocateDevice<float>(nnz);
    checkCuSparse(cusparseCsrSetPointers(matC.get(), dC.rowOffsets.get(),
                                         dC.colIndices.get(), dC.values.get()));
    checkCuSparse(cusparseSpGEMM_copy(handle.get(), opA, opB, &alpha,
                                      matA.get(), matB.get(), &beta, matC.get(),
                                      computeType, alg, spgemmDesc.get()));
  }

  return nnz == 0 ? emptyProduct(a, b) : dC.download(rows, cols, nnz);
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
    std::cerr << "Usage: check-spgemm A.mtx B.mtx\n";
    return 1;
  }

  spruce::init();

  spruce::Tensor a("A");
  a.read(argv[1]);

  spruce::Tensor b("B");
  b.read(argv[2]);

  const int rows = a.getSizes()[0];
  const int cols = b.getSizes()[1];

  if (a.getSizes()[1] != b.getSizes()[0])
    throw std::runtime_error("incompatible SpGEMM input shapes");

  auto readReferenceInput = [](const char *path) {
    auto matrix = copyCSR(taco::Tensor<double>(taco::read(path, taco::CSR)));
    for (float &value : matrix.values)
      value = __half2float(__float2half(value));
    return matrix;
  };

  const auto expected =
      runCuSparse(readReferenceInput(argv[1]), readReferenceInput(argv[2]));

  const auto actual = runSpruce(a, b);
  if (expected.rows != rows || expected.cols != cols ||
      actual.size() != std::size_t(rows) * cols)
    throw std::runtime_error("unexpected SpGEMM output shape");

  std::vector<float> referenceRow(cols);
  for (int row = 0; row < rows; ++row) {
    std::fill(referenceRow.begin(), referenceRow.end(), 0.0f);
    for (int i = expected.rowOffsets[row]; i < expected.rowOffsets[row + 1];
         ++i)
      referenceRow[expected.colIndices[i]] += expected.values[i];

    for (int col = 0; col < cols; ++col) {
      const float reference = referenceRow[col];
      const float value = __half2float(actual[std::size_t(row) * cols + col]);
      assertCorrect(value, reference, row, col);
    }
  }
  std::cout << "SpGEMM OK (" << rows << 'x' << cols << ")\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
