// Adapted from:
// https://github.com/NVIDIA/CUDALibrarySamples/blob/master/cuSPARSE/spgemm/spgemm_example.c

#include "../../common/CuSparseSupport.h"

#include <optional>

using namespace spruce::eval;

constexpr float alpha = 1.0f;
constexpr float beta = 0.0f;
constexpr auto opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto computeType = CUDA_R_32F;
constexpr auto alg = CUSPARSE_SPGEMM_DEFAULT;

int main(int, char **argv) try {
  int warmup = strToInt(argv[1]);
  int iterations = strToInt(argv[2]);
  const char *aPath = argv[3];
  const char *bPath = argv[4];

  const auto a = copyCSR(taco::Tensor<double>(taco::read(aPath, taco::CSR)));
  const auto b = copyCSR(taco::Tensor<double>(taco::read(bPath, taco::CSR)));

  // -- Start
  checkCuda(cudaSetDevice(0));
  CudaEventTimer timer;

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

  CSRMatrix result;
  BenchmarkResults timings("spgemm", "cusparse");
  std::optional<double> firstResult;
  benchmark(warmup, iterations, timings, [&] {
    BenchmarkResults::Sample sample;
    sample.reserve(6);

    timer.start();

    // Query the workspace size, then inspect A and B.
    std::size_t bufferSize1 = 0;
    checkCuSparse(cusparseSpGEMM_workEstimation(
        handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta,
        matC.get(), computeType, alg, spgemmDesc.get(), &bufferSize1,
        nullptr));
    // Both execution calls need a non-null buffer even for a zero-byte query.
    auto dBuffer1 =
        allocateDevice<std::byte>(std::max<std::size_t>(1, bufferSize1));
    checkCuSparse(cusparseSpGEMM_workEstimation(
        handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta,
        matC.get(), computeType, alg, spgemmDesc.get(), &bufferSize1,
        dBuffer1.get()));

    // Query the second workspace size, then compute the intermediate product.
    std::size_t bufferSize2 = 0;
    checkCuSparse(cusparseSpGEMM_compute(
        handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta,
        matC.get(), computeType, alg, spgemmDesc.get(), &bufferSize2,
        nullptr));
    auto dBuffer2 =
        allocateDevice<std::byte>(std::max<std::size_t>(1, bufferSize2));
    checkCuSparse(cusparseSpGEMM_compute(
        handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta,
        matC.get(), computeType, alg, spgemmDesc.get(), &bufferSize2,
        dBuffer2.get()));

    // Size the output CSR storage before copying the product into it.
    std::int64_t rows, cols, nnz;
    checkCuSparse(cusparseSpMatGetSize(matC.get(), &rows, &cols, &nnz));
    if (nnz != 0) {
      dC.colIndices = allocateDevice<int>(nnz);
      dC.values = allocateDevice<float>(nnz);
      checkCuSparse(cusparseCsrSetPointers(
          matC.get(), dC.rowOffsets.get(), dC.colIndices.get(),
          dC.values.get()));
      checkCuSparse(cusparseSpGEMM_copy(
          handle.get(), opA, opB, &alpha, matA.get(), matB.get(), &beta,
          matC.get(), computeType, alg, spgemmDesc.get()));
    }

    const auto gpu = timer.stop();
    sample.emplace_back("gpu-operation", gpu);
    result = nnz == 0 ? emptyProduct(a, b) : dC.download(rows, cols, nnz);

    return sample;
  });
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
