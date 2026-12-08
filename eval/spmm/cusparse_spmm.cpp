#include "../common/MatrixBenchmark.h"
#include "../common/SpruceBenchmark.h"
#include "Common.h"

#include <cusparse.h>
#include <type_traits>

using namespace spruce::eval;

namespace {

void checkCuSparse(cusparseStatus_t status) {
  if (status != CUSPARSE_STATUS_SUCCESS)
    throw std::runtime_error(cusparseGetErrorString(status));
}

template <typename T, auto Destroy>
using Descriptor = std::unique_ptr<std::remove_pointer_t<T>, decltype(Destroy)>;

auto denseMatrix(int rows, int cols, __half *data) {
  cusparseDnMatDescr_t matrix;
  checkCuSparse(cusparseCreateDnMat(&matrix, rows, cols, cols, data,
                                    CUDA_R_16F, CUSPARSE_ORDER_ROW));
  return Descriptor<cusparseDnMatDescr_t, cusparseDestroyDnMat>(
      matrix, cusparseDestroyDnMat);
}

template <typename T>
void copyInput(const std::vector<T> &host, T *device) {
  if (!host.empty())
    checkCuda(cudaMemcpy(device, host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice));
}

} // namespace

int main(int argc, char **argv) try {
  const auto options = benchmarkOptions<2>(argc, argv, "A.mtx N", false);
  if (options.help)
    return 0;
  const auto [path, width] = options.paths;
  const int n = spmmWidth(width);
  const auto a = readSpmmLhs(path);
  const int m = a.rows, k = a.cols;
  std::vector<__half> aValues(a.values.size());
  std::transform(a.values.begin(), a.values.end(), aValues.begin(),
                 [](float value) { return __float2half(value); });
  std::vector<__half> b(size_t(k) * n);
  for (int row = 0; row < k; ++row)
    for (int col = 0; col < n; ++col)
      b[size_t(row) * n + col] = __float2half(denseRhsValue(row, col));

  checkCuda(cudaSetDevice(0));
  spruce::eval::CudaEventTimer timer;
  const auto setupStart = BenchmarkClock::now();
  std::vector<__half> result(size_t(m) * n);
  auto offsets = allocateDevice<int>(a.rowOffsets.size());
  auto indices = allocateDevice<int>(std::max(size_t(1), a.colIndices.size()));
  auto values = allocateDevice<__half>(std::max(size_t(1), aValues.size()));
  auto dB = allocateDevice<__half>(b.size());
  auto dC = allocateDevice<__half>(result.size());
  cusparseHandle_t rawHandle;
  checkCuSparse(cusparseCreate(&rawHandle));
  Descriptor<cusparseHandle_t, cusparseDestroy> handle(rawHandle,
                                                      cusparseDestroy);
  cusparseSpMatDescr_t rawA;
  checkCuSparse(cusparseCreateCsr(
      &rawA, m, k, aValues.size(), offsets.get(), indices.get(), values.get(),
      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
      CUDA_R_16F));
  Descriptor<cusparseSpMatDescr_t, cusparseDestroySpMat> matA(
      rawA, cusparseDestroySpMat);
  auto matB = denseMatrix(k, n, dB.get());
  auto matC = denseMatrix(m, n, dC.get());

  constexpr float alpha = 1.0f, beta = 0.0f;
  constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
  constexpr auto alg = CUSPARSE_SPMM_ALG_DEFAULT;
  size_t workspaceBytes = 0;
  checkCuSparse(cusparseSpMM_bufferSize(
      handle.get(), op, op, &alpha, matA.get(), matB.get(), &beta, matC.get(),
      CUDA_R_32F, alg, &workspaceBytes));
  auto workspace = allocateDevice<std::byte>(workspaceBytes);
  const auto setup = elapsedMilliseconds(setupStart);

  BenchmarkResults timings;
  std::optional<double> firstResult;
  benchmark(options, timings, [&] {
    const auto start = BenchmarkClock::now();
    copyInput(a.rowOffsets, offsets.get());
    copyInput(a.colIndices, indices.get());
    copyInput(aValues, values.get());
    copyInput(b, dB.get());
    checkCuda(cudaStreamSynchronize(nullptr));
    const auto uploadEnd = BenchmarkClock::now();

    timer.start();
    checkCuSparse(cusparseSpMM(
        handle.get(), op, op, &alpha, matA.get(), matB.get(), &beta, matC.get(),
        CUDA_R_32F, alg, workspace.get()));
    const double gpu = timer.stop();
    const auto downloadStart = BenchmarkClock::now();
    checkCuda(cudaMemcpy(result.data(), dC.get(), result.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost));
    const auto stop = BenchmarkClock::now();
    if (!firstResult)
      firstResult = elapsedMilliseconds(setupStart, stop);
    return BenchmarkSample{
        {"input-upload", elapsedMilliseconds(start, uploadEnd)},
        {"gpu-execution", gpu},
        {"output-download", elapsedMilliseconds(downloadStart, stop)},
        {"prepared-multiply", elapsedMilliseconds(start, stop)}};
  });
  timings.add("setup", setup);
  timings.add("first-result", *firstResult);
  timings.add("whole-multiply", *firstResult);
  std::cout << "operation=spmm m=" << m << " n=" << n << " k=" << k << '\n';
  printDenseProduct(m, n, result);
  std::cout << "backend=cusparse device=cuda dtype=fp16 output=dense\n"
            << "rhs_dense_bytes=" << b.size() * sizeof(__half) << '\n';
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
