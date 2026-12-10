#include "MttkrpInputs.h"
#include "../../common/CuSparseSupport.h"

using namespace spruce::eval;

int main(int argc, char **argv) try {
  useHostMttkrpPreparation();
  const auto inputs = readMttkrpInputs(argc, argv);
  const auto unfolded = unfoldMttkrp(inputs);
  const auto factors = mttkrpKhatriRao(inputs);
  const int rank = inputs.b.getDimension(1);
  std::vector<float> result(std::size_t(unfolded.rows) * rank);

  checkCuda(cudaSetDevice(0));
  auto dX = uploadCSR(unfolded);
  auto dFactors = upload(factors);
  auto dResult = allocateDevice<float>(result.size());
  cusparseHandle_t rawHandle;
  checkCuSparse(cusparseCreate(&rawHandle));
  CuSparseHandle handle(rawHandle, cusparseDestroy);
  const auto x = createCuSparseCSR(unfolded.rows, unfolded.cols,
                                   unfolded.values.size(), dX);
  const auto rhs = createCuSparseDense(unfolded.cols, rank, dFactors.get());
  const auto output = createCuSparseDense(unfolded.rows, rank, dResult.get());
  constexpr float alpha = 1.0f;
  constexpr float beta = 0.0f;
  constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
  constexpr auto alg = CUSPARSE_SPMM_ALG_DEFAULT;
  std::size_t workspaceBytes = 0;
  checkCuSparse(cusparseSpMM_bufferSize(
      handle.get(), op, op, &alpha, x.get(), rhs.get(), &beta, output.get(),
      CUDA_R_32F, alg, &workspaceBytes));
  auto workspace = allocateDevice<std::byte>(workspaceBytes);

  CudaEventTimer timer;
  BenchmarkResults timings("mttkrp", "cusparse");
  benchmark(strToInt(argv[1]), strToInt(argv[2]), timings, [&] {
    timer.start();
    checkCuSparse(cusparseSpMM(handle.get(), op, op, &alpha, x.get(), rhs.get(),
                               &beta, output.get(), CUDA_R_32F, alg, workspace.get()));
    BenchmarkResults::Sample sample{{"gpu-operation", timer.stop()}};
    checkCuda(cudaMemcpy(result.data(), dResult.get(), result.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
    return sample;
  });
  timings.print();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
