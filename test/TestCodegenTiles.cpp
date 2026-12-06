#include "spruce/CUDA.h"
#include "spruce/CodegenTiles.h"
#include "llvm/ADT/ScopeExit.h"

#include <iostream>
#include <vector>
#undef NDEBUG
#include <cassert>

using namespace spruce;

static CUdeviceptr upload(const std::vector<__half> &values) {
  const auto bytes = values.size() * sizeof(__half);

  CUdeviceptr ptr;
  CHECK_CUDA(cuMemAlloc(&ptr, bytes));
  CHECK_CUDA(cuMemcpyHtoD(ptr, values.data(), bytes));

  return ptr;
}

static std::vector<__half> runKernel(const Einsum &einsum,
                                     const std::vector<__half> &lhs,
                                     const std::vector<__half> &rhs) {
  CodegenTiles codegen(einsum);
  auto bytecode = codegen.emitBytecode();

  CUmodule module;
  CHECK_CUDA(cuModuleLoadData(&module, bytecode.data()));

  CUfunction function;
  CHECK_CUDA(cuModuleGetFunction(&function, module, codegen.entryName.c_str()));

  auto a = upload(lhs);
  auto b = upload(rhs);

  CUdeviceptr output;
  const auto bytes = codegen.getOutputBytesize();
  CHECK_CUDA(cuMemAlloc(&output, bytes));
  CHECK_CUDA(cuMemsetD8(output, 0xff, bytes));

  void *args[] = {&a, &b, &output};
  CHECK_CUDA(cuLaunchKernel(function, // function
                            1, 1, 1,  // grid dims
                            1, 1, 1,  // block dims: unused, must be (1, 1, 1)
                            0,        // shared memory bytes: unused, must be 0
                            nullptr,  // cuda stream
                            args,     // kernel arguments
                            nullptr   // extra params
                            ));
  CHECK_CUDA(cuCtxSynchronize());

  std::vector<__half> result(bytes / sizeof(__half));
  CHECK_CUDA(cuMemcpyDtoH(result.data(), output, bytes));

  return result;
}

void testMatmul() {
  Tensor A("A"), B("B");
  A.read(TEST_DATA_DIR "/tiles_a.mtx");
  B.read(TEST_DATA_DIR "/tiles_b.mtx");

  Einsum einsum("ij,jk->ik", {A, B});

  std::vector<__half> A_data = A.densifyHalfPrecision(false);
  std::vector<__half> B_data = B.densifyHalfPrecision(false);

  auto result = runKernel(einsum, A_data, B_data);
  assert((result == std::vector<__half>{4, 6, 3, 10, 12, 5, 16, 18, 7}));
}

void testMatvec() {
  Tensor A("A"), v("v", {2});
  A.read(TEST_DATA_DIR "/tiles_a.mtx");

  Einsum einsum("ij,j->i", {A, v});

  std::vector<__half> A_data = A.densifyHalfPrecision(false);
  std::vector<__half> v_data = {2, -3};

  auto result = runKernel(einsum, A_data, v_data);
  assert((result == std::vector<__half>{-4, -6, -8}));
}

int main() {
  const auto initResult = cuInit(0);
  if (initResult == CUDA_ERROR_NO_DEVICE) {
    std::cerr << "TestCodegenTiles requires a CUDA device\n";
    return 77;
  }
  CHECK_CUDA(initResult);

  CUdevice device;
  CHECK_CUDA(cuDeviceGet(&device, 0));

  CUcontext context;
  CHECK_CUDA(cuDevicePrimaryCtxRetain(&context, device));

  llvm::scope_exit release([&] { cuDevicePrimaryCtxRelease(device); });
  CurrentContextGuard current(context);

  testMatmul();
  testMatvec();
}
