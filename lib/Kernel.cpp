#include "spruce/Kernel.h"
#include "spruce/Analyses/SparsityAnalysis.h"
#include "spruce/CUDA.h"
#include "spruce/CodegenTiles.h"

#include "llvm/ADT/ScopeExit.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <utility>

namespace spruce {

static void uploadMatrix(const Tensor &matrix, bool columnMajor,
                         CUdeviceptr &devicePtr) {
  const size_t rows = matrix.getSizes()[0];
  const size_t cols = matrix.getSizes()[1];
  std::vector<__half> values(rows * cols, __float2half(0.0f));

  if (values.empty())
    return;

  for (const auto &[coord, value] : matrix.getData()) {
    size_t index =
        columnMajor ? coord[1] * rows + coord[0] : coord[0] * cols + coord[1];
    values[index] = __float2half(value);
  }

  const size_t bytes = values.size() * sizeof(__half);
  CHECK_CUDA(cuMemAlloc(&devicePtr, bytes));
  CHECK_CUDA(cuMemcpyHtoD(devicePtr, values.data(), bytes));
}

// -----------------------------------------------------------------------------
// Kernel
// -----------------------------------------------------------------------------

Kernel::Kernel(std::string einsum, std::vector<Tensor> ins)
    : einsum(einsum), ins(ins) {
  CHECK_CUDA(cuInit(0));
  CHECK_CUDA(cuDeviceGet(&device, 0));
  CHECK_CUDA(cuDevicePrimaryCtxRetain(&context, device));
}

Kernel::~Kernel() {
  {
    CurrentContextGuard current(context);
    cuMemFree(output);
    cuModuleUnload(module);
  }

  cuDevicePrimaryCtxRelease(device);
  context = nullptr;
  module = nullptr;
  function = nullptr;
  output = 0;
}

Timing Kernel::compile() {
  Timing t(3);

  // ---------------------------------------------------------------------------
  // SPA Analysis
  // ---------------------------------------------------------------------------

  Tensor out = runSparsityPropagation(einsum, ins);

  t.tick("spa");

  // ---------------------------------------------------------------------------
  // JIT Compilation
  // ---------------------------------------------------------------------------

  // llvm::ExitOnError exitOnError;
  // jit = exitOnError(llvm::orc::LLJITBuilder().create());
  // t.tick("create-LLJIT");
  //
  // launch = CodegenHost(*jit).emitLaunchFn();
  // t.tick("codegen-host");

  const int m = out.getSizes()[0];
  const int n = out.getSizes()[1];
  auto cg = CodegenTiles(m, n, ins[0].getSizes()[1]);
  auto bc = cg.emitBytecode();
  t.tick("codegen-device");

  // ---------------------------------------------------------------------------
  // Loads the generated CUDA Tile bytecode to the module
  // ---------------------------------------------------------------------------

  {
    CurrentContextGuard current(context);

    CHECK_CUDA(cuModuleLoadData(&module, bc.data()));
    CHECK_CUDA(cuModuleGetFunction(&function, module, cg.entryName.c_str()));
    CHECK_CUDA(cuMemAlloc(&output, cg.getOutputBytesize()));
  }

  return t;
}

Timing Kernel::run() {
  Timing t(3);

  const size_t m = ins[0].getSizes()[0];
  const size_t n = ins[1].getSizes()[1];

  {
    CurrentContextGuard current(context);

    std::vector<__half> c(m * n);
    CUdeviceptr dA = 0, dB = 0;

    llvm::scope_exit freeInputs([&] {
      if (dA)
        cuMemFree(dA);
      if (dB)
        cuMemFree(dB);
    });

    uploadMatrix(ins[0], /*columnMajor=*/false, dA);
    uploadMatrix(ins[1], /*columnMajor=*/true, dB);

    t.tick("upload");

    // CHECK_CUDA(static_cast<CUresult>(launch(
    //     reinterpret_cast<void *>(&cuLaunchKernel), function, 2, 3, output)));
    // CHECK_CUDA(cuStreamSynchronize(nullptr));

    void *args[] = {&dA, &dB, &output};
    CHECK_CUDA(cuLaunchKernel(function, // function
                              1, 1, 1,  // grid dims
                              1, 1, 1,  // block dims: unused, must be (1, 1, 1)
                              0,       // shared memory bytes: unused, must be 0
                              nullptr, // cuda stream
                              args,    // kernel arguments
                              nullptr  // extra params
                              ));
    CHECK_CUDA(cuStreamSynchronize(nullptr));

    t.tick("launch");

    if (!c.empty())
      CHECK_CUDA(cuMemcpyDtoH(c.data(), output, c.size() * sizeof(__half)));
    t.tick("memcpy");
  }

  return t;
}

} // namespace spruce
