#include "spruce/Kernel.h"
#include "spruce/CUDA.h"
#include "spruce/CodegenTiles.h"

#include "llvm/ADT/ScopeExit.h"

#include <cuda.h>
#include <cuda_fp16.h>

namespace spruce {

// -----------------------------------------------------------------------------
// Kernel
// -----------------------------------------------------------------------------

Kernel::Kernel(std::string einsum, std::vector<Tensor> ins)
    : einsum(einsum, ins), ins(ins) {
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

  const auto &a = ins[0].getSizes();
  const auto &b = ins[1].getSizes();

  // ---------------------------------------------------------------------------
  // JIT Compilation
  // ---------------------------------------------------------------------------

  CodegenTiles cg(a[0], b[1], a[1]);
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

    auto uploadMatrix = [](const Tensor &matrix, bool colMajor,
                           CUdeviceptr &devicePtr) {
      std::vector<__half> values = matrix.densifyHalfPrecision(colMajor);

      const size_t bytes = values.size() * sizeof(__half);
      CHECK_CUDA(cuMemAlloc(&devicePtr, bytes));
      CHECK_CUDA(cuMemcpyHtoD(devicePtr, values.data(), bytes));
    };

    uploadMatrix(ins[0], /*colMajor=*/false, dA);
    uploadMatrix(ins[1], /*colMajor=*/true, dB);

    t.tick("upload");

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
