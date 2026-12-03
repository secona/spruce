#include "spruce/Kernel.h"
#include "spruce/Analyses/SparsityAnalysis.h"
#include "spruce/CUDA.h"

#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <cuda.h>
#include <iostream>
#include <memory>
#include <utility>

namespace spruce {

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

  llvm::ExitOnError exitOnError;
  jit = exitOnError(llvm::orc::LLJITBuilder().create());
  t.tick("create-LLJIT");

  launch = CodegenHost(*jit).emitLaunchFn();
  t.tick("codegen-host");

  ptx = CodegenDevice().emitPTX();
  t.tick("codegen-device");

  // ---------------------------------------------------------------------------
  // Loads the generated PTX to the module
  // ---------------------------------------------------------------------------

  {
    CurrentContextGuard current(context);

    CHECK_CUDA(cuModuleLoadData(&module, ptx.c_str()));
    CHECK_CUDA(cuModuleGetFunction(&function, module, "add"));
    CHECK_CUDA(cuMemAlloc(&output, sizeof(std::int32_t)));
  }

  return t;
}

Timing Kernel::run() {
  Timing t(3);

  {
    CurrentContextGuard current(context);

    CHECK_CUDA(static_cast<CUresult>(launch(
        reinterpret_cast<void *>(&cuLaunchKernel), function, 2, 3, output)));
    CHECK_CUDA(cuStreamSynchronize(nullptr));
    t.tick("launch");

    std::int32_t sum;
    CHECK_CUDA(cuMemcpyDtoH(&sum, output, sizeof(sum)));
    t.tick("memcpy");
  }

  return t;
}

} // namespace spruce
