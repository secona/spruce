#include "spruce/Kernel.h"
#include "spruce/Analyses/SparsityAnalysis.h"
#include "spruce/CUDA.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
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

  // llvm::ExitOnError exitOnError;
  // jit = exitOnError(llvm::orc::LLJITBuilder().create());
  // t.tick("create-LLJIT");
  //
  // launch = CodegenHost(*jit).emitLaunchFn();
  // t.tick("codegen-host");

  ptx = CodegenDevice().emitPTX();
  t.tick("codegen-device");

  // ---------------------------------------------------------------------------
  // Loads the generated PTX to the module
  // ---------------------------------------------------------------------------

  {
    CurrentContextGuard current(context);

    CHECK_CUDA(cuModuleLoadData(&module, ptx.c_str()));
    CHECK_CUDA(cuModuleGetFunction(&function, module, "add"));
    CHECK_CUDA(cuMemAlloc(&output, 16 * 8 * sizeof(__half)));
  }

  return t;
}

Timing Kernel::run() {
  Timing t(3);

  {
    CurrentContextGuard current(context);

    std::array<__half, 16 * 8> a;
    std::array<__half, 8 * 8> b;
    std::array<__half, 16 * 8> c;

    a.fill(__float2half(2.0f));
    a.fill(__float2half(3.0f));

    CUdeviceptr dA, dB;
    CHECK_CUDA(cuMemAlloc(&dA, sizeof(a)));
    llvm::scope_exit freeA([&] { cuMemFree(dA); });
    CHECK_CUDA(cuMemAlloc(&dB, sizeof(b)));
    llvm::scope_exit freeB([&] { cuMemFree(dB); });

    CHECK_CUDA(cuMemcpyHtoD(dA, a.data(), sizeof(a)));
    CHECK_CUDA(cuMemcpyHtoD(dB, b.data(), sizeof(b)));
    t.tick("upload");

    // CHECK_CUDA(static_cast<CUresult>(launch(
    //     reinterpret_cast<void *>(&cuLaunchKernel), function, 2, 3, output)));
    // CHECK_CUDA(cuStreamSynchronize(nullptr));

    void *args[] = {&dA, &dB, &output};
    CHECK_CUDA(cuLaunchKernel(function, 1, 1, 1, 32, 1, 1,
                              0, nullptr, args, nullptr));
    CHECK_CUDA(cuStreamSynchronize(nullptr));

    t.tick("launch");

    CHECK_CUDA(cuMemcpyDtoH(&c, output, sizeof(c)));
    t.tick("memcpy");
  }

  return t;
}

} // namespace spruce
