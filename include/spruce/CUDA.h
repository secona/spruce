#pragma once

#include "llvm/Support/DynamicLibrary.h"

#include <cuda.h>
#include <stdexcept>
#include <string>

#define CHECK_CUDA(func)                                                       \
  {                                                                            \
    const CUresult status = (func);                                            \
    if (status != CUDA_SUCCESS)                                                \
      throw std::runtime_error(#func " failed with CUDA driver error " +       \
                               std::to_string(status));                        \
  }

namespace spruce {

// -----------------------------------------------------------------------------
// CuDriver
// -----------------------------------------------------------------------------

class CuDriver {
  static llvm::sys::DynamicLibrary load() {
    std::string e;
    auto lib = llvm::sys::DynamicLibrary::getPermanentLibrary("libcuda.so.1", &e);

    if (!lib.isValid())
      throw std::runtime_error("could not load libcuda.so.1: " + e);

    return lib;
  }

  llvm::sys::DynamicLibrary lib = load();

  template <typename F> F s(const char *name) {
    auto *addr = lib.getAddressOfSymbol(name);

    if (!addr)
      throw std::runtime_error(std::string("CUDA driver is missing ") + name);

    return reinterpret_cast<F>(addr);
  }

public:
  // Expand cuda.h's version and default-stream aliases before symbol lookup.
#define SPRUCE_CUDA_ENTRY(member, api) SPRUCE_CUDA_ENTRY_IMPL(member, api)
#define SPRUCE_CUDA_ENTRY_IMPL(member, symbol)                                 \
  decltype(&::symbol) member = s<decltype(member)>(#symbol)

  SPRUCE_CUDA_ENTRY(init, cuInit);
  SPRUCE_CUDA_ENTRY(deviceGet, cuDeviceGet);
  SPRUCE_CUDA_ENTRY(primaryCtxRetain, cuDevicePrimaryCtxRetain);
  SPRUCE_CUDA_ENTRY(primaryCtxRelease, cuDevicePrimaryCtxRelease);
  SPRUCE_CUDA_ENTRY(ctxPushCurrent, cuCtxPushCurrent);
  SPRUCE_CUDA_ENTRY(ctxPopCurrent, cuCtxPopCurrent);
  SPRUCE_CUDA_ENTRY(moduleLoadData, cuModuleLoadData);
  SPRUCE_CUDA_ENTRY(moduleGetFunction, cuModuleGetFunction);
  SPRUCE_CUDA_ENTRY(moduleUnload, cuModuleUnload);
  SPRUCE_CUDA_ENTRY(memAlloc, cuMemAlloc);
  SPRUCE_CUDA_ENTRY(memFree, cuMemFree);
  SPRUCE_CUDA_ENTRY(launchKernel, cuLaunchKernel);
  SPRUCE_CUDA_ENTRY(streamSynchronize, cuStreamSynchronize);
  SPRUCE_CUDA_ENTRY(memcpyDtoH, cuMemcpyDtoH);

#undef SPRUCE_CUDA_ENTRY_IMPL
#undef SPRUCE_CUDA_ENTRY
};

/// RAII guard for a CUDA context. Construction of this class pushes the context
/// to the context stack, making it current, while destruction pops the context
/// from the context stack.
struct CurrentContextGuard {
  explicit CurrentContextGuard(CUcontext ctx) {
    CHECK_CUDA(cuCtxPushCurrent(ctx));
  }
  CurrentContextGuard(const CurrentContextGuard &) = delete;
  CurrentContextGuard &operator=(const CurrentContextGuard &) = delete;

  ~CurrentContextGuard() {
    CUcontext popped;
    cuCtxPopCurrent(&popped);
  }
};

} // namespace spruce
