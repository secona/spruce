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

// -----------------------------------------------------------------------------
// CUDA driver ABI
// -----------------------------------------------------------------------------

struct CUctx_st;
struct CUmod_st;
struct CUfunc_st;
struct CUstream_st;

using CuContext = CUctx_st *;
using CuModule = CUmod_st *;
using CuFunction = CUfunc_st *;
using CuStream = CUstream_st *;

using DevicePtr = unsigned long long;
static_assert(sizeof(DevicePtr) == 8 && sizeof(_Float16) == 2);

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
  decltype(&::cuInit) init = s<decltype(init)>("cuInit");
};

// -----------------------------------------------------------------------------
// CuDevice
// -----------------------------------------------------------------------------

struct CuDevice {
  CuDriver driver;
  int device = 0;
  CuContext ctx = nullptr;

  CuDevice() = default;
  CuDevice(const CuDevice &) = delete;
  CuDevice &operator=(const CuDevice &) = delete;

  ~CuDevice() = default;

  void init();
};
