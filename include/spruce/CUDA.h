#pragma once

#include "llvm/Support/DynamicLibrary.h"

#include <stdexcept>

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
};
