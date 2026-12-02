#include "spruce/Kernel.h"
#include "spruce/Codegen.h"
#include "spruce/CUDA.h"
#include "spruce/Analyses/SparsityAnalysis.h"

#include "adlet/graph.hpp"
#include "taco/tensor.h"

#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace spruce {

// -----------------------------------------------------------------------------
// InputTensor
// -----------------------------------------------------------------------------

void InputTensor::read() {
  taco::Tensor<double> matrix(taco::read(path, taco::Sparse));
  const std::vector<int> &shape = matrix.getDimensions();

  std::vector<SparsityVector> sparsities(2);
  for (const auto &[crd, v] : matrix) {
    if (v == 0.0)
      continue;
    sparsities[0].set(crd[0]);
    sparsities[1].set(crd[1]);
  }

  adletTensor = std::make_shared<::Tensor>(shape, sparsities, name);
}

// -----------------------------------------------------------------------------
// Kernel
// -----------------------------------------------------------------------------

namespace {
struct CurrentContext {
  const CuDriver &driver;

  explicit CurrentContext(const CuDevice &device) : driver(device.driver) {
    CHECK_CUDA(driver.ctxPushCurrent(device.ctx));
  }
  CurrentContext(const CurrentContext &) = delete;
  CurrentContext &operator=(const CurrentContext &) = delete;

  ~CurrentContext() {
    CUcontext popped;
    driver.ctxPopCurrent(&popped);
  }
};

struct LoadedKernel {
  CuDevice device;
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  CUdeviceptr output = 0;

  static std::unique_ptr<LoadedKernel> load(const std::string &ptx) {
    auto kernel = std::make_unique<LoadedKernel>();
    kernel->device.init();
    CurrentContext current(kernel->device);
    const auto &driver = kernel->device.driver;
    CUmodule module;
    CHECK_CUDA(driver.moduleLoadData(&module, ptx.c_str()));
    kernel->module = module;
    CHECK_CUDA(driver.moduleGetFunction(&kernel->function, module, "add"));
    CUdeviceptr output;
    CHECK_CUDA(driver.memAlloc(&output, sizeof(std::int32_t)));
    kernel->output = output;
    return kernel;
  }

  ~LoadedKernel() {
    const auto &driver = device.driver;
    if (!module || driver.ctxPushCurrent(device.ctx) != CUDA_SUCCESS)
      return;
    if (output)
      driver.memFree(output);
    driver.moduleUnload(module);
    CUcontext popped;
    driver.ctxPopCurrent(&popped);
  }
};
} // namespace

struct Kernel::CompiledKernel {
  std::unique_ptr<CodegenHost> codegenHost;
  CodegenHost::LaunchFn launch = nullptr;
  std::string ptx;
  std::unique_ptr<LoadedKernel> loaded;
};

Kernel::Kernel(std::string einsum, std::vector<InputTensor> ins)
    : einsum(einsum), ins(ins) {}

Kernel::~Kernel() { std::free(result.basePtr); }

Timing Kernel::compile() {
  Timing t(3);

  // ---------------------------------------------------------------------------
  // SPA Analysis
  // ---------------------------------------------------------------------------

  std::vector<std::shared_ptr<adlet::Tensor>> inputs(ins.size());
  std::transform(ins.begin(), ins.end(), inputs.begin(),
                 [](const InputTensor &t) {
                   return std::make_shared<adlet::Tensor>(
                       t.adletTensor->sizes, t.adletTensor->sparsities, t.name);
                 });

  // runSparsityAnalysis(inputs, einsum);

  if (inputs.size() != 2 || inputs[0]->sizes.size() != 2 ||
      inputs[1]->sizes.size() != 2)
    throw std::runtime_error("SpGEMM requires two matrices");
  if (inputs[0]->sizes[1] != inputs[1]->sizes[0])
    throw std::runtime_error(
        "SpGEMM input matrices have incompatible inner dimensions");

  int rows = inputs[0]->sizes[0];
  int cols = inputs[1]->sizes[1];

  auto out =
      std::make_shared<adlet::Tensor>(std::vector<int>{rows, cols}, "out");

  auto op = std::make_shared<adlet::Einsum>(inputs, out, einsum);

  auto graph = adlet::Graph::build_graph(inputs, out, {op});
  graph.run_propagation();

  t.tick("spa");

  llvm::ExitOnError exitOnError;

  auto next = std::make_unique<CompiledKernel>();
  auto jit = exitOnError(llvm::orc::LLJITBuilder().create());
  next->codegenHost = std::make_unique<CodegenHost>(std::move(jit));
  next->launch = next->codegenHost->emitLaunchFn();
  t.tick("codegen-host");

  next->ptx = CodegenDevice().emitPTX();
  t.tick("codegen-device");

  std::lock_guard<std::mutex> lock(compiledMutex);
  compiled = std::move(next);

  return t;
}

Timing Kernel::run() {
  Timing t(2);

  std::lock_guard<std::mutex> lock(compiledMutex);
  if (!compiled)
    throw std::logic_error("Kernel::run requires a compiled kernel");

  if (!compiled->loaded) {
    compiled->loaded = LoadedKernel::load(compiled->ptx);
    t.tick("load");
  }

  const auto &kernel = *compiled->loaded;
  const auto &driver = kernel.device.driver;
  CurrentContext current(kernel.device);
  // Exercise the generated scalar add until codegen accepts tensor operands.
  CHECK_CUDA(static_cast<CUresult>(compiled->launch(
      reinterpret_cast<void *>(driver.launchKernel), kernel.function, 2, 3,
      kernel.output)));
  CHECK_CUDA(driver.streamSynchronize(nullptr));
  std::int32_t sum;
  CHECK_CUDA(driver.memcpyDtoH(&sum, kernel.output, sizeof(sum)));
  if (sum != 5)
    throw std::runtime_error("generated add kernel returned " + std::to_string(sum));

  t.tick("run");
  return t;
}

} // namespace spruce
