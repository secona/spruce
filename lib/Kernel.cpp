#include "spruce/Kernel.h"
#include "spruce/CUDA.h"
#include "spruce/CodegenTiles.h"

#include <utility>

namespace spruce {

// -----------------------------------------------------------------------------
// Kernel::Compiled
// -----------------------------------------------------------------------------

Kernel::Compiled::Compiled(TileLayout layout,
                           std::vector<std::vector<__half>> packedInputs)
    : layout(std::move(layout)), packedInputs(std::move(packedInputs)),
      packedOutput(this->layout.spa.output.getPackedElements()),
      output(this->layout.spa.output) {
  inputs.reserve(this->layout.spa.inputs.size());
  for (const auto &input : this->layout.spa.inputs)
    inputs.emplace_back(input);
}

Kernel::Compiled::~Compiled() {
  if (launchStart)
    cuEventDestroy(launchStart);
  if (launchStop)
    cuEventDestroy(launchStop);
  if (schedule)
    cuMemFree(schedule);
  if (module)
    cuModuleUnload(module);
}

void Kernel::Compiled::load(const std::string &bytecode, Timing &timing) {
  if (!layout.getGridSize())
    return;

  timing.start("jit-load");
  CHECK_CUDA(cuModuleLoadData(&module, bytecode.data()));
  CHECK_CUDA(
      cuModuleGetFunction(&function, module, CodegenTiles::entryName.c_str()));
  CHECK_CUDA(cuFuncLoad(function));
  timing.end("jit-load");

  timing.start("schedule-upload");
  size_t bytes = layout.schedule.size() * sizeof(int64_t);
  CHECK_CUDA(cuMemAlloc(&schedule, bytes));
  CHECK_CUDA(cuMemcpyHtoD(schedule, layout.schedule.data(), bytes));
  CHECK_CUDA(cuStreamSynchronize(nullptr));
  timing.end("schedule-upload");
}

void Kernel::Compiled::upload() {
  for (auto [input, packed] : llvm::zip_equal(inputs, packedInputs))
    input.upload(packed);
}

void Kernel::Compiled::launch(Timing *deviceTiming) {
  unsigned gridSize = layout.getGridSize();
  if (!gridSize) {
    if (deviceTiming)
      deviceTiming->record("gpu-execution", 0);
    return;
  }

  // Match the entry signature in CodegenTiles::genModule().
  llvm::SmallVector<CUdeviceptr> pointers;
  for (const auto &input : inputs)
    pointers.push_back(input.getTilePointer(0));
  pointers.push_back(output.getTilePointer(0));
  pointers.push_back(schedule);

  llvm::SmallVector<void *> args;
  for (auto &pointer : pointers)
    args.push_back(&pointer);

  if (deviceTiming) {
    if (!launchStart)
      CHECK_CUDA(cuEventCreate(&launchStart, CU_EVENT_DEFAULT));
    if (!launchStop)
      CHECK_CUDA(cuEventCreate(&launchStop, CU_EVENT_DEFAULT));
    CHECK_CUDA(cuEventRecord(launchStart, nullptr));
  }

  CHECK_CUDA(cuLaunchKernel(function,       // function
                            gridSize, 1, 1, // grid dims
                            1, 1, 1, // block dims: unused, must be (1, 1, 1)
                            0,       // shared memory bytes: unused, must be 0
                            nullptr, // CUDA stream
                            args.data(), // kernel arguments
                            nullptr      // extra params
                            ));

  if (deviceTiming) {
    CHECK_CUDA(cuEventRecord(launchStop, nullptr));
    CHECK_CUDA(cuEventSynchronize(launchStop));

    float milliseconds;
    CHECK_CUDA(cuEventElapsedTime(&milliseconds, launchStart, launchStop));

    deviceTiming->record("gpu-execution", milliseconds);
  } else {
    CHECK_CUDA(cuStreamSynchronize(nullptr));
  }
}

Kernel::DeviceMemory Kernel::Compiled::getDeviceMemory() const {
  DeviceMemory bytes;
  for (const auto &input : inputs)
    bytes.inputBytes += input.getBytesize();
  bytes.outputBytes = output.getBytesize();
  bytes.metadataBytes = layout.schedule.size() * sizeof(int64_t);
  return bytes;
}

// -----------------------------------------------------------------------------
// Kernel
// -----------------------------------------------------------------------------

Kernel::Kernel(std::string einsum, std::vector<Tensor> ins, TileSizes tileSizes)
    : einsum(std::move(einsum), ins), ins(std::move(ins)),
      tileSizes(std::move(tileSizes)) {
  CHECK_CUDA(cuInit(0));
  CHECK_CUDA(cuDeviceGet(&device, 0));
  CHECK_CUDA(cuDevicePrimaryCtxRetain(&context, device));
}

Kernel::~Kernel() {
  {
    CurrentContextGuard current(context);
    compiled.reset();
  }

  cuDevicePrimaryCtxRelease(device);
}

Timing Kernel::compile() {
  Timing t(7);

  // ---------------------------------------------------------------------------
  // Sparsity Propagation Analysis
  // ---------------------------------------------------------------------------

  t.start("spa");
  SparsityPropagation spa(einsum, ins, tileSizes);
  TileLayout layout(einsum, std::move(spa));
  t.end("spa");

  t.start("pack");
  std::vector<std::vector<__half>> packedInputs;
  for (auto [selection, input] : llvm::zip_equal(layout.spa.inputs, ins))
    packedInputs.push_back(selection.pack(input));
  t.end("pack");

  // ---------------------------------------------------------------------------
  // JIT Compilation
  // ---------------------------------------------------------------------------

  t.start("codegen-device");
  std::string bytecode;
  if (layout.getGridSize()) {
    CodegenTiles cg(einsum, layout);
    bytecode = cg.emitBytecode();
  }
  t.end("codegen-device");

  // ---------------------------------------------------------------------------
  // Loads the generated CUDA Tile bytecode and allocates the device buffers
  // ---------------------------------------------------------------------------

  t.start("load-device");
  CurrentContextGuard current(context);
  t.start("device-allocation");
  compiled =
      std::make_unique<Compiled>(std::move(layout), std::move(packedInputs));
  t.end("device-allocation");
  compiled->load(bytecode, t);
  t.end("load-device");

  return t;
}

Kernel::DeviceMemory Kernel::getDeviceMemory() const {
  return compiled ? compiled->getDeviceMemory() : DeviceMemory{};
}

size_t Kernel::getInputBytes(size_t operand) const {
  if (!compiled)
    throw std::logic_error("kernel must be compiled before querying an input");
  return compiled->inputs.at(operand).getBytesize();
}

Timing Kernel::run() { return run(nullptr); }

Timing Kernel::run(std::vector<__half> &result) { return run(&result); }

Timing Kernel::runTimed(std::vector<__half> &result) {
  return run(&result, true);
}

Timing Kernel::run(std::vector<__half> *result, bool timeDevice) {
  if (!compiled)
    throw std::logic_error("kernel must be compiled before it can run");

  Timing t(timeDevice ? 5 : 4);
  CurrentContextGuard current(context);

  t.start("upload");
  compiled->upload();
  if (timeDevice)
    CHECK_CUDA(cuStreamSynchronize(nullptr));
  t.end("upload");

  t.start("launch");
  compiled->launch(timeDevice ? &t : nullptr);
  t.end("launch");

  t.start("memcpy");
  compiled->output.download(compiled->packedOutput);
  t.end("memcpy");

  if (result) {
    t.start("unpack");
    *result = compiled->layout.spa.output.unpack(compiled->packedOutput);
    t.end("unpack");
  }

  return t;
}

} // namespace spruce
