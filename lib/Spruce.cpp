#include "spruce/Spruce.h"

#include "adlet/node.hpp"
#include "taco/tensor.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace spruce {
namespace {

constexpr unsigned tileRows = 16;
constexpr unsigned tileColumns = 8;
constexpr unsigned tileReduction = 8;
constexpr unsigned wmmaExtent = 16;
constexpr unsigned warpSize = 32;

struct MatmulShape {
  unsigned rows;
  unsigned columns;
  unsigned reduction;

  unsigned paddedRows() const { return llvm::alignTo(rows, tileRows); }
  unsigned paddedColumns() const { return llvm::alignTo(columns, tileColumns); }
  unsigned paddedReduction() const {
    return llvm::alignTo(reduction, tileReduction);
  }
};

void checkMatrixShape(llvm::ArrayRef<int> shape) {
  if (shape.size() != 2)
    throw std::invalid_argument("SpGEMM inputs must be rank-two matrices");
  for (int extent : shape)
    if (extent < 0 || static_cast<size_t>(extent) > SparsityVector{}.size())
      throw std::invalid_argument("matrix extent exceeds Adlet mask capacity");
}

void checkMatmulExpression(llvm::StringRef expression) {
  auto [operands, output] = expression.split("->");
  auto [lhs, rhs] = operands.split(',');
  if (lhs.size() != 2 || rhs.size() != 2 || output.size() != 2 ||
      !llvm::isAlpha(lhs[0]) || !llvm::isAlpha(lhs[1]) ||
      !llvm::isAlpha(rhs[1]) || lhs[0] == lhs[1] || lhs[0] == rhs[1] ||
      lhs[1] == rhs[1] || lhs[1] != rhs[0] || lhs[0] != output[0] ||
      rhs[1] != output[1])
    throw std::invalid_argument("expected a row-major matmul einsum ij,jk->ik");
}

std::vector<uint32_t> activeTileOffsets(const SparsityVector &mask,
                                        unsigned extent, unsigned tile) {
  std::vector<uint32_t> offsets;
  for (unsigned base = 0; base < extent; base += tile) {
    for (unsigned i = base; i < std::min(base + tile, extent); ++i) {
      if (mask.test(i)) {
        offsets.push_back(base);
        break;
      }
    }
  }
  return offsets;
}

struct MatrixExtent {
  unsigned rows;
  unsigned columns;
};

std::vector<_Float16> packInput(const InputTensor &input, MatrixExtent shape,
                                MatrixExtent padded,
                                llvm::ArrayRef<uint32_t> activeTiles,
                                unsigned freeAxis) {
  taco::Tensor<double> matrix(taco::read(input.path, taco::Sparse));
  const auto &dimensions = matrix.getDimensions();
  if (dimensions.size() != 2 || dimensions[0] != static_cast<int>(shape.rows) ||
      dimensions[1] != static_cast<int>(shape.columns))
    throw std::runtime_error("matrix dimensions changed for " + input.name);

  std::vector<_Float16> data(padded.rows * padded.columns);
  unsigned tileSize = freeAxis == 0 ? tileRows : tileColumns;
  for (const auto &[coordinate, value] : matrix) {
    unsigned tile = llvm::alignDown(coordinate[freeAxis], tileSize);
    if (value != 0.0 &&
        !std::binary_search(activeTiles.begin(), activeTiles.end(), tile))
      throw std::runtime_error("matrix sparsity changed for " + input.name +
                               "; reload the inputs and build a new kernel");
    data[coordinate[0] * padded.columns + coordinate[1]] =
        static_cast<_Float16>(value);
  }
  return data;
}

// Load the CUDA driver ABI dynamically so this target needs no CUDA headers or
// link dependencies. These signatures are for the 64-bit Linux driver.
struct CUctx_st;
struct CUmod_st;
struct CUfunc_st;
struct CUstream_st;
using CudaContext = CUctx_st *;
using CudaModule = CUmod_st *;
using CudaFunction = CUfunc_st *;
using CudaStream = CUstream_st *;
using DevicePointer = unsigned long long;
static_assert(sizeof(DevicePointer) == 8 && sizeof(_Float16) == 2);

class CudaDriver {
  static llvm::sys::DynamicLibrary load() {
    std::string error;
    auto library =
        llvm::sys::DynamicLibrary::getPermanentLibrary("libcuda.so.1", &error);
    if (!library.isValid())
      throw std::runtime_error("could not load libcuda.so.1: " + error);
    return library;
  }

  llvm::sys::DynamicLibrary library = load();

  template <typename Function> Function symbol(const char *name) {
    auto *address = library.getAddressOfSymbol(name);
    if (!address)
      throw std::runtime_error(std::string("CUDA driver is missing ") + name);
    return reinterpret_cast<Function>(address);
  }

public:
  using Launch = int (*)(CudaFunction, unsigned, unsigned, unsigned, unsigned,
                         unsigned, unsigned, unsigned, CudaStream, void **,
                         void **);

  int (*init)(unsigned) = symbol<decltype(init)>("cuInit");
  int (*getDevice)(int *, int) = symbol<decltype(getDevice)>("cuDeviceGet");
  int (*retainPrimary)(CudaContext *, int) =
      symbol<decltype(retainPrimary)>("cuDevicePrimaryCtxRetain");
  int (*releasePrimary)(int) =
      symbol<decltype(releasePrimary)>("cuDevicePrimaryCtxRelease_v2");
  int (*pushContext)(CudaContext) =
      symbol<decltype(pushContext)>("cuCtxPushCurrent_v2");
  int (*popContext)(CudaContext *) =
      symbol<decltype(popContext)>("cuCtxPopCurrent_v2");
  int (*loadModule)(CudaModule *, const void *) =
      symbol<decltype(loadModule)>("cuModuleLoadData");
  int (*unloadModule)(CudaModule) =
      symbol<decltype(unloadModule)>("cuModuleUnload");
  int (*getFunction)(CudaFunction *, CudaModule, const char *) =
      symbol<decltype(getFunction)>("cuModuleGetFunction");
  int (*allocate)(DevicePointer *,
                  size_t) = symbol<decltype(allocate)>("cuMemAlloc_v2");
  int (*free)(DevicePointer) = symbol<decltype(free)>("cuMemFree_v2");
  int (*copyToDevice)(DevicePointer, const void *, size_t) =
      symbol<decltype(copyToDevice)>("cuMemcpyHtoD_v2");
  int (*copyToHost)(void *, DevicePointer,
                    size_t) = symbol<decltype(copyToHost)>("cuMemcpyDtoH_v2");
  int (*clear)(DevicePointer, unsigned char,
               size_t) = symbol<decltype(clear)>("cuMemsetD8_v2");
  Launch launch = symbol<Launch>("cuLaunchKernel");

  void check(int status, const char *operation) const {
    if (status != 0)
      throw std::runtime_error(std::string(operation) + " failed (CUDA error " +
                               std::to_string(status) + ")");
  }
};

class CurrentCudaContext {
  const CudaDriver &driver;

public:
  CurrentCudaContext(const CudaDriver &driver, CudaContext context)
      : driver(driver) {
    driver.check(driver.pushContext(context), "cuCtxPushCurrent");
  }
  CurrentCudaContext(const CurrentCudaContext &) = delete;
  ~CurrentCudaContext() {
    CudaContext popped;
    driver.popContext(&popped);
  }
};

struct CudaDevice {
  CudaDriver driver;
  int device = 0;
  CudaContext context = nullptr;

  CudaDevice() = default;
  CudaDevice(const CudaDevice &) = delete;
  CudaDevice &operator=(const CudaDevice &) = delete;
  ~CudaDevice() {
    if (context)
      driver.releasePrimary(device);
  }

  void initialize(Timing &timing) {
    timing.tick("cuda-driver");
    driver.check(driver.init(0), "cuInit");
    timing.tick("cuInit");
    driver.check(driver.getDevice(&device, 0), "cuDeviceGet");
    timing.tick("cuDeviceGet");
    CudaContext primary;
    driver.check(driver.retainPrimary(&primary, device),
                 "cuDevicePrimaryCtxRetain");
    context = primary;
    timing.tick("cuDevicePrimaryCtxRetain");
  }
};

std::shared_ptr<const CudaDevice> getCudaDevice(Timing &timing) {
  static const auto device = [&timing] {
    auto cuda = std::make_shared<CudaDevice>();
    cuda->initialize(timing);
    return cuda;
  }();
  return device;
}

struct CudaProgram {
  const std::shared_ptr<const CudaDevice> cuda;
  CudaModule module = nullptr;
  CudaFunction function = nullptr;

  explicit CudaProgram(std::shared_ptr<const CudaDevice> cuda)
      : cuda(std::move(cuda)) {}
  CudaProgram(const CudaProgram &) = delete;
  ~CudaProgram() {
    const auto &driver = cuda->driver;
    if (module && driver.pushContext(cuda->context) == 0) {
      driver.unloadModule(module);
      CudaContext popped;
      driver.popContext(&popped);
    }
  }

  void load(const std::string &ptx, Timing &timing) {
    const auto &driver = cuda->driver;
    {
      CurrentCudaContext current(driver, cuda->context);
      timing.tick("cuCtxPushCurrent");
      CudaModule image;
      driver.check(driver.loadModule(&image, ptx.c_str()), "cuModuleLoadData");
      module = image;
      timing.tick("cuModuleLoadData");
      driver.check(driver.getFunction(&function, module, "spgemm_kernel"),
                   "cuModuleGetFunction");
      timing.tick("cuModuleGetFunction");
    }
    timing.tick("cuCtxPopCurrent");
  }
};

class DeviceBuffer {
  const CudaDriver &driver;
  DevicePointer address;

public:
  DeviceBuffer(const CudaDriver &driver, size_t bytes) : driver(driver) {
    driver.check(driver.allocate(&address, bytes), "cuMemAlloc");
  }
  DeviceBuffer(const DeviceBuffer &) = delete;
  ~DeviceBuffer() { driver.free(address); }

  DevicePointer get() const { return address; }
};

void initializeCodegen() {
  static const bool initialized = [] {
    llvm::InitializeAllTargetInfos();
    llvm::InitializeAllTargets();
    llvm::InitializeAllTargetMCs();
    llvm::InitializeAllAsmPrinters();
    return true;
  }();
  (void)initialized;
}

template <typename T> T takeExpected(llvm::Expected<T> result) {
  if (!result)
    throw std::runtime_error(llvm::toString(result.takeError()));
  return std::move(*result);
}

void verifyGeneratedIR(const llvm::Module &module) {
  std::string diagnostics;
  llvm::raw_string_ostream os(diagnostics);
  if (llvm::verifyModule(module, &os))
    throw std::runtime_error("invalid generated LLVM IR: " + os.str());
}

void emitDeviceKernel(llvm::Module &module, const MatmulShape &shape,
                      llvm::ArrayRef<uint32_t> rows,
                      llvm::ArrayRef<uint32_t> columns) {
  using namespace llvm::Intrinsic;

  constexpr unsigned globalSpace = 1;
  constexpr unsigned sharedSpace = 3;
  constexpr unsigned constantSpace = 4;

  llvm::IRBuilder<> b(module.getContext());
  auto *half = b.getHalfTy();
  auto *globalPtr = b.getPtrTy(globalSpace);
  auto *sharedPtr = b.getPtrTy(sharedSpace);
  auto *type = llvm::FunctionType::get(
      b.getVoidTy(), {globalPtr, globalPtr, globalPtr}, false);
  auto *kernel = llvm::Function::Create(
      type, llvm::GlobalValue::ExternalLinkage, "spgemm_kernel", module);
  kernel->setCallingConv(llvm::CallingConv::PTX_Kernel);
  auto *lhs = kernel->getArg(0);
  auto *rhs = kernel->getArg(1);
  auto *output = kernel->getArg(2);

  auto *entry = llvm::BasicBlock::Create(b.getContext(), "entry", kernel);
  auto *loop = llvm::BasicBlock::Create(b.getContext(), "reduce", kernel);
  auto *exit = llvm::BasicBlock::Create(b.getContext(), "store", kernel);
  b.SetInsertPoint(entry);

  auto offset = [&](llvm::StringRef name, llvm::ArrayRef<uint32_t> offsets,
                    ID blockIndex) {
    auto *data = llvm::ConstantDataArray::get(b.getContext(), offsets);
    auto *table = new llvm::GlobalVariable(
        module, data->getType(), true, llvm::GlobalValue::InternalLinkage, data,
        name, nullptr, llvm::GlobalVariable::NotThreadLocal, constantSpace);
    auto *block = b.CreateCall(getOrInsertDeclaration(&module, blockIndex));
    auto *address =
        b.CreateInBoundsGEP(data->getType(), table, {b.getInt32(0), block});
    return b.CreateLoad(b.getInt32Ty(), address, name);
  };
  auto *rowBase = offset("active_rows", rows, nvvm_read_ptx_sreg_ctaid_y);
  auto *columnBase =
      offset("active_columns", columns, nvvm_read_ptx_sreg_ctaid_x);

  auto *sharedType = llvm::ArrayType::get(half, wmmaExtent * wmmaExtent);
  auto sharedTile = [&](llvm::StringRef name) {
    auto *tile = new llvm::GlobalVariable(
        module, sharedType, false, llvm::GlobalValue::InternalLinkage,
        llvm::UndefValue::get(sharedType), name, nullptr,
        llvm::GlobalValue::NotThreadLocal, sharedSpace);
    tile->setAlignment(llvm::Align(32));
    return tile;
  };
  auto *sharedA = sharedTile("tile_a");
  auto *sharedB = sharedTile("tile_b");
  auto *sharedC = sharedTile("tile_c");
  auto *stride = b.getInt32(wmmaExtent);
  auto *zero = llvm::Constant::getNullValue(half);
  auto *barrier =
      getOrInsertDeclaration(&module, nvvm_barrier_cta_sync_aligned_all);
  auto *mma =
      getOrInsertDeclaration(&module, nvvm_wmma_m16n16k16_mma_row_row_f16_f16);

  // Each warp stages four rows at a time with eight lanes per row.
  auto *lane =
      b.CreateCall(getOrInsertDeclaration(&module, nvvm_read_ptx_sreg_tid_x));
  auto *laneRow = b.CreateUDiv(lane, b.getInt32(tileColumns));
  auto *laneColumn = b.CreateURem(lane, b.getInt32(tileColumns));
  constexpr unsigned rowsPerWarp = warpSize / tileColumns;
  auto address = [&](llvm::Value *base, llvm::Value *row, llvm::Value *column,
                     unsigned leadingDimension) {
    auto *index =
        b.CreateAdd(b.CreateMul(row, b.getInt32(leadingDimension)), column);
    return b.CreateInBoundsGEP(half, base, index);
  };

  b.CreateBr(loop);
  b.SetInsertPoint(loop);
  auto *k = b.CreatePHI(b.getInt32Ty(), 2, "k");
  k->addIncoming(b.getInt32(0), entry);
  auto *accumulator = b.CreatePHI(mma->getReturnType(), 2, "acc");
  accumulator->addIncoming(llvm::Constant::getNullValue(mma->getReturnType()),
                           entry);

  // Preserve the logical 16x8x8 tile by zero-padding each WMMA operand.
  auto stage = [&](llvm::Value *source, llvm::Value *shared,
                   llvm::Value *firstRow, llvm::Value *firstColumn,
                   unsigned leadingDimension, unsigned validRows) {
    auto *column = b.CreateAdd(firstColumn, laneColumn);
    auto *paddingColumn = b.CreateAdd(laneColumn, b.getInt32(tileColumns));
    for (unsigned i = 0; i < wmmaExtent; i += rowsPerWarp) {
      auto *row = b.CreateAdd(laneRow, b.getInt32(i));
      llvm::Value *value = zero;
      if (i < validRows) {
        auto *sourceRow = b.CreateAdd(firstRow, row);
        value = b.CreateLoad(
            half, address(source, sourceRow, column, leadingDimension));
      }
      b.CreateStore(value, address(shared, row, laneColumn, wmmaExtent));
      b.CreateStore(zero, address(shared, row, paddingColumn, wmmaExtent));
    }
  };
  stage(lhs, sharedA, rowBase, k, shape.paddedReduction(), tileRows);
  stage(rhs, sharedB, k, columnBase, shape.paddedColumns(), tileReduction);
  b.CreateCall(barrier, {b.getInt32(0)});

  auto loadFragment = [&](ID id, llvm::Value *tile) {
    auto *load = getOrInsertDeclaration(&module, id, {sharedPtr});
    return b.CreateCall(load, {tile, stride});
  };
  auto *a = loadFragment(nvvm_wmma_m16n16k16_load_a_f16_row_stride, sharedA);
  auto *rhsFragment =
      loadFragment(nvvm_wmma_m16n16k16_load_b_f16_row_stride, sharedB);
  auto appendFragment = [&](llvm::SmallVectorImpl<llvm::Value *> &args,
                            llvm::Value *fragment) {
    unsigned count =
        llvm::cast<llvm::StructType>(fragment->getType())->getNumElements();
    for (unsigned i = 0; i < count; ++i)
      args.push_back(b.CreateExtractValue(fragment, i));
  };
  llvm::SmallVector<llvm::Value *, 20> mmaArgs;
  appendFragment(mmaArgs, a);
  appendFragment(mmaArgs, rhsFragment);
  appendFragment(mmaArgs, accumulator);
  auto *sum = b.CreateCall(mma, mmaArgs);
  b.CreateCall(barrier, {b.getInt32(0)});

  auto *nextK = b.CreateAdd(k, b.getInt32(tileReduction));
  k->addIncoming(nextK, loop);
  accumulator->addIncoming(sum, loop);
  b.CreateCondBr(b.CreateICmpULT(nextK, b.getInt32(shape.paddedReduction())),
                 loop, exit);

  b.SetInsertPoint(exit);
  auto *store = getOrInsertDeclaration(
      &module, nvvm_wmma_m16n16k16_store_d_f16_row_stride, {sharedPtr});
  llvm::SmallVector<llvm::Value *, 6> storeArgs{sharedC};
  appendFragment(storeArgs, sum);
  storeArgs.push_back(stride);
  b.CreateCall(store, storeArgs);
  b.CreateCall(barrier, {b.getInt32(0)});

  auto *outputColumn = b.CreateAdd(columnBase, laneColumn);
  for (unsigned i = 0; i < tileRows; i += rowsPerWarp) {
    auto *row = b.CreateAdd(laneRow, b.getInt32(i));
    auto *value =
        b.CreateLoad(half, address(sharedC, row, laneColumn, wmmaExtent));
    auto *outputRow = b.CreateAdd(rowBase, row);
    b.CreateStore(
        value, address(output, outputRow, outputColumn, shape.paddedColumns()));
  }
  b.CreateRetVoid();
}

std::string emitPtx(const MatmulShape &shape, llvm::ArrayRef<uint32_t> rows,
                    llvm::ArrayRef<uint32_t> columns) {
  llvm::Triple triple("nvptx64-nvidia-cuda");
  std::string error;
  const auto *target = llvm::TargetRegistry::lookupTarget(triple, error);
  if (!target)
    throw std::runtime_error(error);

  std::unique_ptr<llvm::TargetMachine> machine(target->createTargetMachine(
      triple, "sm_86", "+ptx71", llvm::TargetOptions{}, std::nullopt));
  if (!machine)
    throw std::runtime_error("could not create an NVPTX target machine");

  llvm::LLVMContext context;
  llvm::Module module("spruce.device", context);
  module.setTargetTriple(triple);
  module.setDataLayout(machine->createDataLayout());
  emitDeviceKernel(module, shape, rows, columns);
  verifyGeneratedIR(module);

  llvm::SmallString<0> ptx;
  llvm::raw_svector_ostream output(ptx);
  llvm::legacy::PassManager passes;
  if (machine->addPassesToEmitFile(passes, output, nullptr,
                                   llvm::CodeGenFileType::AssemblyFile))
    throw std::runtime_error("NVPTX target cannot emit PTX");
  passes.run(module);
  return ptx.str().str();
}

using HostLaunch = int (*)(CudaDriver::Launch, CudaFunction, DevicePointer,
                           DevicePointer, DevicePointer);

std::unique_ptr<llvm::orc::LLJIT> compileHostLaunch(unsigned rows,
                                                    unsigned columns) {
  auto jit = takeExpected(llvm::orc::LLJITBuilder().create());
  auto context = std::make_unique<llvm::LLVMContext>();
  auto module = std::make_unique<llvm::Module>("spruce.host", *context);
  module->setDataLayout(jit->getDataLayout());
  module->setTargetTriple(jit->getTargetTriple());

  llvm::IRBuilder<> b(*context);
  auto *ptr = b.getPtrTy();
  auto *i32 = b.getInt32Ty();
  auto *i64 = b.getInt64Ty();
  auto *type = llvm::FunctionType::get(i32, {ptr, ptr, i64, i64, i64}, false);
  auto *launch = llvm::Function::Create(
      type, llvm::GlobalValue::ExternalLinkage, "spgemm", *module);
  b.SetInsertPoint(llvm::BasicBlock::Create(*context, "entry", launch));

  // The driver expects pointers to the argument slots for the device kernel.
  auto *paramsType = llvm::ArrayType::get(ptr, 3);
  auto *params = b.CreateAlloca(paramsType);
  for (unsigned i = 0; i < 3; ++i) {
    auto *slot = b.CreateAlloca(i64);
    b.CreateStore(launch->getArg(i + 2), slot);
    auto *param =
        b.CreateInBoundsGEP(paramsType, params, {b.getInt32(0), b.getInt32(i)});
    b.CreateStore(slot, param);
  }
  auto *cudaLaunchType = llvm::FunctionType::get(
      i32, {ptr, i32, i32, i32, i32, i32, i32, i32, ptr, ptr, ptr}, false);
  auto *null = llvm::ConstantPointerNull::get(ptr);
  auto *status =
      b.CreateCall(cudaLaunchType, launch->getArg(0),
                   {launch->getArg(1), b.getInt32(columns), b.getInt32(rows),
                    b.getInt32(1), b.getInt32(warpSize), b.getInt32(1),
                    b.getInt32(1), b.getInt32(0), null, params, null});
  b.CreateRet(status);
  verifyGeneratedIR(*module);

  if (auto error = jit->addIRModule(
          llvm::orc::ThreadSafeModule(std::move(module), std::move(context))))
    throw std::runtime_error(llvm::toString(std::move(error)));
  return jit;
}

} // namespace

Timing init() {
  Timing timing(4);
  getCudaDevice(timing);
  return timing;
}

void InputTensor::read() {
  taco::Tensor<double> matrix(taco::read(path, taco::Sparse));
  const auto &shape = matrix.getDimensions();
  checkMatrixShape(shape);

  std::vector<SparsityVector> sparsities(2);
  for (const auto &[coordinate, value] : matrix) {
    if (value == 0.0)
      continue;
    sparsities[0].set(coordinate[0]);
    sparsities[1].set(coordinate[1]);
  }

  adletTensor = std::make_shared<::Tensor>(shape, sparsities, name);
}

struct Kernel::CompiledKernel {
  MatmulShape shape;
  std::vector<uint32_t> activeRows;
  std::vector<uint32_t> activeColumns;
  std::unique_ptr<llvm::orc::LLJIT> jit;
  std::unique_ptr<CudaProgram> device;
  HostLaunch launch = nullptr;

  explicit CompiledKernel(MatmulShape shape) : shape(shape) {}
};

Kernel::Kernel(std::string einsum, std::vector<InputTensor> ins)
    : einsum(std::move(einsum)), ins(std::move(ins)) {
  llvm::erase_if(this->einsum, [](char c) { return llvm::isSpace(c); });
}

Kernel::Kernel(std::string einsum, std::string, std::vector<InputTensor> ins)
    : Kernel(std::move(einsum), std::move(ins)) {}

Kernel::~Kernel() = default;

Timing Kernel::compile() {
  Timing t(11);
  checkMatmulExpression(einsum);
  if (ins.size() != 2 || !ins[0].adletTensor || !ins[1].adletTensor)
    throw std::invalid_argument("SpGEMM requires two loaded input matrices");

  const auto &lhs = *ins[0].adletTensor;
  const auto &rhs = *ins[1].adletTensor;
  checkMatrixShape(lhs.sizes);
  checkMatrixShape(rhs.sizes);
  if (lhs.sizes[1] != rhs.sizes[0])
    throw std::invalid_argument("SpGEMM input inner dimensions must match");
  if (lhs.sparsities.size() != 2 || rhs.sparsities.size() != 2)
    throw std::invalid_argument("SpGEMM requires two axis masks per input");

  auto a = std::make_shared<::Tensor>(lhs.sizes, lhs.sparsities, lhs.name);
  auto b = std::make_shared<::Tensor>(rhs.sizes, rhs.sparsities, rhs.name);
  auto output = std::make_shared<::Tensor>(
      std::vector<int>{lhs.sizes[0], rhs.sizes[1]}, "out");
  // Only forward propagation changes the output masks for this contraction.
  ::Einsum contraction({a, b}, output, einsum);
  contraction.propagate(Direction::FORWARD);

  MatmulShape shape{static_cast<unsigned>(lhs.sizes[0]),
                    static_cast<unsigned>(rhs.sizes[1]),
                    static_cast<unsigned>(lhs.sizes[1])};
  auto program = std::make_unique<CompiledKernel>(shape);
  auto &rows = program->activeRows;
  auto &columns = program->activeColumns;
  rows = activeTileOffsets(output->sparsities[0], shape.rows, tileRows);
  columns =
      activeTileOffsets(output->sparsities[1], shape.columns, tileColumns);
  t.tick("spa");

  if (!rows.empty() && !columns.empty() && shape.reduction != 0) {
    initializeCodegen();
    auto ptx = emitPtx(shape, rows, columns);
    t.tick("nvptx");

    program->jit = compileHostLaunch(rows.size(), columns.size());
    program->launch =
        takeExpected(program->jit->lookup("spgemm")).toPtr<HostLaunch>();
    t.tick("orc");

    program->device = std::make_unique<CudaProgram>(getCudaDevice(t));
    program->device->load(ptx, t);
  }

  compiled = std::move(program);
  return t;
}

Timing Kernel::run() {
  if (!compiled)
    throw std::logic_error("compile the Spruce kernel before running it");

  Timing t(1);
  const auto &program = *compiled;
  const auto &shape = program.shape;
  auto a = packInput(ins[0], {shape.rows, shape.reduction},
                     {shape.paddedRows(), shape.paddedReduction()},
                     program.activeRows, 0);
  auto b = packInput(ins[1], {shape.reduction, shape.columns},
                     {shape.paddedReduction(), shape.paddedColumns()},
                     program.activeColumns, 1);
  auto c = std::make_unique<_Float16[]>(shape.rows * shape.columns);

  if (program.device) {
    const auto &device = *program.device;
    const auto &driver = device.cuda->driver;
    CurrentCudaContext current(driver, device.cuda->context);
    size_t aBytes = a.size() * sizeof(_Float16);
    size_t bBytes = b.size() * sizeof(_Float16);
    size_t cBytes =
        shape.paddedRows() * shape.paddedColumns() * sizeof(_Float16);
    DeviceBuffer deviceA(driver, aBytes);
    DeviceBuffer deviceB(driver, bBytes);
    DeviceBuffer deviceC(driver, cBytes);
    driver.check(driver.copyToDevice(deviceA.get(), a.data(), aBytes),
                 "cuMemcpyHtoD(A)");
    driver.check(driver.copyToDevice(deviceB.get(), b.data(), bBytes),
                 "cuMemcpyHtoD(B)");
    driver.check(driver.clear(deviceC.get(), 0, cBytes), "cuMemsetD8(C)");
    driver.check(program.launch(driver.launch, device.function, deviceA.get(),
                                deviceB.get(), deviceC.get()),
                 "cuLaunchKernel");

    if (shape.columns == shape.paddedColumns()) {
      size_t bytes = shape.rows * shape.columns * sizeof(_Float16);
      driver.check(driver.copyToHost(c.get(), deviceC.get(), bytes),
                   "cuMemcpyDtoH(C)");
    } else {
      std::vector<_Float16> padded(shape.rows * shape.paddedColumns());
      driver.check(driver.copyToHost(padded.data(), deviceC.get(),
                                     padded.size() * sizeof(_Float16)),
                   "cuMemcpyDtoH(C)");
      for (unsigned row = 0; row < shape.rows; ++row)
        std::copy_n(padded.data() + row * shape.paddedColumns(), shape.columns,
                    c.get() + row * shape.columns);
    }
  }

  resultData = std::move(c);
  result = {resultData.get(),
            resultData.get(),
            0,
            {shape.rows, shape.columns},
            {shape.columns, 1}};
  t.tick("run");
  return t;
}

// -----------------------------------------------------------------------------
// Timing
// -----------------------------------------------------------------------------

void Timing::tick(const std::string &label) {
  auto now = Clock::now();
  double elapsed =
      std::chrono::duration<double, std::milli>(now - start).count();

  start = now;
  entries.push_back({label, elapsed});
}

void Timing::print() {
  for (auto &[label, time] : entries) {
    std::cout << label << ": " << time << " ms\n";
  }
}

void Timing::Aggregator::iterate(int n, const std::function<Timing()> &f) {
  for (int i = 0; i < n; ++i) {
    Timing t = f();
    for (const auto &[label, time] : t.entries) {
      samples[label].push_back(time);
    }
  }
}

double median(std::vector<double> v) {
  const size_t n = v.size();
  const size_t mid = n / 2;

  std::nth_element(v.begin(), v.begin() + mid, v.end());

  if (n % 2 == 1) {
    return v[mid];
  }

  const double lower_mid = *std::max_element(v.begin(), v.begin() + mid);
  return lower_mid + (v[mid] - lower_mid) / 2.0;
}

void Timing::Aggregator::print() {
  std::cout << "-- Timing::Aggregator --" << "\n";
  for (auto &[key, times] : samples) {
    double m = median(times);
    std::cout << std::string_view(key) << ": " << "median=" << m << " ms "
              << "n=" << times.size() << "\n";
  }
}

void Timing::Aggregator::saveToCSV(const std::string &path) {
  std::ofstream out(path);

  out << "label,iter,time\n";

  for (const auto &[label, times] : samples) {
    for (const auto &[index, time] : llvm::enumerate(times)) {
      out << std::string_view(label) << ',' << index << ',' << time << '\n';
    }
  }
}

} // namespace spruce
