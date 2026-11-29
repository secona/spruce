#include "spruce/Spruce.h"
#include "spruce/Analyses/SparsityAnalysis.h"
#include "spruce/Dialect/Spruce/IR/SpruceAttributes.h"
#include "spruce/Dialect/Spruce/IR/SpruceDialect.h"
#include "spruce/Pipelines/SprucePipeline.h"

#include "taco/tensor.h"

#include "adlet/graph.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <utility>

namespace spruce {

namespace {

constexpr std::int64_t chunkSize = 64;

mlir::DenseI64ArrayAttr chunkBitsToWords(mlir::MLIRContext *ctx,
                                         const SparsityVector &mask,
                                         int extent) {
  std::vector<int64_t> out;

  const size_t numChunks = (extent + chunkSize - 1) / chunkSize;
  for (size_t c = 0; c < numChunks; c++) {
    const size_t offset = c * chunkSize;
    const size_t numBits = std::min<size_t>(chunkSize, extent - offset);

    uint64_t bits = 0;
    for (size_t i = 0; i < numBits; i++) {
      if (mask.test(offset + i))
        bits |= uint64_t{1} << i;
    }

    out.push_back(bits);
  }

  return mlir::DenseI64ArrayAttr::get(ctx, out);
}

mlir::RankedTensorType encodedType(mlir::Type type,
                                   const adlet::Tensor &tensor) {
  auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(type);
  llvm::SmallVector<int64_t> shape(tensor.sizes.begin(), tensor.sizes.end());

  auto *ctx = type.getContext();
  llvm::SmallVector<mlir::spruce::DimMaskAttr> dims;
  for (auto [extent, mask] : llvm::zip_equal(shape, tensor.sparsities)) {
    dims.push_back(mlir::spruce::DimMaskAttr::get(
        ctx, extent, chunkBitsToWords(ctx, mask, extent)));
  }

  return mlir::RankedTensorType::Builder(ranked).setShape(shape).setEncoding(
      mlir::spruce::SparsityAttr::get(ctx, dims));
}

void attachOutputSparsity(mlir::ModuleOp module,
                          llvm::ArrayRef<InputTensor> inputs,
                          std::shared_ptr<adlet::Tensor> out) {
  mlir::linalg::GenericOp target;
  module.walk([&](mlir::linalg::GenericOp op) {
    auto bind = op->getAttrOfType<mlir::StringAttr>("spruce.bind");
    if (bind && bind.getValue() == "out") {
      if (target)
        throw std::runtime_error("multiple linalg.generic ops bind 'out'");
      target = op;
    }
  });

  if (!target)
    throw std::runtime_error("no linalg.generic op with bind 'out'");

  auto *ctx = module.getContext();
  ctx->getOrLoadDialect<mlir::spruce::SpruceDialect>();

  auto func = target->getParentOfType<mlir::func::FuncOp>();

  for (auto arg : func.getArguments()) {
    auto index = arg.getArgNumber();
    auto bind = func.getArgAttrOfType<mlir::StringAttr>(index, "spruce.bind");
    if (!bind)
      continue;

    auto input = llvm::find_if(inputs, [&](const InputTensor &input) {
      return bind.getValue() == input.name;
    });

    arg.setType(encodedType(arg.getType(), *input->adletTensor));
    func.removeArgAttr(index, "spruce.bind");
  }

  auto result = target.getResult(0);
  auto outputType = encodedType(result.getType(), *out);

  auto *init = target.getDpsInitOperand(0);
  auto dest = init->get();

  // Maybe not find linalg.fill?
  auto fill = dest.getDefiningOp<mlir::linalg::FillOp>();
  auto empty = fill ? fill.getDpsInitOperand(0)->get() : dest;

  if (auto alloc = empty.getDefiningOp<mlir::tensor::EmptyOp>())
    alloc.getDynamicSizesMutable().clear();
  empty.setType(outputType);
  dest.setType(outputType);
  result.setType(outputType);

  for (auto &block : func.getBody()) {
    if (auto ret =
            mlir::dyn_cast<mlir::func::ReturnOp>(block.getTerminator())) {
      func.setType(mlir::FunctionType::get(
          module.getContext(), func.getBody().front().getArgumentTypes(),
          ret.getOperandTypes()));
      break;
    }
  }

  target->removeAttr("spruce.bind");
}

} // namespace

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
// InputMLIR
// -----------------------------------------------------------------------------

void InputMLIR::read() {
  auto file = llvm::MemoryBuffer::getFile(path);
  if (!file)
    throw std::runtime_error(file.getError().message());

  src = (*file)->getBuffer().str();
}

// -----------------------------------------------------------------------------
// Kernel
// -----------------------------------------------------------------------------

Kernel::Kernel(std::string einsum, std::string src,
               std::vector<InputTensor> ins)
    : einsum(einsum), mlirSrc(src), ins(ins), mlirContext([]() {
        mlir::DialectRegistry registry;
        registry.insert<mlir::spruce::SpruceDialect>();
        mlir::registerAllDialects(registry);
        mlir::registerAllExtensions(registry);
        mlir::registerAllGPUToLLVMIRTranslations(registry);
        mlir::registerAllToLLVMIRTranslations(registry);
        mlir::registerBuiltinDialectTranslation(registry);
        return mlir::MLIRContext(registry);
      }()) {}

Kernel::~Kernel() { std::free(result.basePtr); }

Timing Kernel::compile() {
  Timing t(5);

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

  // ---------------------------------------------------------------------------
  // Lowering MLIR
  // ---------------------------------------------------------------------------

  auto module =
      mlir::parseSourceString<mlir::ModuleOp>(mlirSrc, &mlirContext);
  if (!module)
    throw std::runtime_error("Failed to parse the built-in Spruce kernel");

  attachOutputSparsity(*module, ins, out);

  // Lower using -spruce-pipeline to LLVM dialecct.
  mlir::PassManager pm(&mlirContext);
  mlir::spruce::buildSprucePipeline(pm);
  if (pm.run(*module).failed())
    throw std::runtime_error("Failed to lower the built-in Spruce kernel");

  t.tick("mlir");

  // ---------------------------------------------------------------------------
  // Translate to LLVM
  // ---------------------------------------------------------------------------

  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();

  auto optPipeline = mlir::makeOptimizingTransformer(
      /*optLevel=*/3, /*sizeLevel=*/0,
      /*targetMachine=*/nullptr);
  std::vector<llvm::StringRef> sharedLibs = {SPRUCE_CUDA_RUNTIME_LIBRARY};
  mlir::ExecutionEngineOptions options;
  options.transformer = optPipeline;
  options.sharedLibPaths = sharedLibs;

  auto maybeEngine = mlir::ExecutionEngine::create(*module, options);
  if (!maybeEngine)
    throw std::runtime_error(llvm::toString(maybeEngine.takeError()));
  engine = std::move(*maybeEngine);

  engine->initialize();
  auto maybeSpgemm = engine->lookupPacked("spgemm");
  if (!maybeSpgemm)
    throw std::runtime_error(llvm::toString(maybeSpgemm.takeError()));
  kernelFn = *maybeSpgemm;

  t.tick("execution-engine");

  return t;
}

Timing Kernel::run() {
  Timing t(1);

  // ---------------------------------------------------------------------------
  // Invoke
  // ---------------------------------------------------------------------------

  auto pack = [](const InputTensor &input, std::vector<_Float16> &data) {
    taco::Tensor<double> matrix(taco::read(input.path, taco::Sparse));
    const auto &shape = input.adletTensor->sizes;
    if (matrix.getDimensions() != shape)
      throw std::runtime_error("matrix dimensions changed for " + input.name);

    int64_t rows = shape[0], cols = shape[1];
    data.resize(rows * cols);
    for (const auto &[crd, value] : matrix)
      data[crd[0] * cols + crd[1]] = static_cast<_Float16>(value);

    return StridedMemRefType<_Float16, 2>{
        data.data(), data.data(), 0, {rows, cols}, {cols, 1}};
  };

  std::vector<_Float16> aData, bData;
  auto a = pack(ins[0], aData);
  auto b = pack(ins[1], bData);
  StridedMemRefType<_Float16, 2> c{};

  void *args[] = {
      &a.basePtr, &a.data, &a.offset,
      &a.sizes[0], &a.sizes[1], &a.strides[0], &a.strides[1],
      &b.basePtr, &b.data, &b.offset,
      &b.sizes[0], &b.sizes[1], &b.strides[0], &b.strides[1],
      &c,
  };

  kernelFn(args);

  std::free(result.basePtr);
  result = c;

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
