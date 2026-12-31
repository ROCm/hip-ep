/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// HIP host headers must precede LLVM headers on MSVC.
#include <hip/hip_runtime_api.h>

#include "Conversion/TorchToHip/Passes.h"
#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/SourceDialects.h"
#include "HipDevice.h"
#include "HipDeviceSelection.h"
#include "LlvmIrJit.h"
#include "compilation_options_schema.h"
#include "custom_op_mlir.hpp"
#include "hip-c/pytorch_backend.h"
#include "hip/Compiler/CompilerDriver.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/InitAllPasses.h"
#include "hip/artifact_abi.h"
#include "hip/flatbuffers_json.h"
#include "hip_custom_kernels.h"
#include "hipdnn_ep_runtime.h"
#include "morphizen-foundation/file_io.hpp"

#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/thread.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using mlir_compilation::output_allocator_t;
using mlir_compilation::customop::LlvmIrJit;
namespace abi = hipdnn::abi;

thread_local std::string lastError;

class UnsupportedGraph : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

void checkHip(hipError_t status, const char *operation) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(status));
}

class DeviceGuard {
public:
  explicit DeviceGuard(int device) {
    checkHip(hipGetDevice(&previous), "get the current HIP device");
    if (previous != device) {
      checkHip(hipSetDevice(device), "select the graph's HIP device");
      changed = true;
    }
  }

  ~DeviceGuard() {
    if (changed)
      (void)hipSetDevice(previous);
  }

  DeviceGuard(const DeviceGuard &) = delete;
  DeviceGuard &operator=(const DeviceGuard &) = delete;

private:
  int previous = 0;
  bool changed = false;
};

// Keeps externalized constants in memory on behalf of the existing compiler
// and runtime. All writers finish before the runtime can create a reader.
class MemoryFileSystem final : public morphizen::FileSystem {
  class Reader final : public morphizen::FileReader {
  public:
    explicit Reader(std::vector<char> &contents) : contents(contents) {}
    size_t size() const override { return contents.size(); }
    void rewind() const override { offset = 0; }
    void *mmap() override { return contents.data(); }

    size_t fread(void *buffer, size_t bytes) const override {
      const size_t count = std::min(bytes, contents.size() - offset);
      if (count != 0) {
        std::memcpy(buffer, contents.data() + offset, count);
        offset += count;
      }
      return count;
    }

  private:
    std::vector<char> &contents;
    mutable size_t offset = 0;
  };

  class Writer final : public morphizen::FileWriter {
  public:
    explicit Writer(std::vector<char> &contents) : contents(contents) {}

    size_t fwrite(const void *buffer, size_t bytes) const override {
      if (bytes != 0) {
        const auto *data = static_cast<const char *>(buffer);
        contents.insert(contents.end(), data, data + bytes);
      }
      return bytes;
    }

  private:
    std::vector<char> &contents;
  };

public:
  morphizen::FileReader *create_reader(const char *path) override {
    auto it = files.find(path);
    return it == files.end() ? nullptr : new Reader(it->second);
  }

  morphizen::FileWriter *create_writer(const char *path) override {
    auto &contents = files[path];
    contents.clear();
    return new Writer(contents);
  }

  void destroy_reader(morphizen::FileReader *reader) override { delete reader; }
  void destroy_writer(morphizen::FileWriter *writer) override { delete writer; }

  // The runtime copies constants to the device during inference_init and keeps
  // no reader afterwards, so the host copies are dropped once init returns.
  void release() { files.clear(); }

private:
  std::unordered_map<std::string, std::vector<char>> files;
};

// Dynamic dimensions are -1 in sizes, and a stride that depends on one is -1.
struct TensorDesc {
  hipep_pytorch_dtype dtype;
  size_t elementSize;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;

  bool isDynamic() const {
    return std::any_of(sizes.begin(), sizes.end(),
                       [](int64_t size) { return size < 0; });
  }
};

hipep_pytorch_dtype abiDtype(mlir::Type type) {
  if (type.isF32())
    return HIPEP_PYTORCH_FLOAT32;
  if (type.isF16())
    return HIPEP_PYTORCH_FLOAT16;
  if (type.isSignlessInteger(64))
    return HIPEP_PYTORCH_INT64;
  if (type.isSignlessInteger(32))
    return HIPEP_PYTORCH_INT32;
  if (type.isSignlessInteger(1))
    return HIPEP_PYTORCH_BOOL;
  if (type.isBF16())
    return HIPEP_PYTORCH_BFLOAT16;
  throw UnsupportedGraph(
      "unsupported element type in PyTorch graph arguments or results");
}

TensorDesc describe(mlir::Type type) {
  auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (!tensor || tensor.getEncoding())
    throw UnsupportedGraph(
        "expected contiguous PyTorch graph arguments and results");
  const auto elementType = tensor.getElementType();
  TensorDesc desc{abiDtype(elementType),
                  (elementType.getIntOrFloatBitWidth() + 7) / 8,
                  {},
                  {}};
  const auto shape = tensor.getShape();
  desc.sizes.assign(shape.begin(), shape.end());
  desc.strides.resize(shape.size());
  const int64_t maxElements =
      (std::numeric_limits<int64_t>::max)() / desc.elementSize;
  int64_t stride = 1;
  for (size_t dim = shape.size(); dim > 0; --dim) {
    const int64_t extent = shape[dim - 1];
    if (mlir::ShapedType::isDynamic(extent)) {
      desc.sizes[dim - 1] = -1;
      desc.strides[dim - 1] = stride;
      stride = -1;
      continue;
    }
    if (extent <= 0 || (stride > 0 && extent > maxElements / stride))
      throw UnsupportedGraph("empty or oversized PyTorch graph tensor");
    desc.strides[dim - 1] = stride;
    if (stride > 0)
      stride *= extent;
  }
  return desc;
}

void collectTensorMetadata(mlir::ModuleOp module, mlir::TypeRange types,
                           llvm::StringRef countName,
                           llvm::StringRef shapesName,
                           llvm::StringRef sizesName, llvm::StringRef typesName,
                           std::vector<TensorDesc> &descs) {
  mlir::Builder builder(module.getContext());
  llvm::SmallVector<mlir::Attribute> shapes;
  llvm::SmallVector<mlir::Attribute> elementTypes;
  llvm::SmallVector<int64_t> elementSizes;
  descs.reserve(types.size());
  for (mlir::Type type : types) {
    auto &desc = descs.emplace_back(describe(type));
    shapes.push_back(builder.getDenseI64ArrayAttr(
        mlir::cast<mlir::RankedTensorType>(type).getShape()));
    elementSizes.push_back(desc.elementSize);
    std::string text;
    llvm::raw_string_ostream stream(text);
    mlir::cast<mlir::RankedTensorType>(type).getElementType().print(stream);
    elementTypes.push_back(builder.getStringAttr(stream.str()));
  }
  module->setAttr(countName, builder.getI64IntegerAttr(types.size()));
  module->setAttr(shapesName, builder.getArrayAttr(shapes));
  module->setAttr(sizesName, builder.getDenseI64ArrayAttr(elementSizes));
  module->setAttr(typesName, builder.getArrayAttr(elementTypes));
}

// Whether the tensor's byte size fits in int64, so that sizes computed from
// shape symbols cannot wrap an allocation or overlap check.
bool fitsInBytes(const TensorDesc &desc) {
  uint64_t bytes = desc.elementSize;
  for (const int64_t extent : desc.sizes) {
    if (extent <= 0 ||
        bytes > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) /
                    static_cast<uint64_t>(extent))
      return false;
    bytes *= static_cast<uint64_t>(extent);
  }
  return true;
}

// Callers pass a descriptor with concrete sizes.
size_t tensorBytes(const TensorDesc &desc) {
  size_t bytes = desc.elementSize;
  for (const int64_t extent : desc.sizes)
    bytes *= static_cast<size_t>(extent);
  return bytes;
}

// A dimension size that is an affine function of the graph's shape symbols,
// restricted to linear terms: constant + sum(coefficient * symbol).
struct DimExpr {
  int64_t constant = 0;
  std::vector<std::pair<unsigned, int64_t>> terms;

  static std::optional<DimExpr> fromAffine(mlir::AffineExpr expr) {
    switch (expr.getKind()) {
    case mlir::AffineExprKind::Constant:
      return DimExpr{mlir::cast<mlir::AffineConstantExpr>(expr).getValue(), {}};
    case mlir::AffineExprKind::SymbolId:
      return DimExpr{
          0, {{mlir::cast<mlir::AffineSymbolExpr>(expr).getPosition(), 1}}};
    case mlir::AffineExprKind::Add: {
      auto binary = mlir::cast<mlir::AffineBinaryOpExpr>(expr);
      auto lhs = fromAffine(binary.getLHS());
      auto rhs = fromAffine(binary.getRHS());
      if (!lhs || !rhs)
        return std::nullopt;
      // An expression whose coefficients overflow is not representable, so
      // it is refused like any other non-linear expression.
      const auto constant = llvm::checkedAdd(lhs->constant, rhs->constant);
      if (!constant)
        return std::nullopt;
      lhs->constant = *constant;
      for (const auto &term : rhs->terms)
        if (!lhs->add(term.first, term.second))
          return std::nullopt;
      return lhs;
    }
    case mlir::AffineExprKind::Mul: {
      auto binary = mlir::cast<mlir::AffineBinaryOpExpr>(expr);
      auto lhs = fromAffine(binary.getLHS());
      auto rhs = fromAffine(binary.getRHS());
      if (!lhs || !rhs)
        return std::nullopt;
      if (!lhs->terms.empty())
        std::swap(lhs, rhs);
      if (!lhs->terms.empty())
        return std::nullopt;
      const int64_t factor = lhs->constant;
      const auto constant = llvm::checkedMul(rhs->constant, factor);
      if (!constant)
        return std::nullopt;
      rhs->constant = *constant;
      for (auto &term : rhs->terms) {
        const auto scaled = llvm::checkedMul(term.second, factor);
        if (!scaled)
          return std::nullopt;
        term.second = *scaled;
      }
      return rhs;
    }
    default:
      return std::nullopt;
    }
  }

  // False if the summed coefficient overflows.
  bool add(unsigned symbol, int64_t coefficient) {
    for (auto &term : terms)
      if (term.first == symbol) {
        const auto sum = llvm::checkedAdd(term.second, coefficient);
        if (!sum)
          return false;
        term.second = *sum;
        return true;
      }
    terms.emplace_back(symbol, coefficient);
    return true;
  }

  // The value given the symbols' values; nullopt if one is not known yet. A
  // value that does not fit in int64 is refused, since a wrapped size would
  // pass the checks that follow it.
  std::optional<int64_t>
  evaluate(const std::vector<std::optional<int64_t>> &values) const {
    int64_t result = constant;
    for (const auto &[symbol, coefficient] : terms) {
      if (!values[symbol])
        return std::nullopt;
      const auto product = llvm::checkedMul(coefficient, *values[symbol]);
      const auto sum =
          product ? llvm::checkedAdd(result, *product) : std::nullopt;
      if (!sum)
        throw std::invalid_argument(
            "a shape expression overflows for these input sizes");
      result = *sum;
    }
    return result;
  }
};

struct Symbol {
  std::string name;
  int64_t min;
  int64_t max;
};

bool rangesOverlap(const void *a, size_t aBytes, const void *b, size_t bBytes) {
  const auto x = reinterpret_cast<uintptr_t>(a);
  const auto y = reinterpret_cast<uintptr_t>(b);
  return x < y + bBytes && y < x + aBytes;
}

// Hands the graph the caller's output buffers. The generated code writes
// through whatever it is given, so a request that does not match the planned
// output is never answered with NULL: it gets a scratch buffer of the requested
// size and the run fails once the graph returns.
struct OutputBinding {
  void *const *data;
  const std::vector<TensorDesc> &descriptors;
  std::string error;
  std::vector<void *> scratch;

  OutputBinding(void *const *data, const std::vector<TensorDesc> &descriptors)
      : data(data), descriptors(descriptors) {}
  OutputBinding(const OutputBinding &) = delete;
  OutputBinding &operator=(const OutputBinding &) = delete;
  ~OutputBinding() {
    for (void *buffer : scratch)
      (void)hipFree(buffer);
  }

  static void *allocate(void *self, int64_t index, const int64_t *shape,
                        int64_t rank, int64_t elementSize) {
    auto &binding = *static_cast<OutputBinding *>(self);
    if (index >= 0 && static_cast<size_t>(index) < binding.descriptors.size()) {
      const auto &desc = binding.descriptors[index];
      if (rank == static_cast<int64_t>(desc.sizes.size()) &&
          elementSize == static_cast<int64_t>(desc.elementSize) &&
          (rank == 0 ||
           (shape && std::equal(desc.sizes.begin(), desc.sizes.end(), shape))))
        return binding.data[index];
    }
    // The generated code calls this through C frames, which an exception
    // cannot unwind: the fallback builds a message and grows `scratch`, and
    // either can run out of host memory.
    try {
      return binding.fallback(index, shape, rank, elementSize);
    } catch (...) {
      fatal("out of host memory while answering a mismatched output request");
    }
  }

private:
  void *fallback(int64_t index, const int64_t *shape, int64_t rank,
                 int64_t elementSize) {
    if (error.empty())
      error = "the graph produced output " + std::to_string(index) +
              " with a shape that differs from the one computed from the "
              "inputs";
    uint64_t bytes = elementSize > 0 ? static_cast<uint64_t>(elementSize) : 1;
    for (int64_t dim = 0; shape && dim < rank; ++dim) {
      const uint64_t extent = shape[dim] > 0 ? shape[dim] : 1;
      if (bytes > (std::numeric_limits<uint64_t>::max)() / extent)
        fatal("the requested output size overflows");
      bytes *= extent;
    }
    // Room first, so that recording the buffer cannot fail and leak it.
    scratch.reserve(scratch.size() + 1);
    void *buffer = nullptr;
    if (hipMalloc(&buffer, static_cast<size_t>(bytes)) != hipSuccess)
      fatal("cannot allocate a scratch buffer for the requested output");
    scratch.push_back(buffer);
    return buffer;
  }

  // The generated code builds a memref from the returned pointer, so a null
  // return would fault on the first write with no diagnostic, and an exception
  // cannot unwind through its C frames. Stop here, as the ONNX Runtime
  // allocator callback does, instead of relying on `error` that is only read
  // after the graph returns.
  [[noreturn]] static void fatal(const char *what) {
    std::fprintf(stderr, "hip-ep PyTorch output allocator: %s\n", what);
    std::abort();
  }
};

} // namespace

struct hipep_pytorch_executable {
  explicit hipep_pytorch_executable(int device) : device(device) {}

  ~hipep_pytorch_executable() {
    if (state)
      cleanup(state);
    for (const auto &buffer : staging)
      if (buffer.first)
        (void)hipFree(buffer.first);
  }

  int device;
  std::vector<TensorDesc> inputs;
  std::vector<TensorDesc> outputs;
  // Present when a size is dynamic: the shape symbols with their ranges and,
  // per tensor and dimension, the expression the size equals (nullopt for a
  // static size or a dynamic input size the export did not bind).
  std::vector<Symbol> symbols;
  std::vector<std::vector<std::optional<DimExpr>>> inputDims;
  std::vector<std::vector<std::optional<DimExpr>>> outputDims;
  bool dynamic = false;
  MemoryFileSystem files;
  std::unique_ptr<LlvmIrJit> jit;
  int (*cleanup)(void *) = nullptr;
  int (*compute)(void *, mlir_compilation::span_t *) = nullptr;
  void (*setOutputAllocator)(void *, const output_allocator_t *) = nullptr;
  void *(*exchangeStream)(void *, void *) = nullptr;
  void *state = nullptr;
  // Per-output device buffers that stand in for caller outputs overlapping an
  // input, grown on demand and reused between runs.
  std::vector<std::pair<void *, size_t>> staging;
  std::mutex mutex;
};

namespace {

std::vector<std::optional<DimExpr>> dimExprs(const TensorDesc &desc,
                                             mlir::AffineMap shape) {
  std::vector<std::optional<DimExpr>> dims(desc.sizes.size());
  if (!shape || shape.getNumResults() != desc.sizes.size())
    return dims;
  for (size_t dim = 0; dim < dims.size(); ++dim)
    if (desc.sizes[dim] < 0)
      dims[dim] = DimExpr::fromAffine(shape.getResult(dim));
  return dims;
}

// Records how the sizes of a graph with dynamic dimensions follow from the
// input sizes. A graph whose result sizes cannot be computed from the inputs
// is rejected here, so a compiled executable can always answer the output
// shape query.
void recordDynamicShapes(const mlir::hip::pytorch::SymbolicSignature &signature,
                         hipep_pytorch_executable &executable) {
  executable.dynamic =
      std::any_of(executable.inputs.begin(), executable.inputs.end(),
                  [](const TensorDesc &desc) { return desc.isDynamic(); }) ||
      std::any_of(executable.outputs.begin(), executable.outputs.end(),
                  [](const TensorDesc &desc) { return desc.isDynamic(); });
  if (!executable.dynamic)
    return;
  for (const auto &symbol : signature.symbols)
    executable.symbols.push_back({symbol.name, symbol.min, symbol.max});
  for (size_t index = 0; index < executable.inputs.size(); ++index) {
    const mlir::AffineMap binding = index < signature.inputs.size()
                                        ? signature.inputs[index]
                                        : mlir::AffineMap();
    executable.inputDims.push_back(dimExprs(executable.inputs[index], binding));
    // The conversion relies on every binding the export gave an input, but the
    // runtime can only check the linear ones. Accepting the rest would admit
    // sizes the conversion assumed away, so the graph is refused instead.
    const auto &desc = executable.inputs[index];
    if (!binding || binding.getNumResults() != desc.sizes.size())
      continue;
    for (size_t dim = 0; dim < desc.sizes.size(); ++dim)
      if (desc.sizes[dim] < 0 && !executable.inputDims.back()[dim])
        throw UnsupportedGraph(
            "input " + std::to_string(index) + " dimension " +
            std::to_string(dim) +
            " is bound to a size that is not a linear function of the shape "
            "symbols");
  }
  for (size_t index = 0; index < executable.outputs.size(); ++index)
    executable.outputDims.push_back(
        dimExprs(executable.outputs[index], index < signature.outputs.size()
                                                ? signature.outputs[index]
                                                : mlir::AffineMap()));

  // A symbol is known at run time if some input size is a single symbol.
  std::vector<bool> solvable(executable.symbols.size(), false);
  for (const auto &dims : executable.inputDims)
    for (const auto &dim : dims)
      if (dim && dim->terms.size() == 1 && dim->terms[0].second != 0)
        solvable[dim->terms[0].first] = true;
  for (size_t index = 0; index < executable.outputs.size(); ++index)
    for (size_t dim = 0; dim < executable.outputs[index].sizes.size(); ++dim) {
      if (executable.outputs[index].sizes[dim] >= 0)
        continue;
      const auto &expr = executable.outputDims[index][dim];
      if (!expr)
        throw UnsupportedGraph(
            "output " + std::to_string(index) + " dimension " +
            std::to_string(dim) +
            " is dynamic but is not a linear function of the shape symbols");
      for (const auto &term : expr->terms)
        if (!solvable[term.first])
          throw UnsupportedGraph("output " + std::to_string(index) +
                                 " dimension " + std::to_string(dim) +
                                 " depends on shape symbol " +
                                 executable.symbols[term.first].name +
                                 ", which no input size determines");
    }
}

void prepareEntryPoint(mlir::ModuleOp module,
                       hipep_pytorch_executable &executable,
                       std::string &diagnostics) {
  mlir::hip::pytorch::SymbolicSignature signature;
  auto entry = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (entry && module.lookupSymbol("main_graph"))
    throw UnsupportedGraph(
        "the module defines both main (Torch) and main_graph (HIP) entries");
  if (entry) {
    auto ctxType = mlir::hip::ContextType::get(module.getContext());
    if (mlir::failed(entry.insertArgument(0, ctxType, {}, entry.getLoc())))
      throw UnsupportedGraph("could not add the HIP context argument");
    signature = mlir::hip::pytorch::collectSymbolicSignature(entry, 1);
    mlir::PassManager lower(module.getContext());
    lower.addPass(mlir::hip::pytorch::createConvertTorchToHipPass());
    if (mlir::failed(lower.run(module)))
      throw UnsupportedGraph(
          diagnostics.empty() ? "Torch-to-HIP lowering failed" : diagnostics);
    entry = module.lookupSymbol<mlir::func::FuncOp>("main");
    if (!entry || module.lookupSymbol("main_graph") ||
        mlir::failed(mlir::SymbolTable::replaceAllSymbolUses(
            entry, mlir::StringAttr::get(module.getContext(), "main_graph"),
            module)))
      throw UnsupportedGraph("could not install the lowered PyTorch entry");
    entry.setName("main_graph");
  } else {
    entry = module.lookupSymbol<mlir::func::FuncOp>("main_graph");
  }

  if (!entry || !entry.isPublic() || !entry.getBody().hasOneBlock() ||
      entry.getNumArguments() == 0 || entry.getNumResults() == 0 ||
      !mlir::isa<mlir::hip::ContextType>(entry.getArgument(0).getType()))
    throw UnsupportedGraph("expected a public PyTorch graph entry with a HIP "
                           "context and tensor results");

  collectTensorMetadata(module, entry.getArgumentTypes().drop_front(),
                        "hipdnn.input_count", "hipdnn.input_shapes",
                        "hipdnn.input_element_sizes",
                        "hipdnn.input_element_types", executable.inputs);
  collectTensorMetadata(module, entry.getResultTypes(), "hipdnn.output_count",
                        "hipdnn.output_shapes", "hipdnn.output_element_sizes",
                        "hipdnn.output_element_types", executable.outputs);
  recordDynamicShapes(signature, executable);
}

void loadExecutable(hipep_pytorch_executable &executable,
                    llvm::StringRef bitcode) {
  executable.jit = LlvmIrJit::createSharingRuntime(bitcode, "pytorch");
  if (!executable.jit)
    throw std::runtime_error("could not JIT-load the PyTorch graph");

  auto &jit = *executable.jit;
  const auto init =
      jit.get_method<int, void **, void *, const void *>(abi::kInferenceInit);
  executable.cleanup = jit.get_method<int, void *>(abi::kInferenceCleanup);
  executable.compute = jit.get_method<int, void *, mlir_compilation::span_t *>(
      abi::kInferenceCompute);
  executable.setOutputAllocator =
      jit.get_method<void, void *, const output_allocator_t *>(
          abi::kSetOutputAllocator);
  executable.exchangeStream =
      jit.get_method<void *, void *, void *>(abi::kRuntimeExchangeStream);
  if (!init || !executable.cleanup || !executable.compute ||
      !executable.setOutputAllocator || !executable.exchangeStream)
    throw std::runtime_error(
        "the PyTorch artifact lacks a runtime entry point");

  if (const int status = init(&executable.state, &executable.files, nullptr))
    throw std::runtime_error("inference_init failed: " +
                             std::to_string(status));

  // Complete initialization on the state's stream before using a caller stream.
  void *ownedStream = executable.exchangeStream(executable.state, nullptr);
  executable.exchangeStream(executable.state, ownedStream);
  checkHip(hipStreamSynchronize(static_cast<hipStream_t>(ownedStream)),
           "complete PyTorch graph initialization");
  executable.files.release();
}

// Checks the input sizes the caller passes (all inputs' sizes, concatenated)
// against the compiled signature and returns the shape symbols' values:
// static sizes match, every size is positive, repeated symbols agree, sizes
// satisfy their expressions and symbols lie in their exported ranges.
std::vector<std::optional<int64_t>>
resolveSymbols(const hipep_pytorch_executable &executable,
               const int64_t *inputSizes) {
  std::vector<std::optional<int64_t>> values(executable.symbols.size());
  auto describeDim = [](size_t input, size_t dim) {
    return "input " + std::to_string(input) + " dimension " +
           std::to_string(dim);
  };
  struct Pending {
    size_t input, dim;
    int64_t size;
  };
  std::vector<Pending> pending;
  for (size_t input = 0; input < executable.inputs.size(); ++input) {
    const auto &desc = executable.inputs[input];
    for (size_t dim = 0; dim < desc.sizes.size(); ++dim, ++inputSizes) {
      const int64_t size = *inputSizes;
      if (size <= 0)
        throw std::invalid_argument(describeDim(input, dim) +
                                    " must be positive");
      if (desc.sizes[dim] >= 0) {
        if (size != desc.sizes[dim])
          throw std::invalid_argument(describeDim(input, dim) + " is " +
                                      std::to_string(size) +
                                      " but the graph was compiled for " +
                                      std::to_string(desc.sizes[dim]));
        continue;
      }
      if (executable.inputDims.empty() || !executable.inputDims[input][dim])
        continue;
      const DimExpr &expr = *executable.inputDims[input][dim];
      if (expr.terms.size() != 1 || expr.terms[0].second == 0) {
        pending.push_back({input, dim, size});
        continue;
      }
      const auto [symbol, coefficient] = expr.terms[0];
      const auto difference = llvm::checkedSub(size, expr.constant);
      // INT64_MIN / -1 does not fit either.
      if (!difference || (coefficient == -1 &&
                          *difference == (std::numeric_limits<int64_t>::min)()))
        throw std::invalid_argument(
            describeDim(input, dim) +
            " is outside what its shape expression can represent");
      const int64_t rest = *difference;
      if (rest % coefficient != 0)
        throw std::invalid_argument(
            describeDim(input, dim) + " is " + std::to_string(size) +
            ", which no value of shape symbol " +
            executable.symbols[symbol].name + " produces");
      const int64_t value = rest / coefficient;
      if (values[symbol] && *values[symbol] != value)
        throw std::invalid_argument(describeDim(input, dim) + " implies " +
                                    executable.symbols[symbol].name + " = " +
                                    std::to_string(value) +
                                    " but another input fixed it to " +
                                    std::to_string(*values[symbol]));
      values[symbol] = value;
    }
  }
  for (size_t symbol = 0; symbol < values.size(); ++symbol)
    if (values[symbol] && (*values[symbol] < executable.symbols[symbol].min ||
                           *values[symbol] > executable.symbols[symbol].max))
      throw std::invalid_argument(
          "shape symbol " + executable.symbols[symbol].name + " = " +
          std::to_string(*values[symbol]) + " is outside the compiled range [" +
          std::to_string(executable.symbols[symbol].min) + ", " +
          std::to_string(executable.symbols[symbol].max) + "]");
  for (const auto &check : pending) {
    const auto expected =
        executable.inputDims[check.input][check.dim]->evaluate(values);
    // A constraint that cannot be evaluated is not satisfied: the equal-size
    // proofs of the conversion rely on it.
    if (!expected)
      throw std::invalid_argument(
          describeDim(check.input, check.dim) +
          " is constrained by shape symbols that no input size determines");
    if (*expected != check.size)
      throw std::invalid_argument(describeDim(check.input, check.dim) + " is " +
                                  std::to_string(check.size) +
                                  " but the exported constraints require " +
                                  std::to_string(*expected));
  }
  return values;
}

void setContiguousStrides(TensorDesc &desc) {
  int64_t stride = 1;
  for (size_t dim = desc.sizes.size(); dim > 0; --dim) {
    desc.strides[dim - 1] = stride;
    stride *= desc.sizes[dim - 1];
  }
}

// Descriptors with concrete sizes for one run. inputSizes are all inputs'
// sizes concatenated, in input order.
void concreteDescriptors(const hipep_pytorch_executable &executable,
                         const int64_t *inputSizes,
                         std::vector<TensorDesc> &inputs,
                         std::vector<TensorDesc> &outputs) {
  const auto values = resolveSymbols(executable, inputSizes);
  inputs = executable.inputs;
  for (auto &desc : inputs) {
    std::copy(inputSizes, inputSizes + desc.sizes.size(), desc.sizes.begin());
    inputSizes += desc.sizes.size();
    if (!fitsInBytes(desc))
      throw std::invalid_argument(
          "a PyTorch input is too large for these input sizes");
    setContiguousStrides(desc);
  }
  outputs = executable.outputs;
  for (size_t index = 0; index < outputs.size(); ++index) {
    auto &desc = outputs[index];
    for (size_t dim = 0; dim < desc.sizes.size(); ++dim) {
      if (desc.sizes[dim] >= 0)
        continue;
      const auto size = executable.outputDims[index][dim]->evaluate(values);
      if (!size || *size <= 0)
        throw std::invalid_argument("output " + std::to_string(index) +
                                    " dimension " + std::to_string(dim) +
                                    " is not positive for these input sizes");
      desc.sizes[dim] = *size;
    }
    if (!fitsInBytes(desc))
      throw std::invalid_argument("output " + std::to_string(index) +
                                  " is too large for these input sizes");
    setContiguousStrides(desc);
  }
}

int32_t describeTensor(const std::vector<TensorDesc> *descs, uint32_t index,
                       hipep_pytorch_tensor_desc *out) {
  lastError.clear();
  if (!descs || !out || index >= descs->size()) {
    lastError = "valid executable, tensor index and descriptor are required";
    return HIPEP_PYTORCH_INVALID_ARGUMENT;
  }
  const auto &desc = (*descs)[index];
  *out = {static_cast<uint32_t>(desc.dtype),
          static_cast<uint32_t>(desc.sizes.size()), desc.sizes.data(),
          desc.strides.data()};
  return HIPEP_PYTORCH_OK;
}

} // namespace

namespace {

// Runs the graph on caller-owned buffers whose concrete descriptors are given.
void runBound(hipep_pytorch_executable *executable, void *const *inputs,
              const std::vector<TensorDesc> &inputDescs, void *const *outputs,
              const std::vector<TensorDesc> &outputDescs, void *stream) {
  const auto inputCount = static_cast<uint32_t>(inputDescs.size());
  const auto outputCount = static_cast<uint32_t>(outputDescs.size());
  const DeviceGuard guard(executable->device);
  const std::lock_guard<std::mutex> lock(executable->mutex);
  llvm::SmallVector<mlir_compilation::tensor_t> tensors;
  tensors.reserve(inputCount);
  for (uint32_t index = 0; index < inputCount; ++index) {
    if (!inputs[index])
      throw std::invalid_argument("null PyTorch input buffer");
    auto &desc = inputDescs[index];
    // The runtime only reads the sizes.
    tensors.push_back({inputs[index], const_cast<int64_t *>(desc.sizes.data()),
                       desc.sizes.size(), desc.elementSize,
                       mlir_compilation::TENSOR_MEMORY_GPU});
  }
  for (uint32_t index = 0; index < outputCount; ++index)
    if (!outputs[index])
      throw std::invalid_argument("null PyTorch output buffer");

  // Outputs may not overlap each other. An output that overlaps an input is
  // computed into a staging buffer and copied back, because the graph may
  // still read the input while it writes the result.
  std::vector<void *> boundOutputs(outputs, outputs + outputCount);
  std::vector<bool> staged(outputCount, false);
  for (uint32_t index = 0; index < outputCount; ++index) {
    const size_t bytes = tensorBytes(outputDescs[index]);
    for (uint32_t other = index + 1; other < outputCount; ++other)
      if (rangesOverlap(outputs[index], bytes, outputs[other],
                        tensorBytes(outputDescs[other])))
        throw std::invalid_argument("PyTorch output buffers overlap");
    for (uint32_t in = 0; in < inputCount; ++in)
      if (rangesOverlap(outputs[index], bytes, inputs[in],
                        tensorBytes(inputDescs[in]))) {
        staged[index] = true;
        break;
      }
  }
  executable->staging.resize(outputCount);
  for (uint32_t index = 0; index < outputCount; ++index) {
    if (!staged[index])
      continue;
    const size_t bytes = tensorBytes(outputDescs[index]);
    auto &buffer = executable->staging[index];
    if (buffer.second < bytes) {
      if (buffer.first)
        checkHip(hipFree(buffer.first), "release a staging buffer");
      buffer = {nullptr, 0};
      checkHip(hipMalloc(&buffer.first, bytes),
               "allocate an output staging buffer");
      buffer.second = bytes;
    }
    boundOutputs[index] = buffer.first;
  }

  // The runtime's state stream is non-null. Use HIP's explicit legacy-stream
  // handle for callers using the default stream.
  const auto hipStream =
      stream ? static_cast<hipStream_t>(stream) : hipStreamLegacy;
  void *threadStream = hipdnn_ep_get_current_stream();
  void *ownedStream = executable->exchangeStream(executable->state, hipStream);
  // A failed run may leave work in flight that reads the staging buffers or
  // writes caller outputs, so every exit drains the caller's stream.
  bool drained = false;
  llvm::scope_exit restore([&] {
    if (!drained)
      (void)hipStreamSynchronize(hipStream);
    executable->setOutputAllocator(executable->state, nullptr);
    executable->exchangeStream(executable->state, ownedStream);
    hipdnn_ep_set_current_stream(threadStream);
  });

  OutputBinding binding(boundOutputs.data(), outputDescs);
  const output_allocator_t allocator{&binding, &OutputBinding::allocate};
  executable->setOutputAllocator(executable->state, &allocator);
  mlir_compilation::span_t boundInputs{tensors.data(), tensors.size()};
  if (const int status = executable->compute(executable->state, &boundInputs))
    throw std::runtime_error("inference_compute failed: " +
                             std::to_string(status));
  if (!binding.error.empty())
    throw std::runtime_error(binding.error);
  // The runtime may enqueue work after its last synchronization, and the
  // header promises the caller's stream is complete on return.
  for (uint32_t index = 0; index < outputCount; ++index)
    if (staged[index])
      checkHip(hipMemcpyAsync(outputs[index], boundOutputs[index],
                              tensorBytes(outputDescs[index]),
                              hipMemcpyDeviceToDevice, hipStream),
               "copy a staged output back");
  checkHip(hipStreamSynchronize(hipStream), "synchronize the caller's stream");
  drained = true;
}

// ---- Paged attention -------------------------------------------------------

// The per-arch custom kernel library is a sibling of this library and is not
// linked in: the JIT loads it by path for the graphs, and so does this call.
// It is resolved the same way (LlvmIrJit's candidate list for the current
// device's architecture), once per architecture.
struct PagedAttentionKernels {
  size_t (*scratchBytes)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                         int64_t) = nullptr;
  int (*run)(void *, const hip_paged_attention_f16_desc *, void *, size_t,
             hip_paged_attention_runtime_info *,
             hip_paged_attention_runtime_info *, int32_t *, const void *,
             const void *) = nullptr;
};

const PagedAttentionKernels &pagedAttentionKernels() {
  int device = 0;
  checkHip(hipGetDevice(&device), "get the current HIP device");
  hipDeviceProp_t properties{};
  checkHip(hipGetDeviceProperties(&properties, device),
           "query the current HIP device");
  std::string arch = properties.gcnArchName;
  arch.resize(std::min(arch.find(':'), arch.size())); // drop ":sramecc+..."

  static std::mutex mutex;
  static std::map<std::string, PagedAttentionKernels> loaded;
  const std::lock_guard<std::mutex> lock(mutex);
  const auto found = loaded.find(arch);
  if (found != loaded.end())
    return found->second;

  std::string tried;
  for (const std::string &path :
       mlir_compilation::customop::customKernelLibraryCandidates(arch)) {
    std::string error;
    auto library =
        llvm::sys::DynamicLibrary::getPermanentLibrary(path.c_str(), &error);
    if (!library.isValid()) {
      tried += (tried.empty() ? "" : "; ") + path + " (" + error + ")";
      continue;
    }
    PagedAttentionKernels kernels;
    kernels.scratchBytes = reinterpret_cast<decltype(kernels.scratchBytes)>(
        library.getAddressOfSymbol("hip_paged_attention_scratch_bytes"));
    kernels.run = reinterpret_cast<decltype(kernels.run)>(
        library.getAddressOfSymbol("hip_paged_attention_f16_runtime"));
    if (!kernels.scratchBytes || !kernels.run) {
      tried += (tried.empty() ? "" : "; ") + path +
               " (no paged attention entry points)";
      continue;
    }
    return loaded.emplace(arch, kernels).first->second;
  }
  throw UnsupportedGraph("no custom kernel library with paged attention for " +
                         arch + " was found beside hipep_pytorch; tried " +
                         (tried.empty() ? "nothing" : tried));
}

// The part of the first version of the descriptor: later fields are read only
// when struct_size covers them.
constexpr size_t kPagedAttentionDescSize =
    offsetof(hipep_pytorch_paged_attention_desc, scale) + sizeof(float);

bool aligned(const void *pointer, uintptr_t alignment) {
  return reinterpret_cast<uintptr_t>(pointer) % alignment == 0;
}

// Host-side checks of everything the descriptor states. What lives in device
// memory (metadata values, block ids) is validated on the device instead.
void validatePagedAttention(const hipep_pytorch_paged_attention_desc *desc) {
  if (!desc)
    throw std::invalid_argument("a paged attention descriptor is required");
  if (desc->struct_size < kPagedAttentionDescSize)
    throw std::invalid_argument("paged attention descriptor struct_size " +
                                std::to_string(desc->struct_size) +
                                " is smaller than " +
                                std::to_string(kPagedAttentionDescSize));
  if (desc->dtype != HIPEP_PYTORCH_FLOAT16)
    throw UnsupportedGraph("paged attention supports only float16 tensors");
  struct Dimension {
    const char *name;
    int64_t value, minimum;
  };
  const int64_t maxDim = std::numeric_limits<int32_t>::max();
  const Dimension dimensions[] = {{"num_tokens", desc->num_tokens, 0},
                                  {"batch", desc->batch, 1},
                                  {"num_heads", desc->num_heads, 1},
                                  {"num_kv_heads", desc->num_kv_heads, 1},
                                  {"head_size", desc->head_size, 1},
                                  {"num_blocks", desc->num_blocks, 1},
                                  {"block_size", desc->block_size, 1},
                                  {"max_blocks", desc->max_blocks, 1}};
  for (const Dimension &dimension : dimensions)
    if (dimension.value < dimension.minimum || dimension.value > maxDim)
      throw std::invalid_argument(
          std::string("paged attention ") + dimension.name + " " +
          std::to_string(dimension.value) + " is outside [" +
          std::to_string(dimension.minimum) + ", " + std::to_string(maxDim) +
          "]");
  if (desc->num_heads % desc->num_kv_heads != 0)
    throw std::invalid_argument(
        "paged attention num_heads must be a multiple of num_kv_heads");
  // Zero selects 1/sqrt(head_size) in the kernel.
  if (!std::isfinite(desc->scale) || desc->scale < 0)
    throw std::invalid_argument(
        "paged attention scale must be finite and not negative");
  if (desc->num_tokens == 0)
    return;
  struct Operand {
    const char *name;
    const void *pointer;
    uintptr_t alignment;
  };
  const Operand operands[] = {{"query", desc->query, 16},
                              {"key", desc->key, 16},
                              {"value", desc->value, 16},
                              {"key_cache", desc->key_cache, 16},
                              {"value_cache", desc->value_cache, 16},
                              {"output", desc->output, 16},
                              {"query_start", desc->query_start, 4},
                              {"past_lengths", desc->past_lengths, 4},
                              {"block_table", desc->block_table, 4}};
  for (const Operand &operand : operands) {
    if (!operand.pointer)
      throw std::invalid_argument(std::string("paged attention ") +
                                  operand.name + " is null");
    if (!aligned(operand.pointer, operand.alignment))
      throw std::invalid_argument(
          std::string("paged attention ") + operand.name + " must be " +
          std::to_string(operand.alignment) + "-byte aligned");
  }
}

size_t
pagedAttentionWorkspaceSize(const hipep_pytorch_paged_attention_desc &desc) {
  if (desc.num_tokens == 0)
    return 0;
  const size_t bytes = pagedAttentionKernels().scratchBytes(
      desc.num_heads, desc.num_kv_heads, desc.num_tokens, desc.head_size,
      desc.batch, desc.block_size, desc.max_blocks);
  if (!bytes)
    throw UnsupportedGraph(
        "paged attention does not support this head count, head size or "
        "block size");
  return bytes;
}

} // namespace

extern "C" {

const char *hipep_pytorch_capabilities_json(void) {
  lastError.clear();
  try {
    static const std::string document =
        mlir::hip::pytorch::buildTorchCapabilityDocument();
    return document.c_str();
  } catch (const std::exception &error) {
    lastError = error.what();
    return nullptr;
  }
}

uint32_t hipep_pytorch_abi_version(void) { return HIPEP_PYTORCH_ABI_VERSION; }

} // extern "C"

// The helpers below throw. They must have C++ linkage: MSVC's /EHsc assumes a
// function with C linkage never throws, so an exception escaping one would
// terminate the process instead of reaching the catch blocks of the exported
// functions.
namespace {

// The compiler passes and the JIT code generation recurse once per link of a
// chain of dependent operations. A recurrent graph unrolled over its sequence
// length has thousands of links, which overflows the default stack of the
// calling thread (1 MiB on Windows), so compiling and loading run on a thread
// with room for them.
constexpr unsigned kCompileStackBytes = 64u << 20;

std::string packOptions(const mlir::hip::CompilationOptionsT &options) {
  flatbuffers::FlatBufferBuilder builder;
  builder.Finish(mlir::hip::CompilationOptions::Pack(builder, &options));
  return std::string(reinterpret_cast<const char *>(builder.GetBufferPointer()),
                     builder.GetSize());
}

// Only the settings a PyTorch compile can honor are accepted, so that no other
// one is ignored or yields an unusable executable.
mlir::hip::CompilationOptionsT parseOptions(const char *json) {
  mlir::hip::CompilationOptionsT result;
  if (!json || !*json)
    return result;
  auto parse = [](const char *text) {
    mlir::hip::CompilationOptionsT options;
    std::string error;
    if (!mlir::hip::fromJson(text, mlir::hip::k_compilation_options_schema(),
                             options, error))
      throw std::invalid_argument("invalid compile options: " + error);
    return options;
  };
  const auto requested = parse(json);
  result.opt_level = requested.opt_level;
  result.verbose = requested.verbose;

  // An unset field parses to its schema default, which can differ from the
  // struct's, so compare with a parsed empty object. Comparing serialized forms
  // also rejects settings added to the schema later.
  auto supported = parse("{}");
  supported.opt_level = requested.opt_level;
  supported.verbose = requested.verbose;
  if (packOptions(requested) != packOptions(supported))
    throw std::invalid_argument(
        "PyTorch compile options support only opt_level and verbose");
  if (result.opt_level < 0 || result.opt_level > 3)
    throw std::invalid_argument("opt_level must be between 0 and 3");
  return result;
}

void compileToBitcode(llvm::StringRef text,
                      const mlir::hip::CompilationOptionsT &options,
                      hipep_pytorch_executable &executable,
                      llvm::SmallVectorImpl<char> &bitcode) {
  hip::compiler::dispatchPluginRegistrationsOnce();
  mlir::MLIRContext context;
  hip::compiler::loadAllDialects(context);
  mlir::DialectRegistry torchRegistry;
  mlir::hip::pytorch::registerSourceDialects(torchRegistry);
  context.appendDialectRegistry(torchRegistry);
  mlir::registerLLVMDialectTranslation(context);

  std::string diagnostics;
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &diag) {
    llvm::raw_string_ostream stream(diagnostics);
    stream << diag << '\n';
    return mlir::success();
  });

  auto source = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!source)
    throw std::invalid_argument(
        diagnostics.empty() ? "could not parse the MLIR module" : diagnostics);

  prepareEntryPoint(*source, executable, diagnostics);
  llvm::raw_svector_ostream bitcodeOutput(bitcode);
  hip::compiler::CompilerDriver compiler;
  compiler.setFileSystem(&executable.files);
  std::string error;
  if (!compiler.compileHipModuleToBitcode(*source, bitcodeOutput, options,
                                          error))
    throw UnsupportedGraph(error + "\n" + diagnostics);
}

void runOnLargeStack(llvm::function_ref<void()> function) {
  std::exception_ptr failure;
  llvm::thread worker(std::optional<unsigned>(kCompileStackBytes), [&] {
    try {
      function();
    } catch (...) {
      failure = std::current_exception();
    }
  });
  worker.join();
  if (failure)
    std::rethrow_exception(failure);
}

} // namespace

extern "C" {

int32_t hipep_pytorch_compile_mlir(const char *data, size_t size,
                                   int32_t device, const char *options_json,
                                   hipep_pytorch_executable **out) {
  if (out)
    *out = nullptr;
  try {
    lastError.clear();
    if (!data || !size || !out || device < 0)
      throw std::invalid_argument(
          "MLIR text, device ordinal and output handle are required");
    const auto options = parseOptions(options_json);

    // Reject devices that do not exist or are unsupported before
    // requireHipDevice: a successful request commits the process-wide
    // selection, so failing afterwards would leave an unusable device locked
    // and make a later valid request conflict with it.
    int deviceCount = 0;
    if (hipGetDeviceCount(&deviceCount) != hipSuccess || device >= deviceCount)
      throw std::invalid_argument("HIP has no device " +
                                  std::to_string(device));
    if (device != 0)
      throw UnsupportedGraph("the HIP runtime supports device 0");

    // The JIT compiles for the process's selected device, so fix it to the
    // requested ordinal first; otherwise the code could target another GPU.
    int lockedDevice = -1;
    switch (static_cast<mlir_compilation::customop::HipDeviceRequest>(
        mlir_compilation::customop::requireHipDevice(device, &lockedDevice))) {
    case mlir_compilation::customop::HipDeviceRequest::Ok:
      break;
    case mlir_compilation::customop::HipDeviceRequest::Invalid:
      throw std::invalid_argument("HIP has no device " +
                                  std::to_string(device));
    case mlir_compilation::customop::HipDeviceRequest::Conflict:
      throw UnsupportedGraph("the process already uses HIP device " +
                             std::to_string(lockedDevice));
    }
    const DeviceGuard guard(device);
    auto executable = std::make_unique<hipep_pytorch_executable>(device);
    runOnLargeStack([&] {
      const DeviceGuard threadGuard(device);
      llvm::SmallVector<char, 0> bitcode;
      compileToBitcode(llvm::StringRef(data, size), options, *executable,
                       bitcode);
      loadExecutable(*executable,
                     llvm::StringRef(bitcode.data(), bitcode.size()));
    });
    *out = executable.release();
    return HIPEP_PYTORCH_OK;
  } catch (const UnsupportedGraph &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_UNSUPPORTED;
  } catch (const std::invalid_argument &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_INVALID_ARGUMENT;
  } catch (const std::exception &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_ERROR;
  }
}

uint32_t hipep_pytorch_input_count(const hipep_pytorch_executable *executable) {
  return executable ? static_cast<uint32_t>(executable->inputs.size()) : 0;
}

uint32_t
hipep_pytorch_output_count(const hipep_pytorch_executable *executable) {
  return executable ? static_cast<uint32_t>(executable->outputs.size()) : 0;
}

int32_t hipep_pytorch_get_input_desc(const hipep_pytorch_executable *executable,
                                     uint32_t index,
                                     hipep_pytorch_tensor_desc *out) {
  return describeTensor(executable ? &executable->inputs : nullptr, index, out);
}

int32_t
hipep_pytorch_get_output_desc(const hipep_pytorch_executable *executable,
                              uint32_t index, hipep_pytorch_tensor_desc *out) {
  return describeTensor(executable ? &executable->outputs : nullptr, index,
                        out);
}

int32_t hipep_pytorch_run_graph(hipep_pytorch_executable *executable,
                                void *const *inputs, uint32_t inputCount,
                                void *const *outputs, uint32_t outputCount,
                                void *stream) {
  try {
    lastError.clear();
    if (!executable || !outputs || (inputCount != 0 && !inputs) ||
        inputCount != executable->inputs.size() ||
        outputCount != executable->outputs.size())
      throw std::invalid_argument(
          "executable and matching device buffers are required");
    if (executable->dynamic)
      throw std::invalid_argument(
          "this graph has dynamic sizes: use hipep_pytorch_run_graph_shaped");
    runBound(executable, inputs, executable->inputs, outputs,
             executable->outputs, stream);
    return HIPEP_PYTORCH_OK;
  } catch (const std::invalid_argument &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_INVALID_ARGUMENT;
  } catch (const std::exception &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_ERROR;
  }
}

uint32_t hipep_pytorch_is_dynamic(const hipep_pytorch_executable *executable) {
  return executable && executable->dynamic ? 1 : 0;
}

uint32_t
hipep_pytorch_symbol_count(const hipep_pytorch_executable *executable) {
  return executable ? static_cast<uint32_t>(executable->symbols.size()) : 0;
}

int32_t hipep_pytorch_get_symbol(const hipep_pytorch_executable *executable,
                                 uint32_t index, const char **name,
                                 int64_t *min, int64_t *max) {
  lastError.clear();
  if (!executable || index >= executable->symbols.size() || !name || !min ||
      !max) {
    lastError = "valid executable, symbol index and output pointers are "
                "required";
    return HIPEP_PYTORCH_INVALID_ARGUMENT;
  }
  const auto &symbol = executable->symbols[index];
  *name = symbol.name.c_str();
  *min = symbol.min;
  *max = symbol.max;
  return HIPEP_PYTORCH_OK;
}

int32_t hipep_pytorch_output_shapes(const hipep_pytorch_executable *executable,
                                    const int64_t *inputSizes,
                                    size_t inputSizeCount, int64_t *outputSizes,
                                    size_t outputSizeCount) {
  try {
    lastError.clear();
    if (!executable)
      throw std::invalid_argument("a valid executable is required");
    size_t inputTotal = 0, outputTotal = 0;
    for (const auto &desc : executable->inputs)
      inputTotal += desc.sizes.size();
    for (const auto &desc : executable->outputs)
      outputTotal += desc.sizes.size();
    if ((inputTotal != 0 && !inputSizes) || inputSizeCount != inputTotal ||
        (outputTotal != 0 && !outputSizes) || outputSizeCount != outputTotal)
      throw std::invalid_argument(
          "the size arrays must hold exactly the concatenated input and "
          "output sizes");
    std::vector<TensorDesc> inputs, outputs;
    concreteDescriptors(*executable, inputSizes, inputs, outputs);
    for (const auto &desc : outputs)
      outputSizes =
          std::copy(desc.sizes.begin(), desc.sizes.end(), outputSizes);
    return HIPEP_PYTORCH_OK;
  } catch (const std::invalid_argument &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_INVALID_ARGUMENT;
  } catch (const std::exception &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_ERROR;
  }
}

int32_t hipep_pytorch_run_graph_shaped(hipep_pytorch_executable *executable,
                                       void *const *inputs, uint32_t inputCount,
                                       const int64_t *inputSizes,
                                       size_t inputSizeCount,
                                       void *const *outputs,
                                       uint32_t outputCount, void *stream) {
  try {
    lastError.clear();
    if (!executable || !outputs || (inputCount != 0 && !inputs) ||
        inputCount != executable->inputs.size() ||
        outputCount != executable->outputs.size())
      throw std::invalid_argument(
          "executable and matching device buffers are required");
    size_t inputTotal = 0;
    for (const auto &desc : executable->inputs)
      inputTotal += desc.sizes.size();
    if ((inputTotal != 0 && !inputSizes) || inputSizeCount != inputTotal)
      throw std::invalid_argument(
          "the input sizes must hold exactly the concatenated input sizes");
    std::vector<TensorDesc> inputDescs, outputDescs;
    concreteDescriptors(*executable, inputSizes, inputDescs, outputDescs);
    runBound(executable, inputs, inputDescs, outputs, outputDescs, stream);
    return HIPEP_PYTORCH_OK;
  } catch (const std::invalid_argument &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_INVALID_ARGUMENT;
  } catch (const std::exception &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_ERROR;
  }
}

int32_t hipep_pytorch_paged_attention_workspace_size(
    const hipep_pytorch_paged_attention_desc *desc, size_t *bytes) {
  try {
    lastError.clear();
    if (!bytes)
      throw std::invalid_argument("an output pointer is required");
    *bytes = 0;
    validatePagedAttention(desc);
    *bytes = pagedAttentionWorkspaceSize(*desc);
    return HIPEP_PYTORCH_OK;
  } catch (const UnsupportedGraph &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_UNSUPPORTED;
  } catch (const std::invalid_argument &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_INVALID_ARGUMENT;
  } catch (const std::exception &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_ERROR;
  }
}

int32_t
hipep_pytorch_paged_attention(const hipep_pytorch_paged_attention_desc *desc,
                              void *workspace, size_t workspaceBytes,
                              int32_t *deviceStatus, void *stream) {
  try {
    lastError.clear();
    validatePagedAttention(desc);
    if (desc->num_tokens == 0)
      return HIPEP_PYTORCH_OK;
    if (!deviceStatus || !aligned(deviceStatus, alignof(int32_t)))
      throw std::invalid_argument("an aligned device status word is required");
    const size_t required = pagedAttentionWorkspaceSize(*desc);
    if (!workspace || !aligned(workspace, 256))
      throw std::invalid_argument(
          "the workspace must be a 256-byte aligned device allocation");
    if (workspaceBytes < required)
      throw std::invalid_argument(
          "the workspace holds " + std::to_string(workspaceBytes) +
          " bytes but paged attention needs " + std::to_string(required));

    // The caches are updated in place: the source of each cache is the cache
    // itself, so the kernel copies nothing. The sticky status word is the
    // caller's, and a null host/device info pair selects the kernel's own
    // readback of the launch summary.
    hip_paged_attention_f16_desc kernel{};
    kernel.q = desc->query;
    kernel.k_new = desc->key;
    kernel.v_new = desc->value;
    kernel.k_pool = desc->key_cache;
    kernel.v_pool = desc->value_cache;
    kernel.o = desc->output;
    kernel.cum = desc->query_start;
    kernel.past_seqlens = desc->past_lengths;
    kernel.block_table = desc->block_table;
    kernel.batch = static_cast<int32_t>(desc->batch);
    kernel.tokens = static_cast<int32_t>(desc->num_tokens);
    kernel.num_heads = static_cast<int32_t>(desc->num_heads);
    kernel.kv_num_heads = static_cast<int32_t>(desc->num_kv_heads);
    kernel.head_dim = static_cast<int32_t>(desc->head_size);
    kernel.num_pages = static_cast<int32_t>(desc->num_blocks);
    kernel.page_size = static_cast<int32_t>(desc->block_size);
    kernel.table_columns = static_cast<int32_t>(desc->max_blocks);
    kernel.local_window_size = -1;
    kernel.scale = desc->scale;
    const int code = pagedAttentionKernels().run(
        stream, &kernel, workspace, workspaceBytes, nullptr, nullptr,
        deviceStatus, desc->key_cache, desc->value_cache);
    if (code == 0)
      return HIPEP_PYTORCH_OK;
    const std::string detail =
        "paged attention failed with kernel status " + std::to_string(code);
    switch (code) {
    case HIP_PAGED_ATTENTION_UNSUPPORTED:
      throw UnsupportedGraph(detail + " (unsupported geometry or options)");
    case HIP_PAGED_ATTENTION_INVALID_ARGUMENT:
    case HIP_PAGED_ATTENTION_WORKSPACE_TOO_SMALL:
      throw std::invalid_argument(detail +
                                  " (rejected the descriptor or buffers)");
    default:
      // Includes a positive code: the first launch of a geometry reads the
      // device validation back and reports a metadata error immediately.
      throw std::runtime_error(
          detail + (code > 0 ? " (device validation of the metadata failed)"
                             : " (HIP error)"));
    }
  } catch (const UnsupportedGraph &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_UNSUPPORTED;
  } catch (const std::invalid_argument &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_INVALID_ARGUMENT;
  } catch (const std::exception &error) {
    lastError = error.what();
    return HIPEP_PYTORCH_ERROR;
  }
}

void hipep_pytorch_release_graph(hipep_pytorch_executable *executable) {
  if (!executable)
    return;
  try {
    const DeviceGuard guard(executable->device);
    delete executable;
  } catch (const std::exception &error) {
    lastError = error.what();
    delete executable;
  }
}

const char *hipep_pytorch_last_error(void) { return lastError.c_str(); }

} // extern "C"
