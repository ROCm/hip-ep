/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// HIP host headers must precede LLVM headers on MSVC.
#include <hip/hip_runtime_api.h>

#include "Conversion/TorchToHip/Passes.h"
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
#include "hipdnn_ep_runtime.h"
#include "morphizen-foundation/file_io.hpp"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/thread.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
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

struct TensorDesc {
  hipep_pytorch_dtype dtype;
  size_t elementSize;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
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
  if (!tensor || tensor.getEncoding() || !tensor.hasStaticShape())
    throw UnsupportedGraph(
        "expected static, contiguous PyTorch graph arguments and results");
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
    if (extent <= 0 || extent > maxElements / stride)
      throw UnsupportedGraph("empty or oversized PyTorch graph tensor");
    desc.strides[dim - 1] = stride;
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
    shapes.push_back(builder.getDenseI64ArrayAttr(desc.sizes));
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

size_t tensorBytes(const TensorDesc &desc) {
  size_t bytes = desc.elementSize;
  for (const int64_t extent : desc.sizes)
    bytes *= static_cast<size_t>(extent);
  return bytes;
}

bool rangesOverlap(const void *a, size_t aBytes, const void *b, size_t bBytes) {
  const auto x = reinterpret_cast<uintptr_t>(a);
  const auto y = reinterpret_cast<uintptr_t>(b);
  return x < y + bBytes && y < x + aBytes;
}

struct OutputBinding {
  void *const *data;
  const std::vector<TensorDesc> &descriptors;

  static void *allocate(void *self, int64_t index, const int64_t *shape,
                        int64_t rank, int64_t elementSize) {
    const auto &binding = *static_cast<OutputBinding *>(self);
    if (index < 0 || static_cast<size_t>(index) >= binding.descriptors.size())
      return nullptr;
    const auto &desc = binding.descriptors[index];
    if (rank != static_cast<int64_t>(desc.sizes.size()) ||
        elementSize != static_cast<int64_t>(desc.elementSize) ||
        (rank != 0 &&
         (!shape || !std::equal(desc.sizes.begin(), desc.sizes.end(), shape))))
      return nullptr;
    return binding.data[index];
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

void prepareEntryPoint(mlir::ModuleOp module,
                       hipep_pytorch_executable &executable,
                       std::string &diagnostics) {
  auto entry = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (entry && module.lookupSymbol("main_graph"))
    throw UnsupportedGraph(
        "the module defines both main (Torch) and main_graph (HIP) entries");
  if (entry) {
    auto ctxType = mlir::hip::ContextType::get(module.getContext());
    if (mlir::failed(entry.insertArgument(0, ctxType, {}, entry.getLoc())))
      throw UnsupportedGraph("could not add the HIP context argument");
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

    const DeviceGuard guard(executable->device);
    const std::lock_guard<std::mutex> lock(executable->mutex);
    llvm::SmallVector<mlir_compilation::tensor_t> tensors;
    tensors.reserve(inputCount);
    for (uint32_t index = 0; index < inputCount; ++index) {
      if (!inputs[index])
        throw std::invalid_argument("null PyTorch input buffer");
      auto &desc = executable->inputs[index];
      tensors.push_back({inputs[index], desc.sizes.data(), desc.sizes.size(),
                         desc.elementSize,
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
      const size_t bytes = tensorBytes(executable->outputs[index]);
      for (uint32_t other = index + 1; other < outputCount; ++other)
        if (rangesOverlap(outputs[index], bytes, outputs[other],
                          tensorBytes(executable->outputs[other])))
          throw std::invalid_argument("PyTorch output buffers overlap");
      for (uint32_t in = 0; in < inputCount; ++in)
        if (rangesOverlap(outputs[index], bytes, inputs[in],
                          tensorBytes(executable->inputs[in]))) {
          staged[index] = true;
          break;
        }
    }
    executable->staging.resize(outputCount);
    for (uint32_t index = 0; index < outputCount; ++index) {
      if (!staged[index])
        continue;
      const size_t bytes = tensorBytes(executable->outputs[index]);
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
    void *ownedStream =
        executable->exchangeStream(executable->state, hipStream);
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

    OutputBinding binding{boundOutputs.data(), executable->outputs};
    const output_allocator_t allocator{&binding, &OutputBinding::allocate};
    executable->setOutputAllocator(executable->state, &allocator);
    mlir_compilation::span_t boundInputs{tensors.data(), tensors.size()};
    if (const int status = executable->compute(executable->state, &boundInputs))
      throw std::runtime_error("inference_compute failed: " +
                               std::to_string(status));
    // The runtime may enqueue work after its last synchronization, and the
    // header promises the caller's stream is complete on return.
    for (uint32_t index = 0; index < outputCount; ++index)
      if (staged[index])
        checkHip(hipMemcpyAsync(outputs[index], boundOutputs[index],
                                tensorBytes(executable->outputs[index]),
                                hipMemcpyDeviceToDevice, hipStream),
                 "copy a staged output back");
    checkHip(hipStreamSynchronize(hipStream),
             "synchronize the caller's stream");
    drained = true;
    return HIPEP_PYTORCH_OK;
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
