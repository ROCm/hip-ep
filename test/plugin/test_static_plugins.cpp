/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Static compiler-plugin unit test.
//
// Runs the static registrar (dispatchPluginRegistrationsOnce,
// StaticPlugins.cpp) and checks the recorded registry state. CMake sets
// HIP_EP_EXPECT_SAMPLE:
//   * 1 (sample selected): the registry records the sample's slot request,
//     library + search path, bitcode buffer (empty => degraded no-clang build,
//     skipped), and dialect registration (loaded here via loadAllDialects).
//   * 0 (no plugins): dispatch is a clean no-op; the registry stays empty.
// Either way dispatch must be safe + idempotent. Plain main() (no GTest).

#include "hip/Compiler/PluginRegistry.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/InitAllPasses.h"

#include "morphizen-foundation/file_io.hpp"

#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

// A source plugin may include the old fragment once per selected pass.
namespace legacy_pass_includes {
#define GEN_PASS_DECL_INFERSHAPESPASS
#include "hip/Dialect/Transforms/Passes.h.inc"
#define GEN_PASS_DECL_LOWERALLOCSPASS
#include "hip/Dialect/Transforms/Passes.h.inc"
static_assert(std::is_same_v<decltype(&createInferShapesPass),
                             decltype(&mlir::hip::createInferShapesPass)>);
static_assert(std::is_same_v<decltype(&createLowerAllocsPass),
                             decltype(&mlir::hip::createLowerAllocsPass)>);
} // namespace legacy_pass_includes

#ifndef HIP_EP_EXPECT_SAMPLE
#define HIP_EP_EXPECT_SAMPLE 0
#endif

extern "C" void
hipEpRegisterPlugin_sample(hip::compiler::HipEpPluginRegistry &registry);

namespace {

int g_failures = 0;

void check(bool cond, llvm::StringRef what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
  } else {
    llvm::errs() << "[FAIL] " << what << "\n";
    ++g_failures;
  }
}

template <typename Range>
bool contains(const Range &range, llvm::StringRef needle) {
  for (const auto &e : range)
    if (llvm::StringRef(e) == needle)
      return true;
  return false;
}

class CapturingFileSystem : public morphizen::FileSystem {
public:
  class Writer : public morphizen::FileWriter {
  public:
    explicit Writer(std::vector<char> &data) : data(data) {}
    std::size_t fwrite(const void *source, std::size_t size) const override {
      const char *bytes = static_cast<const char *>(source);
      data.insert(data.end(), bytes, bytes + size);
      return size;
    }

  private:
    std::vector<char> &data;
  };

  morphizen::FileReader *create_reader(const char *) override {
    return nullptr;
  }
  morphizen::FileWriter *create_writer(const char *path) override {
    return new Writer(files[path]);
  }
  void destroy_reader(morphizen::FileReader *reader) override { delete reader; }
  void destroy_writer(morphizen::FileWriter *writer) override { delete writer; }

  std::map<std::string, std::vector<char>> files;
};

mlir::OwningOpRef<mlir::ModuleOp>
runOnnxToHipPipeline(mlir::MLIRContext &context, llvm::StringRef text,
                     CapturingFileSystem &fs, bool &ok) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module) {
    ok = false;
    return module;
  }
  mlir::PassManager manager(&context);
  mlir::hip::OnnxToHipPipelineOptions options;
  options.externalizeMinNumElements = 1;
  mlir::hip::buildOnnxToHipPipeline(manager, options, &fs);
  ok = mlir::succeeded(manager.run(*module));
  return module;
}

mlir::OwningOpRef<mlir::ModuleOp>
runMemoryExternalizer(mlir::MLIRContext &context, llvm::StringRef text,
                      CapturingFileSystem &fs, int64_t minElements,
                      bool skipData, bool &ok) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module) {
    ok = false;
    return module;
  }
  mlir::PassManager manager(&context);
  manager.addPass(
      mlir::hip::createExternalizeConstantsPass(&fs, minElements, skipData));
  ok = mlir::succeeded(manager.run(*module));
  return module;
}

std::string memorySourceModule(uintptr_t address) {
  return "module {\n"
         "  func.func @memory_source() -> tensor<4xui8> {\n"
         "    %0 = hip.constant {memory_address = " +
         std::to_string(address) +
         " : i64, size = 4 : i64} : tensor<4xui8>\n"
         "    return %0 : tensor<4xui8>\n"
         "  }\n"
         "}\n";
}

mlir::OwningOpRef<mlir::ModuleOp>
runIfResultDimResolver(mlir::MLIRContext &context, llvm::StringRef text,
                       bool allowMemorySources, bool &ok) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module) {
    ok = false;
    return module;
  }
  mlir::PassManager manager(&context);
  manager.addPass(allowMemorySources
                      ? mlir::hip::createResolveIfResultDimsPass(
                            /*allowMemorySources=*/true)
                      : mlir::hip::createResolveIfResultDimsPass());
  ok = mlir::succeeded(manager.run(*module));
  return module;
}

// A dynamic If output whose then-branch Reshape target is a memory-backed
// i64 shape tensor, as the ORT importer emits for larger outer initializers.
std::string memoryShapeModule(uintptr_t address) {
  return "module {\n"
         "  func.func @memory_shape(%ctx: !hip.context, %c: i1,\n"
         "                          %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> "
         "{\n"
         "    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)\n"
         "        then @shape_then else @shape_else\n"
         "        {result_index = 0 : i32, dim = 0 : i64}\n"
         "    %init = tensor.empty(%d0) : tensor<?x8x64xf32>\n"
         "    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)\n"
         "        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)\n"
         "        then @shape_then else @shape_else {num_outputs = 1 : i32}\n"
         "    return %r : tensor<?x8x64xf32>\n"
         "  }\n"
         "  func.func private @shape_then(%ctx: !hip.context,\n"
         "                                %x: tensor<?x?xf32>)\n"
         "      -> tensor<?x8x64xf32> {\n"
         "    %shape = hip.constant {memory_address = " +
         std::to_string(address) +
         " : i64, size = 24 : i64} : tensor<3xi64>\n"
         "    %y = tensor.reshape %x(%shape)\n"
         "        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>\n"
         "    return %y : tensor<?x8x64xf32>\n"
         "  }\n"
         "  func.func private @shape_else(%ctx: !hip.context,\n"
         "                                %x: tensor<?x?xf32>)\n"
         "      -> tensor<?x8x64xf32> {\n"
         "    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>\n"
         "    %y = tensor.reshape %x(%shape)\n"
         "        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>\n"
         "    return %y : tensor<?x8x64xf32>\n"
         "  }\n"
         "}\n";
}

} // namespace

int main() {
  using namespace hip::compiler;

  // Dispatch must be safe to call and idempotent (call twice).
  dispatchPluginRegistrationsOnce();
  dispatchPluginRegistrationsOnce();
  check(true, "dispatchPluginRegistrationsOnce() ran without crashing");

  auto slotPasses = pluginPassesForSlot(PipelineSlot::AfterConvertOnnxToHip);
  auto lateSlotPasses = pluginPassesForSlot(PipelineSlot::BeforeBufferization);
  auto libs = pluginLibraries();
  auto libPaths = pluginLibraryPaths();
  auto bitcode = pluginBitcodeBuffers();
  auto dialectRegs = pluginDialectRegistrations();

#if HIP_EP_EXPECT_SAMPLE
  llvm::outs() << "Mode: sample plugin EXPECTED (statically linked)\n";

  check(contains(slotPasses, "func.func(hip-ep-sample-print-functions)"),
        "AfterConvertOnnxToHip slot records the sample pass request");
  check(contains(lateSlotPasses, "func.func(hip-ep-sample-emit-late-constant)"),
        "BeforeBufferization slot records the late-carrier fixture");
  check(contains(libs, "hip_ep_sample_lib"),
        "pluginLibraries() records 'hip_ep_sample_lib'");
  check(!libPaths.empty(), "pluginLibraryPaths() records a search path");

  // Bitcode is present only when the build had clang to compile it; an empty
  // set is the documented degraded-build case, not a failure.
  if (bitcode.empty()) {
    llvm::outs() << "[SKIP] no plugin bitcode (degraded build without clang)\n";
  } else {
    check(bitcode.size() == 1, "exactly one plugin bitcode buffer recorded");
    const auto &buf = bitcode.front();
    const auto *bytes = static_cast<const unsigned char *>(buf.data);
    bool magicOk = buf.sizeBytes >= 4 && bytes[0] == 'B' && bytes[1] == 'C' &&
                   bytes[2] == 0xC0 && bytes[3] == 0xDE;
    check(magicOk, "plugin bitcode carries the LLVM bitcode magic");
  }

  // Dialect-registration path. The sample plugin contributes a minimal vendor
  // dialect (hip_ep_sample) with a ConvertToLLVMPatternInterface. This is the
  // only in-tree coverage of loadAllDialects()'s plugin loop and the
  // convert-hip-to-llvm hasPromisedInterface guard, so exercise both here.
  check(!dialectRegs.empty(),
        "pluginDialectRegistrations() records the sample dialect callback");

  mlir::MLIRContext context;
  hip::compiler::loadAllDialects(context);
  mlir::Dialect *sampleDialect = context.getLoadedDialect("hip_ep_sample");
  check(sampleDialect != nullptr,
        "loadAllDialects() loaded the plugin's hip_ep_sample dialect");
  if (sampleDialect) {
    // Mirror the convert-hip-to-llvm guard: a genuinely-registered interface
    // (attached via DialectExtension, not just promised) has
    // hasPromisedInterface() false AND dyn_casts, so its patterns are used.
    bool onlyPromised = sampleDialect->hasPromisedInterface(
        sampleDialect->getTypeID(),
        mlir::ConvertToLLVMPatternInterface::getInterfaceID());
    check(!onlyPromised,
          "hip_ep_sample's ConvertToLLVM interface is registered, not just "
          "promised (hasPromisedInterface == false)");
    check(mlir::dyn_cast<mlir::ConvertToLLVMPatternInterface>(sampleDialect) !=
              nullptr,
          "hip_ep_sample implements ConvertToLLVMPatternInterface "
          "(convert-hip-to-llvm guard admits it)");
  }
#else
  llvm::outs() << "Mode: NO plugins selected (dispatch must be a no-op)\n";

  check(slotPasses.empty(), "no plugin slot requests recorded");
  check(lateSlotPasses.empty(), "no late plugin slot requests recorded");
  check(libs.empty(), "no plugin libraries recorded");
  check(libPaths.empty(), "no plugin library paths recorded");
  check(bitcode.empty(), "no plugin bitcode recorded");
  check(dialectRegs.empty(), "no plugin dialect registrations recorded");

  // The authoritative default build deliberately selects no production
  // plugins, but still links the real sample archive into this focused test.
  // Register it explicitly and exercise the actual pipeline slots so carrier
  // production/consumption and the late-carrier diagnostic run in default CI.
  hipEpRegisterPlugin_sample(getProcessPluginRegistry());
  check(contains(pluginPassesForSlot(PipelineSlot::AfterConvertOnnxToHip),
                 "func.func(hip-ep-sample-print-functions)"),
        "focused sample registration records AfterConvertOnnxToHip");
  check(contains(pluginPassesForSlot(PipelineSlot::BeforeBufferization),
                 "func.func(hip-ep-sample-emit-late-constant)"),
        "focused sample registration records BeforeBufferization");

  mlir::MLIRContext context;
  context.allowUnregisteredDialects();
  hip::compiler::loadAllDialects(context);

  CapturingFileSystem carrierFs;
  bool carrierOk = false;
  auto carrierModule = runOnnxToHipPipeline(context,
                                            R"mlir(
        module {
          func.func @main_graph(
              %input: tensor<2xf32> {onnx.name = "input"})
              -> tensor<2xf32> attributes {hip_ep_sample.emit_constant} {
            "onnx.Return"(%input) : (tensor<2xf32>) -> ()
          }
        }
      )mlir",
                                            carrierFs, carrierOk);
  check(carrierOk && carrierModule,
        "AfterConvert sample carrier pipeline succeeds");
  if (carrierOk && carrierModule) {
    auto sizes =
        (*carrierModule)
            ->getAttrOfType<mlir::DenseI64ArrayAttr>("hipdnn.constant_sizes");
    auto offsets =
        (*carrierModule)
            ->getAttrOfType<mlir::DenseI64ArrayAttr>("hipdnn.constant_offsets");
    size_t carriers = 0;
    carrierModule->walk([&](mlir::hip::ConstantOp) { ++carriers; });
    const std::array<float, 2> expectedWeight = {101.0f, 102.0f};
    std::vector<char> expectedCarrierBytes(sizeof(expectedWeight));
    std::memcpy(expectedCarrierBytes.data(), expectedWeight.data(),
                sizeof(expectedWeight));
    check(sizes && sizes.asArrayRef().size() == 1 &&
              sizes.asArrayRef()[0] ==
                  static_cast<int64_t>(sizeof(expectedWeight)) &&
              offsets && offsets.asArrayRef().size() == 1 &&
              offsets.asArrayRef()[0] == 0 &&
              carrierFs.files["model.constants.bin"] == expectedCarrierBytes &&
              carriers == 0,
          "AfterConvert sample carrier is externalized with exact artifact");
  }

  bool sawLateCarrierDiagnostic = false;
  mlir::ScopedDiagnosticHandler diagnosticHandler(
      &context, [&](mlir::Diagnostic &diagnostic) {
        std::string text;
        llvm::raw_string_ostream stream(text);
        diagnostic.print(stream);
        sawLateCarrierDiagnostic |= llvm::StringRef(text).contains(
            "hip.constant survived past hip-externalize-constants");
        return mlir::success();
      });
  CapturingFileSystem lateFs;
  bool lateOk = true;
  runOnnxToHipPipeline(context,
                       R"mlir(
        module {
          func.func @main_graph(
              %input: tensor<2xf32> {onnx.name = "input"})
              -> tensor<2xf32>
              attributes {hip_ep_sample.emit_late_constant} {
            "onnx.Return"(%input) : (tensor<2xf32>) -> ()
          }
        }
      )mlir",
                       lateFs, lateOk);
  check(!lateOk && sawLateCarrierDiagnostic,
        "BeforeBufferization sample carrier is diagnosed");
#endif

  // Memory-address carriers are an in-process production contract: the pass
  // receives an injected FileSystem while the referenced ORT storage is live.
  // Exercise all three consumers with a tiny buffer so this test detects an
  // accidental eager copy, source-kind mismatch, or partial-blob offset bug.
  std::array<char, 4> hostBytes = {11, 22, 33, 44};
  std::string memoryIr =
      memorySourceModule(reinterpret_cast<uintptr_t>(hostBytes.data()));
  const std::vector<char> expectedBytes(hostBytes.begin(), hostBytes.end());

  CapturingFileSystem fullMemoryFs;
  bool fullMemoryOk = false;
  auto fullMemoryModule =
      runMemoryExternalizer(context, memoryIr, fullMemoryFs, /*minElements=*/1,
                            /*skipData=*/false, fullMemoryOk);
  check(fullMemoryOk && fullMemoryModule &&
            fullMemoryFs.files["model.constants.bin"] == expectedBytes,
        "memory source writes exact full-artifact bytes");

  CapturingFileSystem streamingMemoryFs;
  bool streamingMemoryOk = false;
  auto streamingMemoryModule = runMemoryExternalizer(
      context, memoryIr, streamingMemoryFs, /*minElements=*/1,
      /*skipData=*/true, streamingMemoryOk);
  auto sourceKinds = streamingMemoryModule
                         ? (*streamingMemoryModule)
                               ->getAttrOfType<mlir::DenseI32ArrayAttr>(
                                   "hipdnn.constant_source_kinds")
                         : nullptr;
  auto memoryOffsets = streamingMemoryModule
                           ? (*streamingMemoryModule)
                                 ->getAttrOfType<mlir::DenseI64ArrayAttr>(
                                     "hipdnn.constant_mem_offsets")
                           : nullptr;
  check(streamingMemoryOk && streamingMemoryModule && sourceKinds &&
            sourceKinds.asArrayRef().size() == 1 &&
            sourceKinds.asArrayRef()[0] ==
                static_cast<int32_t>(
                    mlir::hip::ConstantMetadataSourceKind::Memory) &&
            memoryOffsets && memoryOffsets.asArrayRef().size() == 1 &&
            memoryOffsets.asArrayRef()[0] == 0 &&
            streamingMemoryFs.files["model.constants.bin"] == expectedBytes,
        "memory source writes exact streaming metadata and partial blob");

  CapturingFileSystem inlineMemoryFs;
  bool inlineMemoryOk = false;
  auto inlineMemoryModule = runMemoryExternalizer(
      context, memoryIr, inlineMemoryFs, /*minElements=*/0,
      /*skipData=*/false, inlineMemoryOk);
  std::vector<char> materializedBytes;
  if (inlineMemoryModule)
    inlineMemoryModule->walk([&](mlir::arith::ConstantOp op) {
      if (auto value = mlir::dyn_cast<mlir::DenseElementsAttr>(op.getValue())) {
        auto raw = value.getRawData();
        materializedBytes.assign(raw.begin(), raw.end());
      }
    });
  if (inlineMemoryModule && materializedBytes.empty())
    inlineMemoryModule->walk([&](mlir::memref::GlobalOp op) {
      if (auto value = mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
              op.getInitialValueAttr())) {
        auto raw = value.getRawData();
        materializedBytes.assign(raw.begin(), raw.end());
      }
    });
  check(inlineMemoryOk && inlineMemoryModule &&
            materializedBytes == expectedBytes && inlineMemoryFs.files.empty(),
        "memory source materializes exact inline bytes");

  // hip-resolve-if-result-dims reads a memory-backed shape carrier only when
  // the in-process pipeline vouches for the storage; the textual pass, which
  // cannot, still rejects it.
  const std::array<int64_t, 3> shapeValues = {6, 8, 64};
  std::string memoryShapeIr =
      memoryShapeModule(reinterpret_cast<uintptr_t>(shapeValues.data()));
  bool trustedShapeOk = false;
  auto trustedShapeModule = runIfResultDimResolver(
      context, memoryShapeIr, /*allowMemorySources=*/true, trustedShapeOk);
  size_t remainingResultDims = 0;
  bool sawThenSize = false;
  if (trustedShapeModule) {
    trustedShapeModule->walk(
        [&](mlir::hip::IfResultDimOp) { ++remainingResultDims; });
    trustedShapeModule->walk([&](mlir::arith::ConstantIndexOp op) {
      sawThenSize |= op.value() == 6;
    });
  }
  check(trustedShapeOk && trustedShapeModule && remainingResultDims == 0 &&
            sawThenSize,
        "trusted resolver sizes an If output from a memory shape carrier");

  {
    bool sawUnsizedDiagnostic = false;
    mlir::ScopedDiagnosticHandler shapeHandler(
        &context, [&](mlir::Diagnostic &diagnostic) {
          std::string text;
          llvm::raw_string_ostream stream(text);
          diagnostic.print(stream);
          sawUnsizedDiagnostic |=
              llvm::StringRef(text).contains("is not host shape arithmetic");
          return mlir::success();
        });
    bool untrustedShapeOk = true;
    runIfResultDimResolver(context, memoryShapeIr,
                           /*allowMemorySources=*/false, untrustedShapeOk);
    check(!untrustedShapeOk && sawUnsizedDiagnostic,
          "textual resolver rejects a memory shape carrier");
  }

  if (g_failures == 0) {
    llvm::outs() << "\nAll checks passed.\n";
    return 0;
  }
  llvm::errs() << "\n" << g_failures << " check(s) failed.\n";
  return 1;
}
