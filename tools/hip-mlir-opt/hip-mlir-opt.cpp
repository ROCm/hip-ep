/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "CrashHandler.h"
#include "hip/Compiler/OpReport.h"
#include "hip/Compiler/PluginRegistry.h"
#include "hip/Dialect/Hip/IR/HipBufferize.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#ifdef HIPDNN_EP_BUILD_GGML
#include "hip/Dialect/Ggml/IR/GgmlDialect.h"
#endif
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferDeallocationOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/AllocationOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/PDLInterp/IR/PDLInterp.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/IR/TensorInferTypeOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ToolOutputFile.h"

#include "hip/Conversion/OnnxToHip/Passes.h"
#include "hip/InitAllPasses.h"

#ifdef HIPDNN_EP_BUILD_PYTORCH
#include "Conversion/TorchToHip/Passes.h"
#include "Conversion/TorchToHip/SourceDialects.h"
#endif

#ifdef HIPDNN_EP_INCLUDE_TEST_PASSES
#include "Dialect/Hip/TestHipPasses.h"
#endif

// MlirOptMain with the op report attached to each pass manager it makes. Its
// argc/argv overload builds the config itself and leaves no room for that.
static mlir::LogicalResult runWithReport(int argc, char **argv,
                                         llvm::StringRef toolName,
                                         mlir::DialectRegistry &registry) {
  auto [inputName, outputName] =
      mlir::registerAndParseCLIOptions(argc, argv, toolName, registry);
  llvm::InitLLVM initLLVM(argc, argv);
  const auto parsed = mlir::MlirOptMainConfig::createFromCLOptions();
  mlir::MlirOptMainConfig config = parsed;
  config.setPassPipelineSetupFn([&parsed](mlir::PassManager &pm) {
    hip::compiler::OpReport().attach(pm);
    if (mlir::failed(parsed.setupPassPipeline(pm)))
      return mlir::failure();
    hip::compiler::OpReport::addCleanup(pm);
    return mlir::success();
  });

  std::string error;
  auto input = mlir::openInputFile(inputName, &error);
  auto output = input ? mlir::openOutputFile(outputName, &error) : nullptr;
  if (!output) {
    llvm::errs() << error << "\n";
    return mlir::failure();
  }
  if (mlir::failed(
          mlir::MlirOptMain(output->os(), std::move(input), registry, config)))
    return mlir::failure();
  output->keep();
  return mlir::success();
}

int main(int argc, char **argv) {
  hip::install_crash_handlers("hip-mlir-opt");
  mlir::DialectRegistry registry;
  registry.insert<mlir::BuiltinDialect>();
  registry.insert<mlir::affine::AffineDialect>();
  registry.insert<mlir::arith::ArithDialect>();
  registry.insert<mlir::bufferization::BufferizationDialect>();
  registry.insert<mlir::cf::ControlFlowDialect>();
  registry.insert<mlir::func::FuncDialect>();
  registry.insert<mlir::memref::MemRefDialect>();
  registry.insert<mlir::scf::SCFDialect>();
  registry.insert<mlir::linalg::LinalgDialect>();
  registry.insert<mlir::tensor::TensorDialect>();
  registry.insert<mlir::LLVM::LLVMDialect>();
  registry.insert<mlir::hip::HipDialect>();
  registry.insert<mlir::pdl::PDLDialect>();
  registry.insert<mlir::pdl_interp::PDLInterpDialect>();
  // The tool reads what convert-hip-to-tosa writes, for the passes after it.
  registry.insert<mlir::tosa::TosaDialect>();
  registry.insert<mlir::ub::UBDialect>();
#ifdef HIPDNN_EP_BUILD_GGML
  registry.insert<mlir::ggml::GgmlDialect>();
#endif
  hip::compiler::registerConvertToLLVMInterfaces(registry);
  registry.insert<hip::compiler::detail::OnnxStubDialect>();

  mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::arith::registerBufferDeallocationOpInterfaceExternalModels(registry);
  mlir::bufferization::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(
      registry);
  mlir::scf::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::linalg::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::tensor::registerInferTypeOpInterfaceExternalModels(registry);
  mlir::memref::registerAllocationOpInterfaceExternalModels(registry);
  // Shared with the EP path (hip::compiler::registerAllDialects); defined once
  // in HipBufferize.h so the HIP op bufferization models never drift between
  // the tool and the EP.
  mlir::hip::registerHipBufferizableOpInterfaceModels(registry);
  // Same as hip::compiler::registerAllDialects: the hip.cast canonicalizer
  // needs the tensor view ops' ElementMoveOpInterface models.
  mlir::hip::registerElementMoveExternalModels(registry);

  // Registers every nameable HIP / pipeline / standard-MLIR pass the tool and
  // the EP share. Defined once (InitAllPasses.h) so the two never drift; see
  // that function for the set and docs/pipeline_pass_menu.md for the catalogue.
  hip::compiler::registerAllPasses();
  hip::compiler::OpReport::registerCleanup();

#ifdef HIPDNN_EP_BUILD_PYTORCH
  // The Torch backend-contract dialect and convert-torch-to-hip, so the PyTorch
  // frontend's lit tests (test/lit/Frontend/PyTorch) run the lowering the
  // Execution Provider runs. Tool-only: the EP reaches it through
  // hipep_pytorch.
  mlir::hip::pytorch::registerSourceDialects(registry);
  mlir::hip::pytorch::registerConvertTorchToHipPass();
#endif

#ifdef HIPDNN_EP_INCLUDE_TEST_PASSES
  mlir::hip::test::registerHipTestPasses(registry);
#endif

  // Tool-only extras: the standalone LLVM-lowering conversion passes. The
  // production pipeline reaches LLVM through `convert-hip-to-llvm` (which
  // populates these patterns internally), so the EP path does not register
  // them as separate names; they exist here purely so LIT tests can exercise
  // each conversion in isolation.
  mlir::registerConvertFuncToLLVMPass();
  mlir::registerArithToLLVMConversionPass();
  mlir::registerFinalizeMemRefToLLVMConversionPass();
  mlir::registerConvertControlFlowToLLVMPass();
  mlir::registerConvertToLLVMPass();
  // expand-strided-metadata: the production hip-to-llvm pipeline runs this
  // (inside buildHipToLLVMPipeline) to decompose memref.collapse_shape /
  // expand_shape BEFORE convert-hip-to-llvm. Exposed here as a standalone name
  // so LIT tests can reproduce that exact order (e.g. proving hip.alloc_output
  // ABI attrs survive the decomposition).
  mlir::memref::registerExpandStridedMetadataPass();

  // Run every statically-linked plugin's registration before the command line
  // is parsed, so `--<plugin-pass>` is recognised by the CL
  // parser and `--hipdnn-pipeline` sees plugin slot requests when it builds
  // its pass manager. No-op when no plugins were selected at configure time
  // (HIPDNN_EP_COMPILER_PLUGINS empty). See cmake/HipEpPlugins.cmake.
  hip::compiler::dispatchPluginRegistrationsOnce();

  // Companion to dispatchPluginRegistrationsOnce() above: that registers plugin
  // passes, this registers plugin dialects (custom ops + their bufferization
  // and HIP->LLVM-lowering interface models) into the tool's registry,
  // mirroring hip::compiler::loadAllDialects so the op set never drifts between
  // the tool and the EP. Without it convert-hip-to-llvm finds no lowering for
  // plugin ops and they survive unlowered. No-op when no plugins are selected.
  for (auto registerFn : hip::compiler::pluginDialectRegistrations())
    registerFn(registry);

  constexpr llvm::StringLiteral toolName =
      "hip-mlir-opt: HIP dialect compiler driver\n";
  return mlir::asMainReturnCode(
      hip::compiler::OpReport::enabled()
          ? runWithReport(argc, argv, toolName, registry)
          : mlir::MlirOptMain(argc, argv, toolName, registry));
}
