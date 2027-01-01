/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_COMPILER_COMPILER_DRIVER_H
#define HIP_COMPILER_COMPILER_DRIVER_H

#include "compilation_options_generated.h"
#include "hip/Compiler/OpReport.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"
#include <memory>
#include <string>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
class raw_ostream;
} // namespace llvm

namespace mlir {
class MLIRContext;
class ModuleOp;
} // namespace mlir

namespace morphizen {
class FileSystem;
} // namespace morphizen

namespace hip::compiler {

/// End-to-end compilation driver for MLIR → per-model artifact.
///
/// Orchestrates the complete compilation pipeline:
/// - MLIR pass pipeline (ONNX->HIP->LLVM->Interface)
/// - LLVM IR translation and target-independent optimization
/// - Artifact emission selected by CompilationOptions.output_mode:
///     * Bitcode (default): OS-portable LLVM bitcode (consumed by LlvmIrJit
///       in the EP DLL, which JIT-loads its own per-OS runtime.bc separately).
///     * Native: merge runtime.bc, emit a host object, and link a per-OS
///       .dll/.so via DLLLinker. Opt-in for benchmarking/dev. Compiled only
///       when HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS is ON; otherwise compile()
///       fails and the EP throws if artifact_format=NATIVE.
class CompilerDriver {
public:
  CompilerDriver() = default;
  ~CompilerDriver() = default;

  /// Set FileSystem for external constant storage.
  /// When set, onnx.Constant data is written to "constants.bin" via fs
  /// instead of being embedded in the DLL. Must be called before compile().
  void setFileSystem(morphizen::FileSystem *fs) { fileSystem_ = fs; }

  /// The op report of the next compile. A frontend that converts its ops before
  /// it calls the driver attaches this to its own pass manager.
  OpReport &opReport() { return opReport_; }

  /// Compile MLIR string to output file.
  bool compile(llvm::StringRef input_mlir, const std::string &output_path,
               const mlir::hip::CompilationOptionsT &options,
               std::string &error_message);
  bool compile(llvm::StringRef input_mlir, const std::string &output_path,
               const mlir::hip::CompilationOptionsT &options,
               std::string &error_message, llvm::StringRef boardCacheDirectory);

  /// Compile MLIR module to output file.
  bool compileFromModule(mlir::ModuleOp module, const std::string &output_path,
                         const mlir::hip::CompilationOptionsT &options,
                         std::string &error_message);

  /// Compile tensor-level HIP IR and write LLVM bitcode to the supplied stream.
  bool compileHipModuleToBitcode(mlir::ModuleOp module,
                                 llvm::raw_ostream &bitcode,
                                 const mlir::hip::CompilationOptionsT &options,
                                 std::string &errorMessage);

  /// Validate MLIR input without compiling.
  bool validate(llvm::StringRef input_mlir, std::string &error_message);

private:
  bool compileImpl(mlir::ModuleOp module, const std::string &output_path,
                   const mlir::hip::CompilationOptionsT &options,
                   std::string &error_message,
                   llvm::raw_ostream *hipBitcode = nullptr,
                   llvm::StringRef boardCacheDirectory = {});

  bool runMLIRPasses(mlir::ModuleOp module,
                     const mlir::hip::CompilationOptionsT &options,
                     std::string &error_message, bool hipInput,
                     llvm::StringRef boardCacheDirectory);

  std::unique_ptr<llvm::Module>
  translateToLLVMIR(mlir::ModuleOp module, llvm::LLVMContext &llvmContext,
                    std::string &error_message);

  void optimizeLLVMIR(llvm::Module *llvmModule, int optLevel,
                      bool skipCalledValuePropagation = false);

  // ---- Bitcode backend (default) ----
  bool emitLlvmIr(llvm::Module *llvmModule, const std::string &outputPath,
                  std::string &error_message);

  // ---- Native backend (output_mode == NATIVE) ----
  // Merge the embedded runtime.bc into the module before object codegen
  // (producer-time link; the bitcode path skips this for OS-portability).
  bool linkRuntime(llvm::Module *llvmModule, std::string &error_message);

  // Emit a host object file (.obj/.o).
  bool compileToObject(llvm::Module *llvmModule, const std::string &outputPath,
                       std::string &error_message);

  // Link the object into a per-OS .dll/.so exporting the 5 inference symbols.
  bool linkToDLL(const std::string &objPath, const std::string &dllPath,
                 const std::vector<std::string> &libraries,
                 const std::vector<std::string> &library_paths,
                 const std::vector<std::string> &export_symbols,
                 std::string &error_message);

  /// Discover GPU runtime libraries from THEROCK_DIST environment
  /// variable plus libraries contributed by statically-linked plugins.
  /// Plugin contributions are appended after the in-tree libraries
  /// so command-line link order keeps in-tree symbols winning.
  /// Covers the per-arch custom-kernels import lib as well as the core
  /// THEROCK_DIST libraries.
  void discoverLibraries(std::vector<std::string> &libraries,
                         std::vector<std::string> &library_paths);

  /// Phase 1 of `discoverLibraries`: pure THEROCK_DIST + custom-
  /// kernels + hipDNN-graph-runtime discovery, with no plugin
  /// involvement. Pulled out so the parent function can run plugin
  /// contributions even when THEROCK_DIST is unset.
  void discoverInTreeLibraries(std::vector<std::string> &libraries,
                               std::vector<std::string> &library_paths);

  // Remove intermediate .ll/.obj files left by the native path.
  void cleanupIntermediates(const std::string &basePath);

  morphizen::FileSystem *fileSystem_ = nullptr;
  OpReport opReport_;
};

} // namespace hip::compiler

#endif // HIP_COMPILER_COMPILER_DRIVER_H
