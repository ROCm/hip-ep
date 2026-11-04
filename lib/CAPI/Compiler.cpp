/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip-c/Compiler.h"

#include "compilation_options_generated.h"
#include "hip/Compiler/CompilerDriver.h"
#include "hip/Support/DiskFileSystem.h"

#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Support.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OwningOpRef.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

MlirLogicalResult mlirHipCompileModule(MlirModule module,
                                       MlirStringRef outputPath, bool native,
                                       int optLevel,
                                       MlirStringCallback errorCallback,
                                       void *userData) {
  auto fail = [&](llvm::StringRef message) {
    if (errorCallback)
      errorCallback(wrap(message), userData);
    return mlirLogicalResultFailure();
  };

  llvm::StringRef path = unwrap(outputPath);
  if (path.empty()) {
    return fail("the output path is empty");
  }

  std::string bytecode;
  {
    // ExternalizeConstants names the constants file after the module, so an
    // unnamed module would give every artifact in a directory the same
    // model.constants.bin.
    mlir::OwningOpRef<mlir::ModuleOp> copy(unwrap(module).clone());
    if (!copy->getSymName())
      copy->setSymNameAttr(mlir::StringAttr::get(copy->getContext(),
                                                 llvm::sys::path::stem(path)));
    llvm::raw_string_ostream bytecodeStream(bytecode);
    if (mlir::failed(mlir::writeBytecodeToFile(*copy, bytecodeStream))) {
      return fail("failed to serialize the module to bytecode");
    }
  }

  llvm::SmallString<256> outputDir(path);
  llvm::sys::path::remove_filename(outputDir);
  if (outputDir.empty())
    outputDir = ".";
  mlir::hip::DiskFileSystem fileSystem(outputDir.c_str());

  mlir::hip::CompilationOptionsT options;
  options.output_mode =
      native ? mlir::hip::OutputMode::NATIVE : mlir::hip::OutputMode::LLVM_IR;
  options.opt_level = optLevel;

  hip::compiler::CompilerDriver driver;
  driver.setFileSystem(&fileSystem);
  std::string error;
  if (!driver.compile(bytecode, path.str(), options, error)) {
    return fail(error);
  }
  return mlirLogicalResultSuccess();
}
