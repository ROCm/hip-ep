/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Compiler/BatchIndependence.h"

#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/InitAllPasses.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"

namespace hip::compiler {

bool isBatchIndependent(const std::string &onnxBytecode, std::string &reason) {
  mlir::MLIRContext context;
  loadAllDialects(context);
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBuffer(onnxBytecode, "", false), llvm::SMLoc());
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceFile<mlir::ModuleOp>(sourceMgr, &context);
  if (!module) {
    reason = "failed to parse the model";
    return false;
  }
  return mlir::hip::isBatchIndependent(*module, reason);
}

} // namespace hip::compiler
