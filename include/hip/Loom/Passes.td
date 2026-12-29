//
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//

#ifndef HIP_LOOM_PASSES
#define HIP_LOOM_PASSES

include "mlir/Pass/PassBase.td"

def LoomCompile : Pass<"loom-compile", "::mlir::ModuleOp"> {
  let summary = "Compile the operations Loom's operator providers own";
  let description = [{
    Hands every operation a registered Loom operator provider owns to that
    provider (lib/Loom/Core/OperatorProvider.h). A rejected operation stops
    compilation with the provider's reason, a declined one stays for hip-ep's
    own lowering, and the selected ones are compiled ahead of time with the
    installed Loom package into images and host grid functions. Packed
    matmul attaches them to each hip.matmul_packed as hip.packed.image and
    hip.packed.grid, sharing one image among operations with the same
    encoding, N, K and activation width. Without options it compiles for the
    current HIP device; a module with no such operations needs no device.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
  let options = [
    Option<"processor", "processor", "std::string", /*default=*/"\"\"",
           "Processor to compile for, e.g. gfx1151 (default: the current HIP "
           "device; requires compute-units)">,
    Option<"computeUnits", "compute-units", "int64_t", /*default=*/"0",
           "Physical compute units of the target device">,
    Option<"jobs", "jobs", "int64_t", /*default=*/"0",
           "Maximum concurrent tools (0: HIP_EP_LOOM_COMPILE_JOBS or "
            "physical cores, or hardware threads if unknown; 1: serial)">,
    Option<"compileCache", "compile-cache", "std::string",
           /*default=*/"\"\"",
           "Resolved compiled-model board directory for the compile cache">,
  ];
}

def LoomCompilePackedMatmul
    : Pass<"loom-compile-packed-matmul", "::mlir::ModuleOp"> {
  let summary = "loom-compile under its earlier name";
  let description = [{
    The same pass as loom-compile, kept while scripts and tests move to the
    new name.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
  let options = [
    Option<"processor", "processor", "std::string", /*default=*/"\"\"",
           "Processor to compile for, e.g. gfx1151 (default: the current HIP "
           "device; requires compute-units)">,
    Option<"computeUnits", "compute-units", "int64_t", /*default=*/"0",
           "Physical compute units of the target device">,
    Option<"jobs", "jobs", "int64_t", /*default=*/"0",
           "Maximum concurrent tools (0: HIP_EP_LOOM_COMPILE_JOBS or "
            "physical cores, or hardware threads if unknown; 1: serial)">,
    Option<"compileCache", "compile-cache", "std::string",
           /*default=*/"\"\"",
           "Resolved compiled-model board directory for the compile cache">,
  ];
}

#endif // HIP_LOOM_PASSES
