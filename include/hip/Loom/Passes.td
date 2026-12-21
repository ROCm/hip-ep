//
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//

#ifndef HIP_LOOM_PASSES
#define HIP_LOOM_PASSES

include "mlir/Pass/PassBase.td"

def LoomCompilePackedMatmul
    : Pass<"loom-compile-packed-matmul", "::mlir::ModuleOp"> {
  let summary = "Compile hip.matmul_packed with Loom";
  let description = [{
    Compiles each hip.matmul_packed ahead of time with the installed Loom
    package into a packed-matmul image and a host grid function, attached as
    hip.packed.image and hip.packed.grid. Operations with the same encoding,
    N, K and activation width share one image. Without options it compiles
    for the current HIP device.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
  let options = [
    Option<"processor", "processor", "std::string", /*default=*/"\"\"",
           "Processor to compile for, e.g. gfx1151 (default: the current HIP "
           "device; requires compute-units)">,
    Option<"computeUnits", "compute-units", "int64_t", /*default=*/"0",
           "Physical compute units of the target device">,
  ];
}

#endif // HIP_LOOM_PASSES
