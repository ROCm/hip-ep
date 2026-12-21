//
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//

#ifndef HIP_DIALECT
#define HIP_DIALECT

include "mlir/IR/OpBase.td"
include "mlir/IR/DialectBase.td"

def Hip_Dialect : Dialect {
  let name = "hip";
  let summary = "HIP runtime dialect";
  let description = [{
    A dialect for HIP (Heterogeneous-compute Interface for Portability) operations.
    Provides operations for memory management and GPU compute dispatch.
  }];
  let cppNamespace = "::mlir::hip";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  // Element types of quantized tensors are upstream `!quant.uniform`.
  let dependentDialects = ["::mlir::quant::QuantDialect"];

  // Most op formats print inherent attributes through attr-dict. LLVM marks
  // this opt-out deprecated, so those formats need explicit bindings or
  // prop-dict before it is removed.
  let useStrictPropertiesInAssemblyFormat = 0;
}

#endif // HIP_DIALECT
