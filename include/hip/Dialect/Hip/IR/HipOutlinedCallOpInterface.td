//
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//

#ifndef HIP_OUTLINED_CALL_OP_INTERFACE
#define HIP_OUTLINED_CALL_OP_INTERFACE

include "mlir/IR/OpBase.td"

def HipOutlinedCallOpInterface : OpInterface<"HipOutlinedCallOpInterface"> {
  let cppNamespace = "::mlir::hip";
  let description = [{
    An operation whose runtime driver invokes one or more outlined functions.
    Unlike a direct call, an operation may select a body or invoke it repeatedly.
    Pool isolation applies to acquisitions in the entire dynamic extent of the
    call, not to descriptors passed in from the caller.
  }];
  let methods = [
    InterfaceMethod<"Return all possible body symbols in stable order.",
                    "::llvm::SmallVector<::mlir::FlatSymbolRefAttr, 2>",
                    "getOutlinedCallees">,
    InterfaceMethod<"Does the driver switch to the isolated device pool array?",
                    "bool", "usesIsolatedPool">
  ];
}

#endif // HIP_OUTLINED_CALL_OP_INTERFACE
