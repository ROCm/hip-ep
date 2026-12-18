//
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//

#ifndef HIP_ENUMS
#define HIP_ENUMS

include "hip/Dialect/Hip/IR/HipDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

// The arithmetic a hip.matmul_packed may use (HipOps.td).
def Hip_ArithmeticExact : I32EnumAttrCase<"Exact", 0, "exact">;
def Hip_ArithmeticF16OperandsF32Accumulate
    : I32EnumAttrCase<"F16OperandsF32Accumulate", 1,
                      "f16_operands_f32_accumulate">;
def Hip_ArithmeticF16OperandsF32AccumulateReassoc
    : I32EnumAttrCase<"F16OperandsF32AccumulateReassoc", 2,
                      "f16_operands_f32_accumulate_reassoc">;

def Hip_Arithmetic : I32EnumAttr<"Arithmetic",
    "arithmetic a packed matmul may use", [
      Hip_ArithmeticExact, Hip_ArithmeticF16OperandsF32Accumulate,
      Hip_ArithmeticF16OperandsF32AccumulateReassoc]> {
  let cppNamespace = "::mlir::hip";
  let genSpecializedAttr = 0;
}

def Hip_ArithmeticAttr : EnumAttr<Hip_Dialect, Hip_Arithmetic, "arithmetic"> {
  let assemblyFormat = "`<` $value `>`";
}

#endif // HIP_ENUMS
