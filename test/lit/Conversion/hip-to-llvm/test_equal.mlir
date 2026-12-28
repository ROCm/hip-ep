// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.equal lowers to llvm.call @wrap_equal with signature
//   (state, lhs, rhs, output,
//    lhs_n..lhs_w, rhs_n..rhs_w, out_n..out_w, data_type) -> i32.
// Output is i1 (bool, 1 byte); data_type identifies the input element type.
// Full 4D operand shapes let the runtime serve same-shape / scalar operands
// directly and materialise any other ONNX broadcast via hip_expand.
// ============================================================================

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

module {
  // Static i64 inputs.
  func.func @equal_static_i64(
      %ctx: !hip.context,
      %a: memref<8xi64, 1>,
      %b: memref<8xi64, 1>,
      %c: memref<8xi1, 1>) {
    // CHECK-LABEL: llvm.func @equal_static_i64

    hip.equal(%ctx) ins(%a, %b : memref<8xi64, 1>, memref<8xi64, 1>)
                    outs(%c : memref<8xi1, 1>)

    // CHECK: llvm.call @wrap_equal({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
    return
  }

  // Dynamic f32 inputs.
  func.func @equal_dynamic_f32(
      %ctx: !hip.context,
      %a: memref<?xf32, 1>,
      %b: memref<?xf32, 1>,
      %c: memref<?xi1, 1>) {
    // CHECK-LABEL: llvm.func @equal_dynamic_f32

    hip.equal(%ctx) ins(%a, %b : memref<?xf32, 1>, memref<?xf32, 1>)
                    outs(%c : memref<?xi1, 1>)

    // CHECK: llvm.extractvalue %{{.*}}[3, 0]
    // CHECK: llvm.call @wrap_equal({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
    return
  }

  // Boolean (i1) inputs are not in the HIPDNN dtype enum. They are stored as
  // one byte holding 0 or 1, so the lowering passes HIPDNN_EP_DATATYPE_UINT8
  // (7), which wrap_equal supports, instead of rejecting the op. This is what
  // an onnx.Xor lowered as not(equal) on i1 operands reaches.
  func.func @equal_static_i1(
      %ctx: !hip.context,
      %a: memref<8xi1, 1>,
      %b: memref<8xi1, 1>,
      %c: memref<8xi1, 1>) {
    // CHECK-LABEL: llvm.func @equal_static_i1

    hip.equal(%ctx) ins(%a, %b : memref<8xi1, 1>, memref<8xi1, 1>)
                    outs(%c : memref<8xi1, 1>)

    // CHECK: %[[DTYPE:.*]] = llvm.mlir.constant(7 : i64) : i64
    // CHECK: llvm.call @wrap_equal({{.*}}%[[DTYPE]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
    return
  }
}
