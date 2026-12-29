// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.pad lowers to llvm.call @wrap_pad with the full 14-parameter
// signature:
//   (state, data, pads, cval_or_null, axes_or_null, out,
//    data_shape_ptr, data_rank,
//    out_shape_ptr,  out_rank,
//    pads_num_elements, axes_num_elements,
//    data_type, mode_id) -> i32.
// Mode is encoded as a small enum: 0=constant, 1=reflect, 2=edge, 3=wrap.
// Optional operands (cval, axes) are passed as null pointers when omitted.
// ============================================================================

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

module {
  // Constant mode, no cval, no axes (both optional operands are null ptrs).
  func.func @pad_constant_default(
      %ctx: !hip.context,
      %data: memref<3x4xf32, 1>,
      %pads: memref<4xi64, 1>,
      %out: memref<5x6xf32, 1>) {
    // CHECK-LABEL: llvm.func @pad_constant_default

    hip.pad(%ctx) ins(%data, %pads : memref<3x4xf32, 1>, memref<4xi64, 1>)
                  outs(%out : memref<5x6xf32, 1>)

    // Shape arrays for data + output (both rank 2).
    // CHECK: llvm.alloca {{.*}} x !llvm.array<2 x i64>
    // CHECK: llvm.alloca {{.*}} x !llvm.array<2 x i64>
    // CHECK: llvm.call @wrap_pad({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i32
    return
  }

  // Constant mode with explicit constant_value scalar.
  func.func @pad_constant_with_cval(
      %ctx: !hip.context,
      %data: memref<3x4xf32, 1>,
      %pads: memref<4xi64, 1>,
      %cval: memref<f32, 1>,
      %out: memref<5x6xf32, 1>) {
    // CHECK-LABEL: llvm.func @pad_constant_with_cval

    hip.pad(%ctx) ins(%data, %pads : memref<3x4xf32, 1>, memref<4xi64, 1>)
                  cval(%cval : memref<f32, 1>)
                  outs(%out : memref<5x6xf32, 1>)

    // CHECK: llvm.call @wrap_pad({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i32
    return
  }

  // Reflect mode (mode_id = 1).
  func.func @pad_reflect(
      %ctx: !hip.context,
      %data: memref<3x4xf32, 1>,
      %pads: memref<4xi64, 1>,
      %out: memref<5x6xf32, 1>) {
    // CHECK-LABEL: llvm.func @pad_reflect

    hip.pad(%ctx) ins(%data, %pads : memref<3x4xf32, 1>, memref<4xi64, 1>)
                  outs(%out : memref<5x6xf32, 1>) {mode = "reflect"}

    // CHECK: llvm.call @wrap_pad({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i32
    return
  }

  // With axes operand present.
  func.func @pad_axes(
      %ctx: !hip.context,
      %data: memref<3x4xf32, 1>,
      %pads: memref<2xi64, 1>,
      %axes: memref<1xi64, 1>,
      %out: memref<3x6xf32, 1>) {
    // CHECK-LABEL: llvm.func @pad_axes

    hip.pad(%ctx) ins(%data, %pads : memref<3x4xf32, 1>, memref<2xi64, 1>)
                  axes(%axes : memref<1xi64, 1>)
                  outs(%out : memref<3x6xf32, 1>)

    // CHECK: llvm.call @wrap_pad({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i32
    return
  }

  // Compile-time pads: the begin pads go in a host stack array and the call
  // takes no device pads/axes/cval pointers.
  func.func @pad_static_lower_pads(
      %ctx: !hip.context,
      %data: memref<3x4xf32, 1>,
      %pads: memref<4xi64, 1>,
      %out: memref<5x6xf32, 1>) {
    // CHECK-LABEL: llvm.func @pad_static_lower_pads

    hip.pad(%ctx) ins(%data, %pads : memref<3x4xf32, 1>, memref<4xi64, 1>)
                  outs(%out : memref<5x6xf32, 1>)
                  {mode = "reflect", static_lower_pads = array<i64: 1, 2>}

    // CHECK-NOT: @wrap_pad(
    // CHECK: %[[TWO:.*]] = llvm.mlir.constant(2 : i64) : i64
    // CHECK-NEXT: llvm.store %[[TWO]]
    // CHECK: %[[NOCV:.*]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @wrap_pad_static({{.*}}, %[[NOCV]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i32
    return
  }

  // A compile-time fill value goes in a host stack slot of the data element
  // type, so the device cval is never read.
  func.func @pad_static_constant_value(
      %ctx: !hip.context,
      %data: memref<3x4xf16, 1>,
      %pads: memref<4xi64, 1>,
      %cval: memref<f16, 1>,
      %out: memref<5x6xf16, 1>) {
    // CHECK-LABEL: llvm.func @pad_static_constant_value

    hip.pad(%ctx) ins(%data, %pads : memref<3x4xf16, 1>, memref<4xi64, 1>)
                  cval(%cval : memref<f16, 1>)
                  outs(%out : memref<5x6xf16, 1>)
                  {mode = "constant", static_lower_pads = array<i64: 1, 1>,
                   static_constant_value = 1.500000e+00 : f16}

    // CHECK-NOT: @wrap_pad(
    // CHECK: %[[CV:.*]] = llvm.mlir.constant(1.500000e+00 : f16) : f16
    // CHECK: %[[SLOT:.*]] = llvm.alloca {{.*}} x f16
    // CHECK: llvm.store %[[CV]], %[[SLOT]] : f16, !llvm.ptr
    // CHECK: llvm.call @wrap_pad_static({{.*}}, %[[SLOT]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i32
    return
  }

  // A fill of an unsigned element type (a pad on quantized codes) is stored
  // as the signless integer of the same bits.
  func.func @pad_static_constant_value_ui8(
      %ctx: !hip.context,
      %data: memref<3x4xui8, 1>,
      %pads: memref<4xi64, 1>,
      %out: memref<5x6xui8, 1>) {
    // CHECK-LABEL: llvm.func @pad_static_constant_value_ui8

    hip.pad(%ctx) ins(%data, %pads : memref<3x4xui8, 1>, memref<4xi64, 1>)
                  outs(%out : memref<5x6xui8, 1>)
                  {mode = "constant", static_lower_pads = array<i64: 1, 1>,
                   static_constant_value = 136 : ui8}

    // CHECK-NOT: @wrap_pad(
    // CHECK: %[[CV:.*]] = llvm.mlir.constant(-120 : i8) : i8
    // CHECK: %[[SLOT:.*]] = llvm.alloca {{.*}} x i8
    // CHECK: llvm.store %[[CV]], %[[SLOT]] : i8, !llvm.ptr
    // CHECK: llvm.call @wrap_pad_static({{.*}}, %[[SLOT]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i32
    return
  }
}
