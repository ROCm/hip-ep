// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --convert-hip-to-llvm | FileCheck %s

// CHECK-LABEL: llvm.func @cast_i64_to_i1
func.func @cast_i64_to_i1(
    %ctx: !hip.context,
    %input: memref<8xi64, 1>,
    %output: memref<8xi1, 1>) {
  hip.cast(%ctx) ins(%input : memref<8xi64, 1>)
                 outs(%output : memref<8xi1, 1>) {to = 9 : i64}
  // CHECK: %[[SRC:.*]] = llvm.mlir.constant(4 : i64) : i64
  // CHECK: %[[DST:.*]] = llvm.mlir.constant(11 : i64) : i64
  // CHECK: llvm.call @wrap_cast({{.*}}, %[[SRC]], %[[DST]])
  return
}

// -----

// CHECK-LABEL: llvm.func @cast_ui8_to_i1
func.func @cast_ui8_to_i1(
    %ctx: !hip.context,
    %input: memref<8xui8, 1>,
    %output: memref<8xi1, 1>) {
  hip.cast(%ctx) ins(%input : memref<8xui8, 1>)
                 outs(%output : memref<8xi1, 1>) {to = 9 : i64}
  // CHECK: %[[SRC:.*]] = llvm.mlir.constant(7 : i64) : i64
  // CHECK: %[[DST:.*]] = llvm.mlir.constant(11 : i64) : i64
  // CHECK: llvm.call @wrap_cast({{.*}}, %[[SRC]], %[[DST]])
  return
}

// -----

// CHECK-LABEL: llvm.func @cast_f32_to_i1
func.func @cast_f32_to_i1(
    %ctx: !hip.context,
    %input: memref<8xf32, 1>,
    %output: memref<8xi1, 1>) {
  hip.cast(%ctx) ins(%input : memref<8xf32, 1>)
                 outs(%output : memref<8xi1, 1>) {to = 9 : i64}
  // CHECK: %[[SRC:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK: %[[DST:.*]] = llvm.mlir.constant(11 : i64) : i64
  // CHECK: llvm.call @wrap_cast({{.*}}, %[[SRC]], %[[DST]])
  return
}

// -----

// CHECK-LABEL: llvm.func @cast_f64_to_i1
func.func @cast_f64_to_i1(
    %ctx: !hip.context,
    %input: memref<8xf64, 1>,
    %output: memref<8xi1, 1>) {
  hip.cast(%ctx) ins(%input : memref<8xf64, 1>)
                 outs(%output : memref<8xi1, 1>) {to = 9 : i64}
  // CHECK: %[[SRC:.*]] = llvm.mlir.constant(6 : i64) : i64
  // CHECK: %[[DST:.*]] = llvm.mlir.constant(11 : i64) : i64
  // CHECK: llvm.call @wrap_cast({{.*}}, %[[SRC]], %[[DST]])
  return
}

// -----

// CHECK-LABEL: llvm.func @cast_f64_to_ui8_bool
func.func @cast_f64_to_ui8_bool(
    %ctx: !hip.context,
    %input: memref<8xf64, 1>,
    %output: memref<8xui8, 1>) {
  hip.cast(%ctx) ins(%input : memref<8xf64, 1>)
                 outs(%output : memref<8xui8, 1>) {to = 9 : i64}
  // CHECK: %[[SRC:.*]] = llvm.mlir.constant(6 : i64) : i64
  // CHECK: %[[DST:.*]] = llvm.mlir.constant(11 : i64) : i64
  // CHECK: llvm.call @wrap_cast({{.*}}, %[[SRC]], %[[DST]])
  return
}
