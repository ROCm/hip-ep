// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A hip.conv with input_channels_last lowers to
// wrap_conv_channels_last_input with wrap_conv's arguments: Cin is the input's
// last extent and the input extents are its middle ones.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// CHECK: llvm.func @wrap_conv_channels_last_input(!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32

module {
  // CHECK-LABEL: llvm.func @conv_channels_last
  func.func @conv_channels_last(
      %ctx: !hip.context,
      %input: memref<2x16x8x320xf16, 1>,
      %weights: memref<640x320x1x1xf16, 1>,
      %bias: memref<640xf16, 1>,
      %output: memref<2x640x16x8xf16, 1>) {
    // N, Cin, Cout, then the input extents.
    // CHECK: %[[N:.*]] = llvm.mlir.constant(2 : i64) : i64
    // CHECK: %[[CIN:.*]] = llvm.mlir.constant(320 : i64) : i64
    // CHECK: %[[COUT:.*]] = llvm.mlir.constant(640 : i64) : i64
    // CHECK: %[[H:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK: %[[W:.*]] = llvm.mlir.constant(8 : i64) : i64
    // CHECK: llvm.call @wrap_conv_channels_last_input({{.*}}, %[[N]], %[[CIN]], %[[COUT]], %[[H]], %[[W]],
    // CHECK-NOT: llvm.call @wrap_conv(
    hip.conv(%ctx) ins(%input, %weights, %bias : memref<2x16x8x320xf16, 1>,
                                                 memref<640x320x1x1xf16, 1>,
                                                 memref<640xf16, 1>)
                   outs(%output : memref<2x640x16x8xf16, 1>)
                   {kernel_shape = [1, 1], strides = [1, 1],
                    pads = [0, 0, 0, 0], dilations = [1, 1], group = 1,
                    input_channels_last}
    return
  }
}
