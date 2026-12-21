// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.pool with channels_last = 1 lowers to
// llvm.call @wrap_pool_tile_nhwc(state, input, output, data_type, pool_mode,
// N, H, W, C, K) -> i32, and that the verifier holds channels_last to the
// tiling class.
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --convert-hip-to-llvm --verify-diagnostics | FileCheck %s

// CHECK-LABEL: llvm.func @avgpool_nhwc
// CHECK-DAG: %[[DT:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK-DAG: %[[MODE:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK-DAG: %[[H:.*]] = llvm.mlir.constant(32 : i64) : i64
// CHECK-DAG: %[[W:.*]] = llvm.mlir.constant(48 : i64) : i64
// CHECK-DAG: %[[C:.*]] = llvm.mlir.constant(64 : i64) : i64
// CHECK-DAG: %[[K:.*]] = llvm.mlir.constant(2 : i64) : i64
// CHECK: llvm.call @wrap_pool_tile_nhwc({{%[^,)]+}}, {{%[^,)]+}}, {{%[^,)]+}}, %[[DT]], %[[MODE]], {{%[^,)]+}}, %[[H]], %[[W]], %[[C]], %[[K]])
// CHECK-NOT: @wrap_pool(
func.func @avgpool_nhwc(%ctx: !hip.context, %x: memref<1x32x48x64xf16, 1>,
                        %y: memref<1x16x24x64xf16, 1>) {
  hip.pool(%ctx) ins(%x : memref<1x32x48x64xf16, 1>)
                 outs(%y : memref<1x16x24x64xf16, 1>)
                 {pool_mode = 0, kernel_shape = [2, 2], strides = [2, 2],
                  pads = [0, 0, 0, 0], dilations = [1, 1],
                  ceil_mode = 0, storage_order = 0, channels_last = 1}
  return
}

// -----

func.func @padded_nhwc(%ctx: !hip.context, %x: memref<1x32x48x64xf16, 1>,
                       %y: memref<1x16x24x64xf16, 1>) {
  // expected-error @+1 {{channels_last = 1 requires}}
  hip.pool(%ctx) ins(%x : memref<1x32x48x64xf16, 1>)
                 outs(%y : memref<1x16x24x64xf16, 1>)
                 {pool_mode = 1, kernel_shape = [3, 3], strides = [2, 2],
                  pads = [1, 1, 1, 1], dilations = [1, 1],
                  ceil_mode = 0, storage_order = 0, channels_last = 1}
  return
}
