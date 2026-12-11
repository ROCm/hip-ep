// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --convert-hip-to-llvm -verify-diagnostics | FileCheck %s

// hip.winograd_conv calls wrap_winograd_conv_aot with its op-state slot, the
// input, filter, bias (null when absent) and output pointers, N, C, H, W, K,
// the configuration (waves, out_blocks, channel_split, fold_at_end,
// full_transform), the activation as (act, alpha) and the allowed variants
// (1: `specialized`, the instance compiled for this shape; 2: `shape_class`).

module {
  // CHECK-LABEL: llvm.func @winograd_bias
  // CHECK-SAME: (%[[CTX:arg0]]: !llvm.ptr,
  func.func @winograd_bias(%ctx: !hip.context,
                           %x: memref<3x16x6x10xf16, 1>,
                           %w: memref<48x16x3x3xf16, 1>,
                           %b: memref<48xf16, 1>,
                           %y: memref<3x48x6x10xf16, 1>) {
    // CHECK-DAG: %[[SLOT:.*]] = llvm.mlir.constant(7 : i32) : i32
    // CHECK-DAG: %[[N:.*]] = llvm.mlir.constant(3 : i64) : i64
    // CHECK-DAG: %[[C:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK-DAG: %[[H:.*]] = llvm.mlir.constant(6 : i64) : i64
    // CHECK-DAG: %[[W:.*]] = llvm.mlir.constant(10 : i64) : i64
    // CHECK-DAG: %[[K:.*]] = llvm.mlir.constant(48 : i64) : i64
    // CHECK-DAG: %[[NW:.*]] = llvm.mlir.constant(4 : i64) : i64
    // CHECK-DAG: %[[KW:.*]] = llvm.mlir.constant(5 : i64) : i64
    // CHECK-DAG: %[[ALPHA:.*]] = llvm.mlir.constant(1.000000e-01 : f64) : f64
    // CHECK: %[[SPEC:.*]] = llvm.mlir.constant(3 : i64) : i64
    // CHECK-NEXT: llvm.call @wrap_winograd_conv_aot(%[[CTX]], %[[SLOT]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[N]], %[[C]], %[[H]], %[[W]], %[[K]], %[[NW]], %[[KW]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[ALPHA]], %[[SPEC]])
    hip.winograd_conv(%ctx) ins(%x, %w, %b : memref<3x16x6x10xf16, 1>,
                                memref<48x16x3x3xf16, 1>, memref<48xf16, 1>)
        outs(%y : memref<3x48x6x10xf16, 1>)
        {activation = "leaky_relu", alpha = 0.1 : f64, waves = 4 : i64,
         out_blocks = 5 : i64, full_transform = true, specialized = true,
         shape_class = true,
         hip.op_state_slot = 7 : i32}
    return
  }
}

// -----

module {
  // No bias: the bias argument is a null pointer. ReLU passes act 1, alpha 0.
  // CHECK-LABEL: llvm.func @winograd_no_bias_relu
  func.func @winograd_no_bias_relu(%ctx: !hip.context,
                                   %x: memref<1x16x6x10xf16, 1>,
                                   %w: memref<32x16x3x3xf16, 1>,
                                   %y: memref<1x32x6x10xf16, 1>) {
    // CHECK-DAG: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
    // CHECK-DAG: %[[NW:.*]] = llvm.mlir.constant(8 : i64) : i64
    // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0.000000e+00 : f64) : f64
    // CHECK: llvm.call @wrap_winograd_conv_aot(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[NULL]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[NW]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[ZERO]], %{{.*}})
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x6x10xf16, 1>,
                                memref<32x16x3x3xf16, 1>)
        outs(%y : memref<1x32x6x10xf16, 1>)
        {activation = "relu", alpha = 0.2 : f64, waves = 8 : i64,
         fold_at_end = true}
    return
  }
}

// -----

module {
  func.func @winograd_bad_filter(%ctx: !hip.context,
                                 %x: memref<1x16x8x8xf16, 1>,
                                 %w: memref<32x16x5x5xf16, 1>,
                                 %y: memref<1x32x8x8xf16, 1>) {
    // expected-error @+1 {{requires a 3x3 filter}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16, 1>,
                                memref<32x16x5x5xf16, 1>)
        outs(%y : memref<1x32x8x8xf16, 1>)
    return
  }
}

// -----

module {
  func.func @winograd_bad_config(%ctx: !hip.context,
                                 %x: memref<1x16x8x8xf16, 1>,
                                 %w: memref<32x16x3x3xf16, 1>,
                                 %y: memref<1x32x8x8xf16, 1>) {
    // expected-error @+1 {{requires out_blocks >= 1 and channel_split >= 1}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16, 1>,
                                memref<32x16x3x3xf16, 1>)
        outs(%y : memref<1x32x8x8xf16, 1>)
        {waves = 4 : i64, out_blocks = 0 : i64}
    return
  }
}

// -----

module {
  // A guarded conv whose input is a view of hip.get_pool lowers normally:
  // the pool has slack at both ends for the kernel's guard-byte reads.
  // CHECK-LABEL: llvm.func @winograd_guard_pool
  // CHECK: llvm.call @hipdnn_ep_get_pool_base
  // CHECK: llvm.call @wrap_winograd_conv_aot
  func.func @winograd_guard_pool(%ctx: !hip.context,
                                 %w: memref<32x16x3x3xf16>,
                                 %y: memref<1x32x8x8xf16>) {
    %size = arith.constant 2048 : index
    %off = arith.constant 0 : index
    %pool = hip.get_pool(%ctx, %size) : memref<?xi8>
    %x = memref.view %pool[%off][] : memref<?xi8> to memref<1x16x8x8xf16>
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16>,
                                memref<32x16x3x3xf16>)
        outs(%y : memref<1x32x8x8xf16>)
        {waves = 4 : i64, fold_at_end = true, input_guard_bytes = 16 : i64}
    return
  }
}

// -----

module {
  // A guarded conv whose input is not pooled (here a function argument)
  // could read unmapped memory, so the lowering rejects it.
  func.func @winograd_guard_unpooled(%ctx: !hip.context,
                                     %x: memref<1x16x8x8xf16>,
                                     %w: memref<32x16x3x3xf16>,
                                     %y: memref<1x32x8x8xf16>) {
    // expected-error @+1 {{must be a view of hip.get_pool}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf16>,
                                memref<32x16x3x3xf16>)
        outs(%y : memref<1x32x8x8xf16>)
        {waves = 4 : i64, fold_at_end = true, input_guard_bytes = 16 : i64}
    return
  }
}

// -----

module {
  // A residual calls wrap_winograd_conv_fused: the residual pointer after the
  // bias, then post_scale, post_act (1) and post_alpha after alpha, and
  // variants with bit 2 (RES) set.
  // CHECK-LABEL: llvm.func @winograd_residual
  func.func @winograd_residual(%ctx: !hip.context,
                               %x: memref<1x32x8x8xf16, 1>,
                               %w: memref<16x32x3x3xf16, 1>,
                               %b: memref<16xf16, 1>,
                               %r: memref<1x16x8x8xf16, 1>,
                               %y: memref<1x16x8x8xf16, 1>) {
    // CHECK-DAG: %[[SCALE:.*]] = llvm.mlir.constant(2.500000e-01 : f64) : f64
    // CHECK-DAG: %[[PALPHA:.*]] = llvm.mlir.constant(1.000000e-01 : f64) : f64
    // CHECK-DAG: %[[VAR:.*]] = llvm.mlir.constant(6 : i64) : i64
    // CHECK: llvm.call @wrap_winograd_conv_fused(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[SCALE]], %{{.*}}, %[[PALPHA]], %[[VAR]])
    // CHECK-NOT: wrap_winograd_conv_aot(
    hip.winograd_conv(%ctx) ins(%x, %w, %b : memref<1x32x8x8xf16, 1>,
                                memref<16x32x3x3xf16, 1>, memref<16xf16, 1>)
        residual(%r : memref<1x16x8x8xf16, 1>)
        outs(%y : memref<1x16x8x8xf16, 1>)
        {waves = 4 : i64, fold_at_end = true, shape_class = true,
         post_scale = 0.25 : f64, post_activation = "leaky_relu",
         post_alpha = 0.1 : f64}
    return
  }
}

// -----

module {
  func.func @winograd_residual_no_bias(%ctx: !hip.context,
                                       %x: memref<1x32x8x8xf16, 1>,
                                       %w: memref<16x32x3x3xf16, 1>,
                                       %r: memref<1x16x8x8xf16, 1>,
                                       %y: memref<1x16x8x8xf16, 1>) {
    // expected-error @+1 {{requires a bias with a residual}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x32x8x8xf16, 1>,
                                memref<16x32x3x3xf16, 1>)
        residual(%r : memref<1x16x8x8xf16, 1>)
        outs(%y : memref<1x16x8x8xf16, 1>)
    return
  }
}

// -----

module {
  func.func @winograd_residual_odd_w(%ctx: !hip.context,
                                     %x: memref<1x32x8x9xf16, 1>,
                                     %w: memref<16x32x3x3xf16, 1>,
                                     %b: memref<16xf16, 1>,
                                     %r: memref<1x16x8x9xf16, 1>,
                                     %y: memref<1x16x8x9xf16, 1>) {
    // expected-error @+1 {{requires even H, W and C and K % 16 == 0 with a residual}}
    hip.winograd_conv(%ctx) ins(%x, %w, %b : memref<1x32x8x9xf16, 1>,
                                memref<16x32x3x3xf16, 1>, memref<16xf16, 1>)
        residual(%r : memref<1x16x8x9xf16, 1>)
        outs(%y : memref<1x16x8x9xf16, 1>)
    return
  }
}

// -----

module {
  func.func @winograd_post_without_residual(%ctx: !hip.context,
                                            %x: memref<1x32x8x8xf16, 1>,
                                            %w: memref<16x32x3x3xf16, 1>,
                                            %y: memref<1x16x8x8xf16, 1>) {
    // expected-error @+1 {{post_scale and post_activation need a residual}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x32x8x8xf16, 1>,
                                memref<16x32x3x3xf16, 1>)
        outs(%y : memref<1x16x8x8xf16, 1>)
        {post_activation = "relu"}
    return
  }
}

// -----

// max(s, s * alpha) is a LeakyRelu only for alpha <= 1.
module {
  func.func @winograd_steep_leaky(%ctx: !hip.context,
                                  %x: memref<1x32x8x8xf16, 1>,
                                  %w: memref<16x32x3x3xf16, 1>,
                                  %y: memref<1x16x8x8xf16, 1>) {
    // expected-error @+1 {{requires a LeakyRelu slope of at most 1}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x32x8x8xf16, 1>,
                                memref<16x32x3x3xf16, 1>)
        outs(%y : memref<1x16x8x8xf16, 1>)
        {activation = "leaky_relu", alpha = 2.0 : f64}
    return
  }
}
