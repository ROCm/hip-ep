// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --convert-hip-to-llvm -verify-diagnostics | FileCheck %s

// hip.winograd_conv calls wrap_winograd_conv with its op-state slot, the
// input, filter, bias and residual (null when absent) and output pointers,
// N, C, H, W, K, the configuration (waves, fold_at_end, full_transform), the
// activation as (act, alpha), the residual epilogue as (post_scale,
// post_act, post_alpha) and `shape_class`.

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
    // CHECK-DAG: %[[ALPHA:.*]] = llvm.mlir.constant(1.000000e-01 : f64) : f64
    // CHECK-DAG: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: %[[CLS:.*]] = llvm.mlir.constant(1 : i64) : i64
    // CHECK-NEXT: llvm.call @wrap_winograd_conv(%[[CTX]], %[[SLOT]], %{{.*}}, %{{.*}}, %{{.*}}, %[[NULL]], %{{.*}}, %[[N]], %[[C]], %[[H]], %[[W]], %[[K]], %[[NW]], %{{.*}}, %{{.*}}, %{{.*}}, %[[ALPHA]], %{{.*}}, %{{.*}}, %{{.*}}, %[[CLS]])
    hip.winograd_conv(%ctx) ins(%x, %w, %b : memref<3x16x6x10xf16, 1>,
                                memref<48x16x3x3xf16, 1>, memref<48xf16, 1>)
        outs(%y : memref<3x48x6x10xf16, 1>)
        {activation = "leaky_relu", alpha = 0.1 : f64, waves = 4 : i64,
         fold_at_end = true, shape_class = true, hip.op_state_slot = 7 : i32}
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
    // CHECK: llvm.call @wrap_winograd_conv(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[NULL]], %[[NULL]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[NW]], %{{.*}}, %{{.*}}, %{{.*}}, %[[ZERO]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}})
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
  // A guarded conv whose input is a view of hip.get_pool lowers normally:
  // the pool has slack at both ends for the kernel's guard-byte reads.
  // CHECK-LABEL: llvm.func @winograd_guard_pool
  // CHECK: llvm.call @hipdnn_ep_get_pool_base
  // CHECK: llvm.call @wrap_winograd_conv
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
  // A residual: its pointer after the bias, then post_scale, post_act (1)
  // and post_alpha after alpha.
  // CHECK-LABEL: llvm.func @winograd_residual
  // CHECK-NOT: llvm.mlir.zero
  func.func @winograd_residual(%ctx: !hip.context,
                               %x: memref<1x32x8x8xf16, 1>,
                               %w: memref<16x32x3x3xf16, 1>,
                               %b: memref<16xf16, 1>,
                               %r: memref<1x16x8x8xf16, 1>,
                               %y: memref<1x16x8x8xf16, 1>) {
    // CHECK-DAG: %[[SCALE:.*]] = llvm.mlir.constant(2.500000e-01 : f64) : f64
    // CHECK-DAG: %[[PALPHA:.*]] = llvm.mlir.constant(1.000000e-01 : f64) : f64
    // CHECK: llvm.call @wrap_winograd_conv(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[SCALE]], %{{.*}}, %[[PALPHA]], %{{.*}})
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
    // expected-error @+1 {{requires even H and W and K % 8 == 0 with a residual}}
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

// -----

module {
  // fp32: its own entry, without a configuration. No bias or residual: both
  // pointers are null.
  // CHECK-LABEL: llvm.func @winograd_f32
  // CHECK-SAME: (%[[CTX:arg0]]: !llvm.ptr,
  func.func @winograd_f32(%ctx: !hip.context,
                          %x: memref<1x16x6x10xf32, 1>,
                          %w: memref<33x16x3x3xf32, 1>,
                          %y: memref<1x33x6x10xf32, 1>) {
    // CHECK-DAG: %[[SLOT:.*]] = llvm.mlir.constant(5 : i32) : i32
    // CHECK-DAG: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
    // CHECK-DAG: %[[C:.*]] = llvm.mlir.constant(16 : i64) : i64
    // CHECK-DAG: %[[H:.*]] = llvm.mlir.constant(6 : i64) : i64
    // CHECK-DAG: %[[W:.*]] = llvm.mlir.constant(10 : i64) : i64
    // CHECK-DAG: %[[K:.*]] = llvm.mlir.constant(33 : i64) : i64
    // CHECK-DAG: %[[ALPHA:.*]] = llvm.mlir.constant(1.000000e-01 : f64) : f64
    // CHECK: llvm.call @wrap_winograd_conv_f32(%[[CTX]], %[[SLOT]], %{{.*}}, %{{.*}}, %[[NULL]], %[[NULL]], %{{.*}}, %{{[^,]*}}, %[[C]], %[[H]], %[[W]], %[[K]], %{{[^,]*}}, %[[ALPHA]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, f64, f64, i64, f64) -> i32
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x6x10xf32, 1>,
                                memref<33x16x3x3xf32, 1>)
        outs(%y : memref<1x33x6x10xf32, 1>)
        {activation = "leaky_relu", alpha = 0.1 : f64,
         hip.op_state_slot = 5 : i32}
    return
  }
}

// -----

module {
  // An fp32 residual needs no bias and any K.
  // CHECK-LABEL: llvm.func @winograd_f32_residual
  func.func @winograd_f32_residual(%ctx: !hip.context,
                                   %x: memref<1x16x8x8xf32, 1>,
                                   %w: memref<33x16x3x3xf32, 1>,
                                   %r: memref<1x33x8x8xf32, 1>,
                                   %y: memref<1x33x8x8xf32, 1>) {
    // CHECK-DAG: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
    // CHECK-DAG: %[[SCALE:.*]] = llvm.mlir.constant(2.500000e-01 : f64) : f64
    // CHECK-DAG: %[[PALPHA:.*]] = llvm.mlir.constant(1.250000e-01 : f64) : f64
    // CHECK: llvm.call @wrap_winograd_conv_f32(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[NULL]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[SCALE]], %{{[^,]*}}, %[[PALPHA]])
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>,
                                memref<33x16x3x3xf32, 1>)
        residual(%r : memref<1x33x8x8xf32, 1>)
        outs(%y : memref<1x33x8x8xf32, 1>)
        {activation = "relu", post_scale = 0.25 : f64,
         post_activation = "leaky_relu", post_alpha = 0.125 : f64}
    return
  }
}

// -----

module {
  func.func @winograd_f32_batch(%ctx: !hip.context, %x: memref<2x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<2x32x8x8xf32, 1>) {
    // expected-error @+1 {{requires N = 1, C % 8 == 0, even H and W, W >= 4 and H * W < 2^27 for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<2x16x8x8xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<2x32x8x8xf32, 1>)
    return
  }
}

// -----

module {
  func.func @winograd_f32_channels(%ctx: !hip.context, %x: memref<1x12x8x8xf32, 1>,
                    %w: memref<32x12x3x3xf32, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{requires N = 1, C % 8 == 0, even H and W, W >= 4 and H * W < 2^27 for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x12x8x8xf32, 1>, memref<32x12x3x3xf32, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
    return
  }
}

// -----

module {
  func.func @winograd_f32_odd(%ctx: !hip.context, %x: memref<1x16x8x9xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x9xf32, 1>) {
    // expected-error @+1 {{requires N = 1, C % 8 == 0, even H and W, W >= 4 and H * W < 2^27 for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x9xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x9xf32, 1>)
    return
  }
}

// -----

module {
  func.func @winograd_f32_narrow(%ctx: !hip.context, %x: memref<1x16x8x2xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x2xf32, 1>) {
    // expected-error @+1 {{requires N = 1, C % 8 == 0, even H and W, W >= 4 and H * W < 2^27 for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x2xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x2xf32, 1>)
    return
  }
}

// -----

// H * W = 2^27, the first size past the limit.
module {
  func.func @winograd_f32_image(%ctx: !hip.context, %x: memref<1x8x8192x16384xf32, 1>,
                    %w: memref<8x8x3x3xf32, 1>, %y: memref<1x8x8192x16384xf32, 1>) {
    // expected-error @+1 {{requires N = 1, C % 8 == 0, even H and W, W >= 4 and H * W < 2^27 for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x8x8192x16384xf32, 1>, memref<8x8x3x3xf32, 1>)
        outs(%y : memref<1x8x8192x16384xf32, 1>)
    return
  }
}

// -----

// H * W = 2^64 does not fit in int64.
module {
  func.func @winograd_f32_image_overflow(%ctx: !hip.context, %x: memref<1x8x4294967296x4294967296xf32, 1>,
                    %w: memref<8x8x3x3xf32, 1>, %y: memref<1x8x4294967296x4294967296xf32, 1>) {
    // expected-error @+1 {{requires N = 1, C % 8 == 0, even H and W, W >= 4 and H * W < 2^27 for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x8x4294967296x4294967296xf32, 1>, memref<8x8x3x3xf32, 1>)
        outs(%y : memref<1x8x4294967296x4294967296xf32, 1>)
    return
  }
}

// -----

module {
  func.func @winograd_f32_waves(%ctx: !hip.context, %x: memref<1x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{has no configuration, guard, layout or view attributes for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
        {waves = 4 : i64}
    return
  }
}

// -----

module {
  func.func @winograd_f32_guard(%ctx: !hip.context, %x: memref<1x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{has no configuration, guard, layout or view attributes for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
        {input_guard_bytes = 16 : i64}
    return
  }
}

// -----

module {
  func.func @winograd_f32_fold(%ctx: !hip.context, %x: memref<1x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{has no configuration, guard, layout or view attributes for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
        {fold_at_end = true}
    return
  }
}

// -----

module {
  func.func @winograd_f32_full(%ctx: !hip.context, %x: memref<1x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{has no configuration, guard, layout or view attributes for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
        {full_transform = true}
    return
  }
}

// -----

module {
  func.func @winograd_f32_class(%ctx: !hip.context, %x: memref<1x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{has no configuration, guard, layout or view attributes for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
        {shape_class = true}
    return
  }
}

// -----

module {
  func.func @winograd_f32_odd_class(%ctx: !hip.context, %x: memref<1x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{has no configuration, guard, layout or view attributes for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
        {odd_class = true}
    return
  }
}

// -----

module {
  func.func @winograd_f32_input_nhwc(%ctx: !hip.context, %x: memref<1x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{has no configuration, guard, layout or view attributes for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
        {input_nhwc = true}
    return
  }
}

// -----

module {
  func.func @winograd_f32_output_nhwc(%ctx: !hip.context, %x: memref<1x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{has no configuration, guard, layout or view attributes for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
        {output_nhwc = true}
    return
  }
}

// -----

module {
  func.func @winograd_f32_view(%ctx: !hip.context, %x: memref<1x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf32, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{has no configuration, guard, layout or view attributes for f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>, memref<32x16x3x3xf32, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
        {input_view = "up2"}
    return
  }
}

// -----

module {
  func.func @winograd_mixed_types(%ctx: !hip.context, %x: memref<1x16x8x8xf32, 1>,
                    %w: memref<32x16x3x3xf16, 1>, %y: memref<1x32x8x8xf32, 1>) {
    // expected-error @+1 {{requires input, weights and output of one element type, f16 or f32}}
    hip.winograd_conv(%ctx) ins(%x, %w : memref<1x16x8x8xf32, 1>, memref<32x16x3x3xf16, 1>)
        outs(%y : memref<1x32x8x8xf32, 1>)
    return
  }
}
