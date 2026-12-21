// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The gate reads the rocMLIR tuning tables, which exist only in a build with
// rocMLIR.
// REQUIRES: hip_rocmlir

// The per-edge channels-last gate (HIPDNN_EP_ROCMLIR_CHANNELS_LAST unset or
// "auto"). conv0 -> conv1 -> conv2: at min-spatial 8 the pass stores both
// tensors between them NHWC (edge E0 = 1x16x4x8, edge E1 = 1x16x2x4), at 32
// only E0. conv2 is the only kernel whose input is 2x4 ("-H 2 "; miss-match
// writes spaces as underscores).
//  - Every key has a row: exactly the channels-last fusion.
//  - conv2's key has no row: E1 goes back to NCHW, conv1's key changes (it
//    now stores NCHW) and is looked up again in a second round; with a row
//    for it, E0 stays NHWC: exactly the fusion that rewrites only E0.
//  - The same miss per model: exactly the fusion without the pass.
//  - No row for any NHWC store: both edges NCHW after one round.
//  - conv1's second key also misses: E0 goes too, NCHW after two rounds.

// RUN: hip-mlir-opt "--test-hip-rocmlir-channels-last-gate=min-spatial=8 per-edge=true" \
// RUN:   %s -o %t.rows 2>&1 | FileCheck %s --check-prefix=ROWS
// RUN: hip-mlir-opt --hip-rocmlir-fusion="channels-last-min-spatial=8 channels-last-accel-types=f16" %s \
// RUN:   -o %t.both
// RUN: diff %t.rows %t.both

// RUN: hip-mlir-opt "--test-hip-rocmlir-channels-last-gate=min-spatial=8 per-edge=true miss-match=-H_2_" \
// RUN:   %s -o %t.mixed 2>&1 | FileCheck %s --check-prefix=MIXED
// RUN: hip-mlir-opt --hip-rocmlir-fusion="channels-last-min-spatial=32 channels-last-accel-types=f16" %s \
// RUN:   -o %t.e0
// RUN: diff %t.mixed %t.e0
// RUN: FileCheck %s --input-file=%t.mixed --check-prefix=KEPT
// RUN: not diff %t.e0 %t.both

// RUN: hip-mlir-opt "--test-hip-rocmlir-channels-last-gate=min-spatial=8 miss-match=-H_2_ check-all=true" \
// RUN:   %s -o %t.model 2>&1 | FileCheck %s --check-prefix=MODEL
// RUN: hip-mlir-opt --hip-rocmlir-fusion %s -o %t.nchw
// RUN: diff %t.model %t.nchw
// RUN: not diff %t.e0 %t.nchw

// RUN: hip-mlir-opt "--test-hip-rocmlir-channels-last-gate=min-spatial=8 per-edge=true miss-match=-O_N01GC" \
// RUN:   %s -o %t.stores 2>&1 | FileCheck %s --check-prefix=STORES
// RUN: diff %t.stores %t.nchw

// RUN: hip-mlir-opt "--test-hip-rocmlir-channels-last-gate=min-spatial=8 per-edge=true miss-match=-H_2_ miss-at=3" \
// RUN:   %s -o %t.cascade 2>&1 | FileCheck %s --check-prefix=CASCADE
// RUN: diff %t.cascade %t.nchw

// ROWS: channels-last gate: decision=nhwc changed=3 checked=3 missing=0 edges=2 kept=2 rounds=1

// MIXED: channels-last gate: decision=mixed changed=3 checked=4 missing=1 edges=2 kept=1 rounds=2
// MIXED-NEXT: no row: gfx1151{{.*}} -H 2 -W 4

// The kept edge: conv0 stores NHWC and conv1 loads it.
// KEPT: {perm = [0, 2, 3, 1]}
// KEPT: {perm = [0, 3, 1, 2]}

// MODEL: channels-last gate: decision=nchw changed=3 checked=3 missing=1 edges=2 kept=0 rounds=1

// STORES: channels-last gate: decision=nchw changed=3 checked=3 missing=2 edges=2 kept=0 rounds=1

// CASCADE: channels-last gate: decision=nchw changed=3 checked=4 missing=2 edges=2 kept=0 rounds=2

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>,
                      %w2: tensor<16x16x3x3xf16>, %b2: tensor<16xf16>)
    -> tensor<1x16x2x4xf16> {
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x8x4x8xf16>,
                                          tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x2x4xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x16x4x8xf16>,
                                          tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x2x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [2, 2]} : tensor<1x16x2x4xf16>
  %e2 = tensor.empty() : tensor<1x16x2x4xf16>
  %c2 = hip.conv(%ctx) ins(%c1, %w2, %b2 : tensor<1x16x2x4xf16>,
                                          tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e2 : tensor<1x16x2x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x2x4xf16>
  return %c2 : tensor<1x16x2x4xf16>
}
