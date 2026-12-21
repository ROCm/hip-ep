// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The gate reads the rocMLIR tuning tables, which exist only in a build with
// rocMLIR.
// REQUIRES: hip_rocmlir

// The no-row gate of hip-rocmlir-channels-last (HIPDNN_EP_ROCMLIR_CHANNELS_LAST
// unset or "auto"). The pass changes two kernels here: the producer stores the
// tensor between the convs NHWC and the reader loads it. The test table has a
// row for every key except the miss-at'th one looked up.
//  - Every key has a row: the module is exactly the channels-last fusion.
//  - One key has no row: the module is exactly the fusion without the pass.
//  - The lookup stops at the first missing key, so a model that falls back
//    lowers one changed kernel, not all of them (first load); check-all looks
//    up every key.

// RUN: hip-mlir-opt --test-hip-rocmlir-channels-last-gate %s -o %t.rows 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ROWS
// RUN: FileCheck %s --input-file=%t.rows --check-prefix=NHWC
// RUN: hip-mlir-opt --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16" %s \
// RUN:   -o %t.nhwc
// RUN: diff %t.rows %t.nhwc

// RUN: hip-mlir-opt --test-hip-rocmlir-channels-last-gate=miss-at=1 %s \
// RUN:   -o %t.miss 2>&1 | FileCheck %s --check-prefix=MISS
// RUN: hip-mlir-opt --hip-rocmlir-fusion %s -o %t.nchw
// RUN: diff %t.miss %t.nchw

// RUN: hip-mlir-opt --test-hip-rocmlir-channels-last-gate=miss-at=0 %s \
// RUN:   -o %t.first 2>&1 | FileCheck %s --check-prefix=FIRST
// RUN: diff %t.first %t.nchw
// RUN: hip-mlir-opt "--test-hip-rocmlir-channels-last-gate=miss-at=0 check-all=true" \
// RUN:   %s -o %t.all 2>&1 | FileCheck %s --check-prefix=ALL
// RUN: diff %t.all %t.nchw

// ROWS: channels-last gate: decision=nhwc changed=2 checked=2 missing=0
// ROWS-NOT: no row:

// NHWC: {perm = [0, 2, 3, 1]}
// NHWC: {perm = [0, 3, 1, 2]}

// MISS: channels-last gate: decision=nchw changed=2 checked=2 missing=1
// MISS-NEXT: no row: gfx1151{{.*}}conv

// FIRST: channels-last gate: decision=nchw changed=2 checked=1 missing=1
// FIRST-NEXT: no row: gfx1151{{.*}}conv

// ALL: channels-last gate: decision=nchw changed=2 checked=2 missing=1

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x4x8xf16> {
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x8x4x8xf16>,
                                          tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x4x8xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x16x4x8xf16>,
                                          tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c1 : tensor<1x16x4x8xf16>
}
