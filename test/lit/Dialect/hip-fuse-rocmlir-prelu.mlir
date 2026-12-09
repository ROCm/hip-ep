// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A hip.prelu with a slope per channel is a pointwise op that lowers inside a
// rocMLIR kernel, so the fusion takes it into the epilogue of the convolution
// that produces its input, with the slope as a kernel argument, and a PRelu
// with no anchor next to it stays a HIP op.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion %s | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion \
// RUN:   --convert-hip-to-tosa %s | FileCheck %s --check-prefix=TOSA

// conv -> PRelu -> conv: the first kernel is conv + prelu.

// CHECK-LABEL: func.func @mlir_conv_prelu_{{[0-9]+}}
// CHECK-SAME: (%{{.*}}: tensor<1x8x16x16xf32>, %{{.*}}: tensor<16x8x3x3xf32>, %[[SLOPE:.*]]: tensor<16x1x1xf32>)
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[P:.*]] = hip.prelu(%{{.*}}) ins(%[[C]], %[[SLOPE]] : tensor<1x16x16x16xf32>, tensor<16x1x1xf32>)
// CHECK: return %[[P]]
// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x8x16x16xf32>, %[[W:.*]]: tensor<16x8x3x3xf32>, %[[S:.*]]: tensor<16x1x1xf32>,
// CHECK-NOT: hip.prelu
// CHECK: %[[A:.*]] = hip.rocmlir(%[[CTX]]) @mlir_conv_prelu_{{[0-9]+}} ins(%[[X]], %[[W]], %[[S]] :
// CHECK-NOT: hip.prelu
// CHECK: hip.rocmlir(%[[CTX]]) @mlir_conv_{{[0-9]+}} ins(%[[A]],
// CHECK: return

// TOSA-LABEL: func.func @mlir_conv_prelu_{{[0-9]+}}
// TOSA: %[[C:.*]] = tosa.transpose %{{.*}} perms([0, 3, 1, 2])
// TOSA: %[[SLOPE:.*]] = tosa.reshape %arg2
// TOSA: %[[SCALED:.*]] = tosa.mul %[[C]], %[[SLOPE]]
// TOSA: %[[NEG:.*]] = tosa.greater %{{.*}}, %[[C]]
// TOSA: %[[Y:.*]] = tosa.select %[[NEG]], %[[SCALED]], %[[C]]
// TOSA-NEXT: return %[[Y]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x16x16xf32>,
                      %w: tensor<16x8x3x3xf32>, %slope: tensor<16x1x1xf32>,
                      %w2: tensor<4x16x1x1xf32>) -> tensor<1x4x16x16xf32> {
  %e = tensor.empty() : tensor<1x16x16x16xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x16x16xf32>, tensor<16x8x3x3xf32>)
      outs(%e : tensor<1x16x16x16xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x16x16xf32>
  %ep = tensor.empty() : tensor<1x16x16x16xf32>
  %p = hip.prelu(%ctx) ins(%c, %slope : tensor<1x16x16x16xf32>, tensor<16x1x1xf32>)
      outs(%ep : tensor<1x16x16x16xf32>) : tensor<1x16x16x16xf32>
  %e2 = tensor.empty() : tensor<1x4x16x16xf32>
  %d = hip.conv(%ctx) ins(%p, %w2 : tensor<1x16x16x16xf32>, tensor<4x16x1x1xf32>)
      outs(%e2 : tensor<1x4x16x16xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x16x16xf32>
  return %d : tensor<1x4x16x16xf32>
}

// -----

// The PRelu of a residual sum: the Add and the PRelu both go into the
// epilogue of the convolution, in f16.

// CHECK-LABEL: func.func @mlir_conv_add_prelu_{{[0-9]+}}
// CHECK: hip.conv
// CHECK: hip.add
// CHECK: hip.prelu
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.prelu
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_add_prelu_{{[0-9]+}}
// CHECK-NOT: hip.prelu
// CHECK: return

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x16x16x16xf16>,
                      %w: tensor<16x16x3x3xf16>, %slope: tensor<1x16x1x1xf16>)
    -> tensor<1x16x16x16xf16> {
  %e = tensor.empty() : tensor<1x16x16x16xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x16x16xf16>, tensor<16x16x3x3xf16>)
      outs(%e : tensor<1x16x16x16xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x16x16xf16>
  %es = tensor.empty() : tensor<1x16x16x16xf16>
  %s = hip.add(%ctx) ins(%c, %x : tensor<1x16x16x16xf16>, tensor<1x16x16x16xf16>) outs(%es : tensor<1x16x16x16xf16>) -> tensor<1x16x16x16xf16>
  %ep = tensor.empty() : tensor<1x16x16x16xf16>
  %p = hip.prelu(%ctx) ins(%s, %slope : tensor<1x16x16x16xf16>, tensor<1x16x1x1xf16>)
      outs(%ep : tensor<1x16x16x16xf16>) : tensor<1x16x16x16xf16>
  return %p : tensor<1x16x16x16xf16>
}

// -----

// A PRelu alone, with no anchor to join and no second op to form a kernel
// with, stays a HIP op.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: hip.prelu
// CHECK: return

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x16x16x16xf32>,
                      %slope: tensor<16x1x1xf32>) -> tensor<1x16x16x16xf32> {
  %ep = tensor.empty() : tensor<1x16x16x16xf32>
  %p = hip.prelu(%ctx) ins(%x, %slope : tensor<1x16x16x16xf32>, tensor<16x1x1xf32>)
      outs(%ep : tensor<1x16x16x16xf32>) : tensor<1x16x16x16xf32>
  return %p : tensor<1x16x16x16xf32>
}
