// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// Complementary last-axis slices of one projection followed by an exact GELU
// gate become one hip.geglu. Different sources, non-complementary slices,
// approximate GELU, and shared intermediates remain unchanged.

// CHECK-LABEL: func.func @static_f16
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: hip.gelu
// CHECK-NOT: hip.mul
// CHECK: hip.geglu(%{{.*}}) ins(%{{.*}} : tensor<2x16x64xf16>) outs(%{{.*}} : tensor<2x16x32xf16>)
func.func @static_f16(%ctx: !hip.context, %projection: tensor<2x16x64xf16>)
    -> tensor<2x16x32xf16> {
  %value = tensor.extract_slice %projection[0, 0, 0] [2, 16, 32] [1, 1, 1]
      : tensor<2x16x64xf16> to tensor<2x16x32xf16>
  %gate = tensor.extract_slice %projection[0, 0, 32] [2, 16, 32] [1, 1, 1]
      : tensor<2x16x64xf16> to tensor<2x16x32xf16>
  %sqrt2 = hip.constant {value = dense<1.4140625> : tensor<f16>} : tensor<f16>
  %one = hip.constant {value = dense<1.0> : tensor<f16>} : tensor<f16>
  %half = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %ed = tensor.empty() : tensor<2x16x32xf16>
  %scaled = hip.div(%ctx) ins(%gate, %sqrt2 : tensor<2x16x32xf16>,
                              tensor<f16>)
      outs(%ed : tensor<2x16x32xf16>) : tensor<2x16x32xf16>
  %ee = tensor.empty() : tensor<2x16x32xf16>
  %erf = hip.erf(%ctx) ins(%scaled : tensor<2x16x32xf16>)
      outs(%ee : tensor<2x16x32xf16>) : tensor<2x16x32xf16>
  %ea = tensor.empty() : tensor<2x16x32xf16>
  %plus = hip.add(%ctx) ins(%erf, %one : tensor<2x16x32xf16>, tensor<f16>)
      outs(%ea : tensor<2x16x32xf16>) -> tensor<2x16x32xf16>
  %em = tensor.empty() : tensor<2x16x32xf16>
  %product = hip.mul(%ctx) ins(%gate, %plus : tensor<2x16x32xf16>,
                               tensor<2x16x32xf16>)
      outs(%em : tensor<2x16x32xf16>) -> tensor<2x16x32xf16>
  %eg = tensor.empty() : tensor<2x16x32xf16>
  %gelu = hip.mul(%ctx) ins(%product, %half : tensor<2x16x32xf16>,
                            tensor<f16>)
      outs(%eg : tensor<2x16x32xf16>) -> tensor<2x16x32xf16>
  %ey = tensor.empty() : tensor<2x16x32xf16>
  %y = hip.mul(%ctx) ins(%gelu, %value : tensor<2x16x32xf16>,
                         tensor<2x16x32xf16>)
      outs(%ey : tensor<2x16x32xf16>) -> tensor<2x16x32xf16>
  return %y : tensor<2x16x32xf16>
}

// -----

// CHECK-LABEL: func.func @dynamic_leading_f32
// CHECK: hip.geglu(%{{.*}}) ins(%{{.*}} : tensor<?x64xf32>) outs(%{{.*}} : tensor<?x32xf32>)
// CHECK-NOT: hip.gelu
func.func @dynamic_leading_f32(%ctx: !hip.context,
                               %projection: tensor<?x64xf32>)
    -> tensor<?x32xf32> {
  %c0 = arith.constant 0 : index
  %rows = tensor.dim %projection, %c0 : tensor<?x64xf32>
  %value = tensor.extract_slice %projection[0, 0] [%rows, 32] [1, 1]
      : tensor<?x64xf32> to tensor<?x32xf32>
  %gate = tensor.extract_slice %projection[0, 32] [%rows, 32] [1, 1]
      : tensor<?x64xf32> to tensor<?x32xf32>
  %eg = tensor.empty(%rows) : tensor<?x32xf32>
  %gelu = hip.gelu(%ctx) ins(%gate : tensor<?x32xf32>)
      outs(%eg : tensor<?x32xf32>) : tensor<?x32xf32>
  %ey = tensor.empty(%rows) : tensor<?x32xf32>
  %y = hip.mul(%ctx) ins(%value, %gelu : tensor<?x32xf32>, tensor<?x32xf32>)
      outs(%ey : tensor<?x32xf32>) -> tensor<?x32xf32>
  return %y : tensor<?x32xf32>
}

// -----

// CHECK-LABEL: func.func @different_sources
// CHECK-NOT: hip.geglu
// CHECK: hip.gelu
// CHECK: hip.mul
func.func @different_sources(%ctx: !hip.context, %p: tensor<8x64xf16>,
                             %q: tensor<8x64xf16>) -> tensor<8x32xf16> {
  %value = tensor.extract_slice %p[0, 0] [8, 32] [1, 1]
      : tensor<8x64xf16> to tensor<8x32xf16>
  %gate = tensor.extract_slice %q[0, 32] [8, 32] [1, 1]
      : tensor<8x64xf16> to tensor<8x32xf16>
  %eg = tensor.empty() : tensor<8x32xf16>
  %gelu = hip.gelu(%ctx) ins(%gate : tensor<8x32xf16>)
      outs(%eg : tensor<8x32xf16>) : tensor<8x32xf16>
  %ey = tensor.empty() : tensor<8x32xf16>
  %y = hip.mul(%ctx) ins(%value, %gelu : tensor<8x32xf16>, tensor<8x32xf16>)
      outs(%ey : tensor<8x32xf16>) -> tensor<8x32xf16>
  return %y : tensor<8x32xf16>
}

// -----

// CHECK-LABEL: func.func @approximate_gate
// CHECK-NOT: hip.geglu
// CHECK: hip.gelu
// CHECK-SAME: approximate = "tanh"
func.func @approximate_gate(%ctx: !hip.context, %p: tensor<8x64xf16>)
    -> tensor<8x32xf16> {
  %value = tensor.extract_slice %p[0, 0] [8, 32] [1, 1]
      : tensor<8x64xf16> to tensor<8x32xf16>
  %gate = tensor.extract_slice %p[0, 32] [8, 32] [1, 1]
      : tensor<8x64xf16> to tensor<8x32xf16>
  %eg = tensor.empty() : tensor<8x32xf16>
  %gelu = hip.gelu(%ctx) ins(%gate : tensor<8x32xf16>)
      outs(%eg : tensor<8x32xf16>) {approximate = "tanh"}
      : tensor<8x32xf16>
  %ey = tensor.empty() : tensor<8x32xf16>
  %y = hip.mul(%ctx) ins(%value, %gelu : tensor<8x32xf16>, tensor<8x32xf16>)
      outs(%ey : tensor<8x32xf16>) -> tensor<8x32xf16>
  return %y : tensor<8x32xf16>
}

// -----

// CHECK-LABEL: func.func @shared_gelu
// CHECK-NOT: hip.geglu
// CHECK: hip.gelu
func.func @shared_gelu(%ctx: !hip.context, %p: tensor<8x64xf16>)
    -> (tensor<8x32xf16>, tensor<8x32xf16>) {
  %value = tensor.extract_slice %p[0, 0] [8, 32] [1, 1]
      : tensor<8x64xf16> to tensor<8x32xf16>
  %gate = tensor.extract_slice %p[0, 32] [8, 32] [1, 1]
      : tensor<8x64xf16> to tensor<8x32xf16>
  %eg = tensor.empty() : tensor<8x32xf16>
  %gelu = hip.gelu(%ctx) ins(%gate : tensor<8x32xf16>)
      outs(%eg : tensor<8x32xf16>) : tensor<8x32xf16>
  %ey = tensor.empty() : tensor<8x32xf16>
  %y = hip.mul(%ctx) ins(%value, %gelu : tensor<8x32xf16>, tensor<8x32xf16>)
      outs(%ey : tensor<8x32xf16>) -> tensor<8x32xf16>
  return %y, %gelu : tensor<8x32xf16>, tensor<8x32xf16>
}
