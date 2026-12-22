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

// -----

// A biased hip.gemm whose only consumer is a hip.geglu, directly or through an
// expand_shape that keeps the projection's last axis, becomes one
// hip.gemm_geglu. Transposes, a missing bias, K or H off the fused tile, and
// a projection with another consumer remain unchanged.

// CHECK-LABEL: func.func @expand_static
// CHECK-NOT: hip.gemm(
// CHECK-NOT: hip.geglu
// CHECK: %[[OUT:.*]] = tensor.collapse_shape %{{.*}} {{\[}}[0, 1], [2]] : tensor<2x16x128xf16> into tensor<32x128xf16>
// CHECK: %[[F:.*]] = hip.gemm_geglu(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<32x64xf16>, tensor<64x256xf16>, tensor<256xf16>) outs(%[[OUT]] : tensor<32x128xf16>) : tensor<32x128xf16>
// CHECK: %[[Y:.*]] = tensor.expand_shape %[[F]] {{\[}}[0, 1], [2]] output_shape [2, 16, 128] : tensor<32x128xf16> into tensor<2x16x128xf16>
// CHECK: return %[[Y]]
func.func @expand_static(%ctx: !hip.context, %x: tensor<2x16x64xf16>,
                         %w: tensor<64x256xf16>, %b: tensor<256xf16>)
    -> tensor<2x16x128xf16> {
  %a = tensor.collapse_shape %x [[0, 1], [2]]
      : tensor<2x16x64xf16> into tensor<32x64xf16>
  %e0 = tensor.empty() : tensor<32x256xf16>
  %p = hip.gemm(%ctx) ins(%a, %w, %b : tensor<32x64xf16>, tensor<64x256xf16>,
                          tensor<256xf16>)
      outs(%e0 : tensor<32x256xf16>) : tensor<32x256xf16>
  %q = tensor.expand_shape %p [[0, 1], [2]] output_shape [2, 16, 256]
      : tensor<32x256xf16> into tensor<2x16x256xf16>
  %e1 = tensor.empty() : tensor<2x16x128xf16>
  %y = hip.geglu(%ctx) ins(%q : tensor<2x16x256xf16>)
      outs(%e1 : tensor<2x16x128xf16>) : tensor<2x16x128xf16>
  return %y : tensor<2x16x128xf16>
}

// -----

// A dynamic row count, no expand_shape, and a shape query of the projection
// that is answered from the GEMM input.
// CHECK-LABEL: func.func @direct_dynamic
// CHECK-NOT: hip.gemm(
// CHECK-NOT: hip.geglu
// CHECK: %[[ROWS:.*]] = tensor.dim %[[A:.*]], %{{.*}} : tensor<?x32xf16>
// CHECK: hip.gemm_geglu(%{{.*}}) ins(%[[A]], %{{.*}}, %{{.*}} : tensor<?x32xf16>, tensor<32x128xf16>, tensor<128xf16>) outs(%{{.*}} : tensor<?x64xf16>) : tensor<?x64xf16>
// CHECK: return %{{.*}}, %[[ROWS]]
func.func @direct_dynamic(%ctx: !hip.context, %a: tensor<?x32xf16>,
                          %w: tensor<32x128xf16>, %b: tensor<128xf16>)
    -> (tensor<?x64xf16>, index) {
  %c0 = arith.constant 0 : index
  %m = tensor.dim %a, %c0 : tensor<?x32xf16>
  %e0 = tensor.empty(%m) : tensor<?x128xf16>
  %p = hip.gemm(%ctx) ins(%a, %w, %b : tensor<?x32xf16>, tensor<32x128xf16>,
                          tensor<128xf16>)
      outs(%e0 : tensor<?x128xf16>) : tensor<?x128xf16>
  %rows = tensor.dim %p, %c0 : tensor<?x128xf16>
  %e1 = tensor.empty(%m) : tensor<?x64xf16>
  %y = hip.geglu(%ctx) ins(%p : tensor<?x128xf16>)
      outs(%e1 : tensor<?x64xf16>) : tensor<?x64xf16>
  return %y, %rows : tensor<?x64xf16>, index
}

// -----

// CHECK-LABEL: func.func @transposed_weight
// CHECK: hip.gemm(
// CHECK: hip.geglu
// CHECK-NOT: hip.gemm_geglu
func.func @transposed_weight(%ctx: !hip.context, %a: tensor<32x64xf16>,
                             %w: tensor<256x64xf16>, %b: tensor<256xf16>)
    -> tensor<32x128xf16> {
  %e0 = tensor.empty() : tensor<32x256xf16>
  %p = hip.gemm(%ctx) ins(%a, %w, %b : tensor<32x64xf16>, tensor<256x64xf16>,
                          tensor<256xf16>)
      outs(%e0 : tensor<32x256xf16>) {transB = 1 : i64} : tensor<32x256xf16>
  %e1 = tensor.empty() : tensor<32x128xf16>
  %y = hip.geglu(%ctx) ins(%p : tensor<32x256xf16>)
      outs(%e1 : tensor<32x128xf16>) : tensor<32x128xf16>
  return %y : tensor<32x128xf16>
}

// -----

// CHECK-LABEL: func.func @no_bias
// CHECK: hip.gemm(
// CHECK: hip.geglu
// CHECK-NOT: hip.gemm_geglu
func.func @no_bias(%ctx: !hip.context, %a: tensor<32x64xf16>,
                   %w: tensor<64x256xf16>) -> tensor<32x128xf16> {
  %e0 = tensor.empty() : tensor<32x256xf16>
  %p = hip.gemm(%ctx) ins(%a, %w : tensor<32x64xf16>, tensor<64x256xf16>)
      outs(%e0 : tensor<32x256xf16>) : tensor<32x256xf16>
  %e1 = tensor.empty() : tensor<32x128xf16>
  %y = hip.geglu(%ctx) ins(%p : tensor<32x256xf16>)
      outs(%e1 : tensor<32x128xf16>) : tensor<32x128xf16>
  return %y : tensor<32x128xf16>
}

// -----

// K = 48 is not a multiple of the fused K tile.
// CHECK-LABEL: func.func @k_off_tile
// CHECK: hip.gemm(
// CHECK: hip.geglu
// CHECK-NOT: hip.gemm_geglu
func.func @k_off_tile(%ctx: !hip.context, %a: tensor<32x48xf16>,
                      %w: tensor<48x256xf16>, %b: tensor<256xf16>)
    -> tensor<32x128xf16> {
  %e0 = tensor.empty() : tensor<32x256xf16>
  %p = hip.gemm(%ctx) ins(%a, %w, %b : tensor<32x48xf16>, tensor<48x256xf16>,
                          tensor<256xf16>)
      outs(%e0 : tensor<32x256xf16>) : tensor<32x256xf16>
  %e1 = tensor.empty() : tensor<32x128xf16>
  %y = hip.geglu(%ctx) ins(%p : tensor<32x256xf16>)
      outs(%e1 : tensor<32x128xf16>) : tensor<32x128xf16>
  return %y : tensor<32x128xf16>
}

// -----

// CHECK-LABEL: func.func @shared_projection
// CHECK: hip.gemm(
// CHECK: hip.geglu
// CHECK-NOT: hip.gemm_geglu
func.func @shared_projection(%ctx: !hip.context, %a: tensor<32x64xf16>,
                             %w: tensor<64x256xf16>, %b: tensor<256xf16>)
    -> (tensor<32x128xf16>, tensor<32x256xf16>) {
  %e0 = tensor.empty() : tensor<32x256xf16>
  %p = hip.gemm(%ctx) ins(%a, %w, %b : tensor<32x64xf16>, tensor<64x256xf16>,
                          tensor<256xf16>)
      outs(%e0 : tensor<32x256xf16>) : tensor<32x256xf16>
  %e1 = tensor.empty() : tensor<32x128xf16>
  %y = hip.geglu(%ctx) ins(%p : tensor<32x256xf16>)
      outs(%e1 : tensor<32x128xf16>) : tensor<32x128xf16>
  return %y, %p : tensor<32x128xf16>, tensor<32x256xf16>
}
