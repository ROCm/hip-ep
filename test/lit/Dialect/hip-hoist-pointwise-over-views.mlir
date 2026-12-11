// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-hoist-pointwise-over-views moves a pointwise op whose other inputs are
// constant scalars above the single-use views between it and a gemm or
// convolution anchor. The views here are the DepthToSpace interleave and crop
// after a decomposed ConvTranspose. Once moved, the op runs in the anchor's
// epilogue: one kernel holds the conv, the op and the transpose.
//
// 1. leaky_relu over the interleave and crop: moved, then fused (the fusion
//    passes run on main_graph only).
// 2. max with a scalar, then leaky_relu: both move, in order.
// 3. A per-channel add is not a scalar operand: stays.
// 4. The crop has a second user: stays.
// 5. The crop keeps too little of the grid: stays.
// 6. The views start at a function argument, not an anchor: stays.
// 7. A cast would replay the views in another element type: stays.
// 8. The op and the transpose share one tensor.empty init: moved.
// 9. A function other than main_graph, which the fusion does not plan: stays.
// 10. A sigmoid over a crop of a matmul that needs split-K, which takes only
//     linear epilogue ops: stays.
// 11. An integer divide over a crop would also divide the dropped elements:
//     stays.
// 12. A swish over the interleave and crop: moved, as a leaky_relu is.
// ============================================================================

// RUN: hip-mlir-opt --split-input-file --hip-hoist-pointwise-over-views %s \
// RUN:   | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-hoist-pointwise-over-views \
// RUN:   --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor %s | FileCheck %s --check-prefix=FUSE

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[L:.*]] = hip.leaky_relu({{.*}}) ins(%[[C]] : tensor<1x32x9x9xf16>)
// CHECK: tensor.expand_shape %[[L]]
// CHECK: hip.transpose
// CHECK: tensor.collapse_shape
// CHECK: %[[R:.*]] = tensor.extract_slice
// CHECK-NOT: hip.leaky_relu
// CHECK: return %[[R]]

// FUSE-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// FUSE: hip.conv
// FUSE: hip.leaky_relu
// FUSE: hip.transpose
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.rocmlir
// FUSE-NOT: hip.rocmlir
// FUSE-NOT: hip.leaky_relu
// FUSE: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>)
    -> tensor<1x8x16x16xf16> {
  %w = hip.constant {value = dense<1.000000e+00> : tensor<32x8x2x2xf16>}
      : tensor<32x8x2x2xf16>
  %e = tensor.empty() : tensor<1x32x9x9xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x8x8xf16>, tensor<32x8x2x2xf16>)
      outs(%e : tensor<1x32x9x9xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [2, 2],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x32x9x9xf16>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]]
      output_shape [1, 2, 2, 8, 9, 9]
      : tensor<1x32x9x9xf16> into tensor<1x2x2x8x9x9xf16>
  %te = tensor.empty() : tensor<1x8x9x2x9x2xf16>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x8x9x9xf16>)
      outs(%te : tensor<1x8x9x2x9x2xf16>) {perm = [0, 3, 4, 1, 5, 2]}
      : tensor<1x8x9x2x9x2xf16>
  %g = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x8x9x2x9x2xf16> into tensor<1x8x18x18xf16>
  %r = tensor.extract_slice %g[0, 0, 1, 1] [1, 8, 16, 16] [1, 1, 1, 1]
      : tensor<1x8x18x18xf16> to tensor<1x8x16x16xf16>
  %le = tensor.empty() : tensor<1x8x16x16xf16>
  %l = hip.leaky_relu(%ctx) ins(%r : tensor<1x8x16x16xf16>)
      outs(%le : tensor<1x8x16x16xf16>) {alpha = 1.000000e-01 : f64}
      : tensor<1x8x16x16xf16>
  return %l : tensor<1x8x16x16xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[M:.*]] = hip.max({{.*}}) ins(%[[C]], %{{.*}} : tensor<1x32x9x9xf16>, tensor<f16>)
// CHECK: %[[L:.*]] = hip.leaky_relu({{.*}}) ins(%[[M]] : tensor<1x32x9x9xf16>)
// CHECK: tensor.expand_shape %[[L]]
// CHECK-NOT: hip.max
// CHECK-NOT: hip.leaky_relu
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>)
    -> tensor<1x8x16x16xf16> {
  %w = hip.constant {value = dense<1.000000e+00> : tensor<32x8x2x2xf16>}
      : tensor<32x8x2x2xf16>
  %z = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  %e = tensor.empty() : tensor<1x32x9x9xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x8x8xf16>, tensor<32x8x2x2xf16>)
      outs(%e : tensor<1x32x9x9xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [2, 2],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x32x9x9xf16>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]]
      output_shape [1, 2, 2, 8, 9, 9]
      : tensor<1x32x9x9xf16> into tensor<1x2x2x8x9x9xf16>
  %te = tensor.empty() : tensor<1x8x9x2x9x2xf16>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x8x9x9xf16>)
      outs(%te : tensor<1x8x9x2x9x2xf16>) {perm = [0, 3, 4, 1, 5, 2]}
      : tensor<1x8x9x2x9x2xf16>
  %g = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x8x9x2x9x2xf16> into tensor<1x8x18x18xf16>
  %r = tensor.extract_slice %g[0, 0, 1, 1] [1, 8, 16, 16] [1, 1, 1, 1]
      : tensor<1x8x18x18xf16> to tensor<1x8x16x16xf16>
  %me = tensor.empty() : tensor<1x8x16x16xf16>
  %m = hip.max(%ctx) ins(%r, %z : tensor<1x8x16x16xf16>, tensor<f16>)
      outs(%me : tensor<1x8x16x16xf16>) : tensor<1x8x16x16xf16>
  %le = tensor.empty() : tensor<1x8x16x16xf16>
  %l = hip.leaky_relu(%ctx) ins(%m : tensor<1x8x16x16xf16>)
      outs(%le : tensor<1x8x16x16xf16>) {alpha = 1.000000e-01 : f64}
      : tensor<1x8x16x16xf16>
  return %l : tensor<1x8x16x16xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: tensor.extract_slice
// CHECK: hip.add
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>,
                           %b: tensor<1x8x1x1xf16>) -> tensor<1x8x16x16xf16> {
  %w = hip.constant {value = dense<1.000000e+00> : tensor<32x8x2x2xf16>}
      : tensor<32x8x2x2xf16>
  %e = tensor.empty() : tensor<1x32x9x9xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x8x8xf16>, tensor<32x8x2x2xf16>)
      outs(%e : tensor<1x32x9x9xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [2, 2],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x32x9x9xf16>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]]
      output_shape [1, 2, 2, 8, 9, 9]
      : tensor<1x32x9x9xf16> into tensor<1x2x2x8x9x9xf16>
  %te = tensor.empty() : tensor<1x8x9x2x9x2xf16>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x8x9x9xf16>)
      outs(%te : tensor<1x8x9x2x9x2xf16>) {perm = [0, 3, 4, 1, 5, 2]}
      : tensor<1x8x9x2x9x2xf16>
  %g = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x8x9x2x9x2xf16> into tensor<1x8x18x18xf16>
  %r = tensor.extract_slice %g[0, 0, 1, 1] [1, 8, 16, 16] [1, 1, 1, 1]
      : tensor<1x8x18x18xf16> to tensor<1x8x16x16xf16>
  %ae = tensor.empty() : tensor<1x8x16x16xf16>
  %a = hip.add(%ctx) ins(%r, %b : tensor<1x8x16x16xf16>, tensor<1x8x1x1xf16>)
      outs(%ae : tensor<1x8x16x16xf16>) -> tensor<1x8x16x16xf16>
  return %a : tensor<1x8x16x16xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: tensor.extract_slice
// CHECK: hip.leaky_relu
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>)
    -> (tensor<1x8x16x16xf16>, tensor<1x8x16x16xf16>) {
  %w = hip.constant {value = dense<1.000000e+00> : tensor<32x8x2x2xf16>}
      : tensor<32x8x2x2xf16>
  %e = tensor.empty() : tensor<1x32x9x9xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x8x8xf16>, tensor<32x8x2x2xf16>)
      outs(%e : tensor<1x32x9x9xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [2, 2],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x32x9x9xf16>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]]
      output_shape [1, 2, 2, 8, 9, 9]
      : tensor<1x32x9x9xf16> into tensor<1x2x2x8x9x9xf16>
  %te = tensor.empty() : tensor<1x8x9x2x9x2xf16>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x8x9x9xf16>)
      outs(%te : tensor<1x8x9x2x9x2xf16>) {perm = [0, 3, 4, 1, 5, 2]}
      : tensor<1x8x9x2x9x2xf16>
  %g = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x8x9x2x9x2xf16> into tensor<1x8x18x18xf16>
  %r = tensor.extract_slice %g[0, 0, 1, 1] [1, 8, 16, 16] [1, 1, 1, 1]
      : tensor<1x8x18x18xf16> to tensor<1x8x16x16xf16>
  %le = tensor.empty() : tensor<1x8x16x16xf16>
  %l = hip.leaky_relu(%ctx) ins(%r : tensor<1x8x16x16xf16>)
      outs(%le : tensor<1x8x16x16xf16>) {alpha = 1.000000e-01 : f64}
      : tensor<1x8x16x16xf16>
  return %l, %r : tensor<1x8x16x16xf16>, tensor<1x8x16x16xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: tensor.extract_slice
// CHECK: hip.leaky_relu({{.*}}) ins(%{{.*}} : tensor<1x8x8x8xf16>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>)
    -> tensor<1x8x8x8xf16> {
  %w = hip.constant {value = dense<1.000000e+00> : tensor<32x8x2x2xf16>}
      : tensor<32x8x2x2xf16>
  %e = tensor.empty() : tensor<1x32x9x9xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x8x8xf16>, tensor<32x8x2x2xf16>)
      outs(%e : tensor<1x32x9x9xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [2, 2],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x32x9x9xf16>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]]
      output_shape [1, 2, 2, 8, 9, 9]
      : tensor<1x32x9x9xf16> into tensor<1x2x2x8x9x9xf16>
  %te = tensor.empty() : tensor<1x8x9x2x9x2xf16>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x8x9x9xf16>)
      outs(%te : tensor<1x8x9x2x9x2xf16>) {perm = [0, 3, 4, 1, 5, 2]}
      : tensor<1x8x9x2x9x2xf16>
  %g = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x8x9x2x9x2xf16> into tensor<1x8x18x18xf16>
  %r = tensor.extract_slice %g[0, 0, 1, 1] [1, 8, 8, 8] [1, 1, 1, 1]
      : tensor<1x8x18x18xf16> to tensor<1x8x8x8xf16>
  %le = tensor.empty() : tensor<1x8x8x8xf16>
  %l = hip.leaky_relu(%ctx) ins(%r : tensor<1x8x8x8xf16>)
      outs(%le : tensor<1x8x8x8xf16>) {alpha = 1.000000e-01 : f64}
      : tensor<1x8x8x8xf16>
  return %l : tensor<1x8x8x8xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.transpose
// CHECK: hip.leaky_relu({{.*}}) ins(%{{.*}} : tensor<1x8x16x16xf16>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x16x8x16xf16>)
    -> tensor<1x8x16x16xf16> {
  %te = tensor.empty() : tensor<1x8x16x16xf16>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x16x8x16xf16>)
      outs(%te : tensor<1x8x16x16xf16>) {perm = [0, 2, 1, 3]}
      : tensor<1x8x16x16xf16>
  %le = tensor.empty() : tensor<1x8x16x16xf16>
  %l = hip.leaky_relu(%ctx) ins(%t : tensor<1x8x16x16xf16>)
      outs(%le : tensor<1x8x16x16xf16>) {alpha = 1.000000e-01 : f64}
      : tensor<1x8x16x16xf16>
  return %l : tensor<1x8x16x16xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.transpose
// CHECK: hip.cast({{.*}}) ins(%{{.*}} : tensor<1x32x9x9xf16>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>)
    -> tensor<1x32x9x9xf32> {
  %w = hip.constant {value = dense<1.000000e+00> : tensor<32x8x2x2xf16>}
      : tensor<32x8x2x2xf16>
  %e = tensor.empty() : tensor<1x32x9x9xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x8x8xf16>, tensor<32x8x2x2xf16>)
      outs(%e : tensor<1x32x9x9xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [2, 2],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x32x9x9xf16>
  %te = tensor.empty() : tensor<1x32x9x9xf16>
  %t = hip.transpose(%ctx) ins(%c : tensor<1x32x9x9xf16>)
      outs(%te : tensor<1x32x9x9xf16>) {perm = [0, 1, 3, 2]}
      : tensor<1x32x9x9xf16>
  %fe = tensor.empty() : tensor<1x32x9x9xf32>
  %f = hip.cast(%ctx) ins(%t : tensor<1x32x9x9xf16>)
      outs(%fe : tensor<1x32x9x9xf32>) {to = 1 : i64} : tensor<1x32x9x9xf32>
  return %f : tensor<1x32x9x9xf32>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[L:.*]] = hip.leaky_relu({{.*}}) ins(%[[C]] :
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[L]] :
// CHECK: return %[[T]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>)
    -> tensor<1x32x9x9xf16> {
  %w = hip.constant {value = dense<1.000000e+00> : tensor<32x8x2x2xf16>}
      : tensor<32x8x2x2xf16>
  %e = tensor.empty() : tensor<1x32x9x9xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x8x8xf16>, tensor<32x8x2x2xf16>)
      outs(%e : tensor<1x32x9x9xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [2, 2],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x32x9x9xf16>
  %se = tensor.empty() : tensor<1x32x9x9xf16>
  %t = hip.transpose(%ctx) ins(%c : tensor<1x32x9x9xf16>)
      outs(%se : tensor<1x32x9x9xf16>) {perm = [0, 1, 3, 2]}
      : tensor<1x32x9x9xf16>
  %l = hip.leaky_relu(%ctx) ins(%t : tensor<1x32x9x9xf16>)
      outs(%se : tensor<1x32x9x9xf16>) {alpha = 1.000000e-01 : f64}
      : tensor<1x32x9x9xf16>
  return %l : tensor<1x32x9x9xf16>
}

// -----

// CHECK-LABEL: func.func @outlined
// CHECK: hip.transpose
// CHECK: hip.leaky_relu({{.*}}) ins(%{{.*}} : tensor<1x32x9x9xf16>)
// CHECK-NEXT: return
func.func @outlined(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>)
    -> tensor<1x32x9x9xf16> {
  %w = hip.constant {value = dense<1.000000e+00> : tensor<32x8x2x2xf16>}
      : tensor<32x8x2x2xf16>
  %e = tensor.empty() : tensor<1x32x9x9xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x8x8xf16>, tensor<32x8x2x2xf16>)
      outs(%e : tensor<1x32x9x9xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [2, 2],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x32x9x9xf16>
  %te = tensor.empty() : tensor<1x32x9x9xf16>
  %t = hip.transpose(%ctx) ins(%c : tensor<1x32x9x9xf16>)
      outs(%te : tensor<1x32x9x9xf16>) {perm = [0, 1, 3, 2]}
      : tensor<1x32x9x9xf16>
  %le = tensor.empty() : tensor<1x32x9x9xf16>
  %l = hip.leaky_relu(%ctx) ins(%t : tensor<1x32x9x9xf16>)
      outs(%le : tensor<1x32x9x9xf16>) {alpha = 1.000000e-01 : f64}
      : tensor<1x32x9x9xf16>
  return %l : tensor<1x32x9x9xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[M:.*]] = hip.matmul
// CHECK: %[[R:.*]] = tensor.extract_slice %[[M]]
// CHECK: hip.sigmoid({{.*}}) ins(%[[R]] : tensor<256x32xf16>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<384x2048xf16>,
                      %y: tensor<2048x32xf16>) -> tensor<256x32xf16> {
  %e = tensor.empty() : tensor<384x32xf16>
  %mm = hip.matmul(%ctx) ins(%x, %y : tensor<384x2048xf16>, tensor<2048x32xf16>)
      outs(%e : tensor<384x32xf16>) : tensor<384x32xf16>
  %r = tensor.extract_slice %mm[0, 0] [256, 32] [1, 1]
      : tensor<384x32xf16> to tensor<256x32xf16>
  %se = tensor.empty() : tensor<256x32xf16>
  %s = hip.sigmoid(%ctx) ins(%r : tensor<256x32xf16>)
      outs(%se : tensor<256x32xf16>) : tensor<256x32xf16>
  return %s : tensor<256x32xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[M:.*]] = hip.matmul
// CHECK: %[[R:.*]] = tensor.extract_slice %[[M]]
// CHECK: hip.div({{.*}}) ins(%{{.*}}, %[[R]] : tensor<i32>, tensor<2x4xi32>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<3x8xi32>,
                      %y: tensor<8x4xi32>) -> tensor<2x4xi32> {
  %e = tensor.empty() : tensor<3x4xi32>
  %mm = hip.matmul(%ctx) ins(%x, %y : tensor<3x8xi32>, tensor<8x4xi32>)
      outs(%e : tensor<3x4xi32>) : tensor<3x4xi32>
  %r = tensor.extract_slice %mm[0, 0] [2, 4] [1, 1]
      : tensor<3x4xi32> to tensor<2x4xi32>
  %one = hip.constant {value = dense<1> : tensor<i32>} : tensor<i32>
  %de = tensor.empty() : tensor<2x4xi32>
  %d = hip.div(%ctx) ins(%one, %r : tensor<i32>, tensor<2x4xi32>)
      outs(%de : tensor<2x4xi32>) : tensor<2x4xi32>
  return %d : tensor<2x4xi32>
}

// -----

// A hip.swish moves over the interleave and crop the same as a leaky_relu.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[S:.*]] = hip.swish({{.*}}) ins(%[[C]] : tensor<1x32x9x9xf16>)
// CHECK: tensor.expand_shape %[[S]]
// CHECK: hip.transpose
// CHECK: tensor.collapse_shape
// CHECK: %[[R:.*]] = tensor.extract_slice
// CHECK-NOT: hip.swish
// CHECK: return %[[R]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>)
    -> tensor<1x8x16x16xf16> {
  %w = hip.constant {value = dense<1.000000e+00> : tensor<32x8x2x2xf16>}
      : tensor<32x8x2x2xf16>
  %e = tensor.empty() : tensor<1x32x9x9xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x8x8xf16>, tensor<32x8x2x2xf16>)
      outs(%e : tensor<1x32x9x9xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [2, 2],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x32x9x9xf16>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]]
      output_shape [1, 2, 2, 8, 9, 9]
      : tensor<1x32x9x9xf16> into tensor<1x2x2x8x9x9xf16>
  %te = tensor.empty() : tensor<1x8x9x2x9x2xf16>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x8x9x9xf16>)
      outs(%te : tensor<1x8x9x2x9x2xf16>) {perm = [0, 3, 4, 1, 5, 2]}
      : tensor<1x8x9x2x9x2xf16>
  %g = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x8x9x2x9x2xf16> into tensor<1x8x18x18xf16>
  %r = tensor.extract_slice %g[0, 0, 1, 1] [1, 8, 16, 16] [1, 1, 1, 1]
      : tensor<1x8x18x18xf16> to tensor<1x8x16x16xf16>
  %se = tensor.empty() : tensor<1x8x16x16xf16>
  %sw = hip.swish(%ctx) ins(%r : tensor<1x8x16x16xf16>)
      outs(%se : tensor<1x8x16x16xf16>) {alpha = 1.702 : f64}
      : tensor<1x8x16x16xf16>
  return %sw : tensor<1x8x16x16xf16>
}
