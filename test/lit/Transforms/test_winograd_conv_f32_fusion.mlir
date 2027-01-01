// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// The fusions that keep an fp32 conv on rocMLIR: hip-winograd-conv leaves a
// conv alone when its rocMLIR kernel would take a pointwise op that the
// Winograd kernel cannot. The FUSE run shows it for each case: the fusion of
// the function without Winograd (hip-winograd-conv without f32).
//
// The tail of the conv, behind ops that only move elements:
//  1. LeakyRelu behind a DepthToSpace: it would run in the conv kernel. Direct.
//  2. A DepthToSpace that the function returns: the conv would store its result
//     through the transpose. Direct. A conv that reads the DepthToSpace loads
//     through it instead: nothing to lose. Winograd.
//  3. The DepthToSpace has a second reader: the op stays outside, the transpose
//     is as in 2. Direct.
//  4. A per-channel add behind the DepthToSpace: as 1. Direct.
//  5. DepthToSpace, a crop that keeps half, LeakyRelu: the LeakyRelu stays
//     outside, the transpose is as in 2. Direct. A crop that keeps most of it:
//     the LeakyRelu is hoisted over the crop. Direct.
//  6. ReLU, DepthToSpace, Sigmoid: the conv would take all three. Direct.
//  7. The same with a crop in front of the Sigmoid, which then stays outside;
//     the transpose is as in 2. Direct.
//  8. A residual add with fuse-residual off: a tail like any other. Direct.
//
// The producer of the input:
//  9. ReLU of a graph input for this conv alone: the conv would compute it.
//     Direct.
// 10. The ReLU has a second reader: it is stored anyway. Winograd.
// 11. ReLU behind a direct conv, whose kernel takes it. Winograd.
// 12. ReLU behind a Winograd conv with a second reader, which leaves it: the
//     second conv is direct. It is Winograd when the ReLU is in the epilogue.
// 13. Add with a second reader, then ReLU: one module, stored anyway. Winograd.
// 14. Add of two tensors, then ReLU: too many loads for a 3x3 conv. Winograd.
// 15. A per-channel scale, then ReLU: one full load, so the conv takes both at
//     64 filters. Direct. At 192 filters it reloads too often. Winograd.
// 16. x * sigmoid(x): one module with one input. Direct. (x / 2) * sigmoid(x):
//     two modules, and the second one loads two tensors. Winograd.
// 17. LeakyRelu behind a direct conv and a DepthToSpace, without and with a
//     crop (a decomposed ConvTranspose): the kernel of that conv computes the
//     LeakyRelu and stores its result. Winograd. Behind an upsample it stores
//     what the upsample reads, and only a direct conv reads through the
//     upsample. Direct. The WINO run shows the fusion with Winograd.
//
// More readers of the result, and what the two fusions can take:
// 18. SiLU written out (two readers, one module), and a Sigmoid next to a
//     returned result: a direct conv takes the op, but a result with two
//     readers is no tail. Winograd, by measurement.
// 19. An add with the result of a second direct conv, whose kernel takes it.
//     Winograd.
// 20. A per-tensor quantize behind the conv: it fuses. Direct.
// 21. A float mod: no rocMLIR kernel can hold it. Winograd.
// 22. A PRelu that the conv leaves outside (keepsPReluOutOfEpilogue). Winograd.
// 23. Such a PRelu between two convs: the second one takes it. Direct.
// 24. A dequantize in front of the conv alone: the conv reads the int8 values.
//     Direct. With a second reader, or at 256 filters (too many reloads), it
//     stays outside. Winograd.
// 25. An add that broadcasts the result to a batch of 2: rocMLIR cannot invert
//     the broadcast, so no conv takes it. Winograd.
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151 f32=true" | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151 f32=true fuse-residual=false" | FileCheck %s --check-prefix=NORES
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151" --hip-hoist-pointwise-over-views --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor | FileCheck %s --check-prefix=FUSE
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151 f32=true" --hip-hoist-pointwise-over-views --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor | FileCheck %s --check-prefix=WINO

// 1
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.leaky_relu
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.leaky_relu
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x128x128xf32> {
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<256x64x3x3xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  %eo = tensor.empty() : tensor<1x64x128x128xf32>
  %y = hip.leaky_relu(%ctx) ins(%v : tensor<1x64x128x128xf32>) outs(%eo : tensor<1x64x128x128xf32>) {alpha = 0.1 : f64} : tensor<1x64x128x128xf32>
  return %y : tensor<1x64x128x128xf32>
}

// -----

// 2
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.transpose
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.transpose
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x128x128xf32> {
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<256x64x3x3xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  return %v : tensor<1x64x128x128xf32>
}

// -----

// 2
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-COUNT-2: {{= hip\.[a-z_]+\(}}
// FUSE-NOT: {{= hip\.[a-z_]+\(}}
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x32x128x128xf32> {
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<256x64x3x3xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  %w1 = hip.constant {value = dense<0.5> : tensor<32x64x1x1xf32>} : tensor<32x64x1x1xf32>
  %e32 = tensor.empty() : tensor<1x32x128x128xf32>
  %y = hip.conv(%ctx) ins(%v, %w1 : tensor<1x64x128x128xf32>, tensor<32x64x1x1xf32>)
      outs(%e32 : tensor<1x32x128x128xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x128x128xf32>
  return %y : tensor<1x32x128x128xf32>
}

// -----

// 3
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.rocmlir(
// FUSE: hip.leaky_relu
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> (tensor<1x64x128x128xf32>, tensor<1x64x128x128xf32>) {
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<256x64x3x3xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  %eo = tensor.empty() : tensor<1x64x128x128xf32>
  %y = hip.leaky_relu(%ctx) ins(%v : tensor<1x64x128x128xf32>) outs(%eo : tensor<1x64x128x128xf32>) {alpha = 0.1 : f64} : tensor<1x64x128x128xf32>
  return %y, %v : tensor<1x64x128x128xf32>, tensor<1x64x128x128xf32>
}

// -----

// 4
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.add
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.add
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x128x128xf32> {
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<256x64x3x3xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  %eo = tensor.empty() : tensor<1x64x128x128xf32>
  %p = hip.constant {value = dense<0.5> : tensor<1x64x1x1xf32>} : tensor<1x64x1x1xf32>
  %y = hip.add(%ctx) ins(%v, %p : tensor<1x64x128x128xf32>, tensor<1x64x1x1xf32>) outs(%eo : tensor<1x64x128x128xf32>) -> tensor<1x64x128x128xf32>
  return %y : tensor<1x64x128x128xf32>
}

// -----

// 5
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.rocmlir(
// FUSE: hip.leaky_relu
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x64x128xf32> {
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<256x64x3x3xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %g = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  %v = tensor.extract_slice %g[0, 0, 0, 0] [1, 64, 64, 128] [1, 1, 1, 1]
      : tensor<1x64x128x128xf32> to tensor<1x64x64x128xf32>
  %eo = tensor.empty() : tensor<1x64x64x128xf32>
  %y = hip.leaky_relu(%ctx) ins(%v : tensor<1x64x64x128xf32>) outs(%eo : tensor<1x64x64x128xf32>) {alpha = 0.1 : f64} : tensor<1x64x64x128xf32>
  return %y : tensor<1x64x64x128xf32>
}

// -----

// 5, a small crop
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.leaky_relu
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.leaky_relu
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x120x128xf32> {
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<256x64x3x3xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %g = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  %v = tensor.extract_slice %g[0, 0, 0, 0] [1, 64, 120, 128] [1, 1, 1, 1]
      : tensor<1x64x128x128xf32> to tensor<1x64x120x128xf32>
  %eo = tensor.empty() : tensor<1x64x120x128xf32>
  %y = hip.leaky_relu(%ctx) ins(%v : tensor<1x64x120x128xf32>) outs(%eo : tensor<1x64x120x128xf32>) {alpha = 0.1 : f64} : tensor<1x64x120x128xf32>
  return %y : tensor<1x64x120x128xf32>
}

// -----

// 6
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.sigmoid
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.sigmoid
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x128x128xf32> {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<256x64x3x3xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %r = hip.max(%ctx) ins(%c, %zero : tensor<1x256x64x64xf32>, tensor<f32>) outs(%e256 : tensor<1x256x64x64xf32>) : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %r [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  %eo = tensor.empty() : tensor<1x64x128x128xf32>
  %y = hip.sigmoid(%ctx) ins(%v : tensor<1x64x128x128xf32>) outs(%eo : tensor<1x64x128x128xf32>) : tensor<1x64x128x128xf32>
  return %y : tensor<1x64x128x128xf32>
}

// -----

// 7
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.rocmlir(
// FUSE: hip.sigmoid
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x120x128xf32> {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<256x64x3x3xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %r = hip.max(%ctx) ins(%c, %zero : tensor<1x256x64x64xf32>, tensor<f32>) outs(%e256 : tensor<1x256x64x64xf32>) : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %r [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %g = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  %v = tensor.extract_slice %g[0, 0, 0, 0] [1, 64, 120, 128] [1, 1, 1, 1]
      : tensor<1x64x128x128xf32> to tensor<1x64x120x128xf32>
  %eo = tensor.empty() : tensor<1x64x120x128xf32>
  %y = hip.sigmoid(%ctx) ins(%v : tensor<1x64x120x128xf32>) outs(%eo : tensor<1x64x120x128xf32>) : tensor<1x64x120x128xf32>
  return %y : tensor<1x64x120x128xf32>
}

// -----

// 8
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.winograd_conv({{.*}} residual(
// NORES-LABEL: func.func @main_graph
// NORES-NOT: hip.winograd_conv
// NORES: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.add
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.add
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>, %r: tensor<1x256x64x64xf32>)
    -> tensor<1x256x64x64xf32> {
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<256x64x3x3xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %y = hip.add(%ctx) ins(%c, %r : tensor<1x256x64x64xf32>, tensor<1x256x64x64xf32>) outs(%e256 : tensor<1x256x64x64xf32>) -> tensor<1x256x64x64xf32>
  return %y : tensor<1x256x64x64xf32>
}

// -----

// 9
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.max
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.max
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x64x64xf32> {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %p = hip.max(%ctx) ins(%x, %zero : tensor<1x64x64x64xf32>, tensor<f32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  return %y : tensor<1x64x64x64xf32>
}

// -----

// 10
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.max
// FUSE: hip.rocmlir(
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> (tensor<1x64x64x64xf32>, tensor<1x64x64x64xf32>) {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %p = hip.max(%ctx) ins(%x, %zero : tensor<1x64x64x64xf32>, tensor<f32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  return %y, %p : tensor<1x64x64x64xf32>, tensor<1x64x64x64xf32>
}

// -----

// 11
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.conv
// CHECK: hip.max
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.max
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.max
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x64x64xf32> {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %w0 = hip.constant {value = dense<0.5> : tensor<64x64x1x1xf32>} : tensor<64x64x1x1xf32>
  %c = hip.conv(%ctx) ins(%x, %w0 : tensor<1x64x64x64xf32>, tensor<64x64x1x1xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  %p = hip.max(%ctx) ins(%c, %zero : tensor<1x64x64x64xf32>, tensor<f32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  return %y : tensor<1x64x64x64xf32>
}

// -----

// 12, the ReLU is not in the epilogue
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.winograd_conv
// CHECK: hip.max
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.max
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.max
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> (tensor<1x64x64x64xf32>, tensor<1x64x64x64xf32>) {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  %p = hip.max(%ctx) ins(%c, %zero : tensor<1x64x64x64xf32>, tensor<f32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w1 : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  return %y, %c : tensor<1x64x64x64xf32>, tensor<1x64x64x64xf32>
}

// -----

// 12, the ReLU is in the epilogue
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK-COUNT-2: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE-COUNT-2: {{= hip\.[a-z_]+\(}}
// FUSE-NOT: {{= hip\.[a-z_]+\(}}
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x64x64xf32> {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  %p = hip.max(%ctx) ins(%c, %zero : tensor<1x64x64x64xf32>, tensor<f32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w1 : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  return %y : tensor<1x64x64x64xf32>
}

// -----

// 13
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE-COUNT-2: hip.rocmlir(
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>, %r: tensor<1x64x64x64xf32>)
    -> (tensor<1x64x64x64xf32>, tensor<1x64x64x64xf32>) {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %a = hip.add(%ctx) ins(%x, %r : tensor<1x64x64x64xf32>, tensor<1x64x64x64xf32>) outs(%e64 : tensor<1x64x64x64xf32>) -> tensor<1x64x64x64xf32>
  %p = hip.max(%ctx) ins(%a, %zero : tensor<1x64x64x64xf32>, tensor<f32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  return %y, %a : tensor<1x64x64x64xf32>, tensor<1x64x64x64xf32>
}

// -----

// 14
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE-COUNT-2: hip.rocmlir(
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>, %r: tensor<1x64x64x64xf32>)
    -> tensor<1x64x64x64xf32> {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %a = hip.add(%ctx) ins(%x, %r : tensor<1x64x64x64xf32>, tensor<1x64x64x64xf32>) outs(%e64 : tensor<1x64x64x64xf32>) -> tensor<1x64x64x64xf32>
  %p = hip.max(%ctx) ins(%a, %zero : tensor<1x64x64x64xf32>, tensor<f32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  return %y : tensor<1x64x64x64xf32>
}

// -----

// 15, 64 filters
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.rocmlir(
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x64x64xf32> {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %s = hip.constant {value = dense<0.5> : tensor<1x64x1x1xf32>} : tensor<1x64x1x1xf32>
  %a = hip.mul(%ctx) ins(%x, %s : tensor<1x64x64x64xf32>, tensor<1x64x1x1xf32>) outs(%e64 : tensor<1x64x64x64xf32>) -> tensor<1x64x64x64xf32>
  %p = hip.max(%ctx) ins(%a, %zero : tensor<1x64x64x64xf32>, tensor<f32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  return %y : tensor<1x64x64x64xf32>
}

// -----

// 15, 192 filters
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE-COUNT-2: hip.rocmlir(
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x192x64x64xf32> {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %s = hip.constant {value = dense<0.5> : tensor<1x64x1x1xf32>} : tensor<1x64x1x1xf32>
  %a = hip.mul(%ctx) ins(%x, %s : tensor<1x64x64x64xf32>, tensor<1x64x1x1xf32>) outs(%e64 : tensor<1x64x64x64xf32>) -> tensor<1x64x64x64xf32>
  %p = hip.max(%ctx) ins(%a, %zero : tensor<1x64x64x64xf32>, tensor<f32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %e192 = tensor.empty() : tensor<1x192x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<192x64x3x3xf32>} : tensor<192x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x64x64xf32>, tensor<192x64x3x3xf32>)
      outs(%e192 : tensor<1x192x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x192x64x64xf32>
  return %y : tensor<1x192x64x64xf32>
}

// -----

// 16, one module
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.rocmlir(
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x64x64xf32> {
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %g = hip.sigmoid(%ctx) ins(%x : tensor<1x64x64x64xf32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %p = hip.mul(%ctx) ins(%x, %g : tensor<1x64x64x64xf32>, tensor<1x64x64x64xf32>) outs(%e64 : tensor<1x64x64x64xf32>) -> tensor<1x64x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  return %y : tensor<1x64x64x64xf32>
}

// -----

// 16, two modules
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.sigmoid
// FUSE-COUNT-2: hip.rocmlir(
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-3: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x64x64xf32> {
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<1x64x64x64xf32>, tensor<f32>) outs(%e64 : tensor<1x64x64x64xf32>) -> tensor<1x64x64x64xf32>
  %g = hip.sigmoid(%ctx) ins(%x : tensor<1x64x64x64xf32>) outs(%e64 : tensor<1x64x64x64xf32>) : tensor<1x64x64x64xf32>
  %p = hip.mul(%ctx) ins(%h, %g : tensor<1x64x64x64xf32>, tensor<1x64x64x64xf32>) outs(%e64 : tensor<1x64x64x64xf32>) -> tensor<1x64x64x64xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x64x64xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  return %y : tensor<1x64x64x64xf32>
}

// -----

// 17, no crop
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.leaky_relu
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.leaky_relu
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.leaky_relu
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-NOT: hip.leaky_relu
// WINO: hip.rocmlir(
// WINO-NOT: hip.leaky_relu
// WINO: hip.winograd_conv
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x128x128xf32> {
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w0 = hip.constant {value = dense<0.5> : tensor<256x64x1x1xf32>} : tensor<256x64x1x1xf32>
  %c = hip.conv(%ctx) ins(%x, %w0 : tensor<1x64x64x64xf32>, tensor<256x64x1x1xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  %e64 = tensor.empty() : tensor<1x64x128x128xf32>
  %p = hip.leaky_relu(%ctx) ins(%v : tensor<1x64x128x128xf32>) outs(%e64 : tensor<1x64x128x128xf32>) {alpha = 0.1 : f64} : tensor<1x64x128x128xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x128x128xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x128x128xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x128x128xf32>
  return %y : tensor<1x64x128x128xf32>
}

// -----

// 17, a crop
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.leaky_relu
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.leaky_relu
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.leaky_relu
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-NOT: hip.leaky_relu
// WINO: hip.rocmlir(
// WINO-NOT: hip.leaky_relu
// WINO: hip.winograd_conv
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x126x128xf32> {
  %e256 = tensor.empty() : tensor<1x256x64x64xf32>
  %w0 = hip.constant {value = dense<0.5> : tensor<256x64x1x1xf32>} : tensor<256x64x1x1xf32>
  %c = hip.conv(%ctx) ins(%x, %w0 : tensor<1x64x64x64xf32>, tensor<256x64x1x1xf32>)
      outs(%e256 : tensor<1x256x64x64xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf32>
  %s = tensor.expand_shape %c [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 64, 64]
      : tensor<1x256x64x64xf32> into tensor<1x2x2x64x64x64xf32>
  %et = tensor.empty() : tensor<1x64x64x2x64x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x2x64x64x64xf32>) outs(%et : tensor<1x64x64x2x64x2xf32>)
      {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x64x2x64x2xf32>
  %g = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x64x2x64x2xf32> into tensor<1x64x128x128xf32>
  %v = tensor.extract_slice %g[0, 0, 0, 0] [1, 64, 126, 128] [1, 1, 1, 1]
      : tensor<1x64x128x128xf32> to tensor<1x64x126x128xf32>
  %e64 = tensor.empty() : tensor<1x64x126x128xf32>
  %p = hip.leaky_relu(%ctx) ins(%v : tensor<1x64x126x128xf32>) outs(%e64 : tensor<1x64x126x128xf32>) {alpha = 0.1 : f64} : tensor<1x64x126x128xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x126x128xf32>, tensor<64x64x3x3xf32>)
      outs(%e64 : tensor<1x64x126x128xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x126x128xf32>
  return %y : tensor<1x64x126x128xf32>
}

// -----

// 17, an upsample
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: return
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.resize
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.resize
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x64x64xf32>)
    -> tensor<1x64x128x128xf32> {
  %e64 = tensor.empty() : tensor<1x64x64x64xf32>
  %w0 = hip.constant {value = dense<0.5> : tensor<64x64x1x1xf32>} : tensor<64x64x1x1xf32>
  %c = hip.conv(%ctx) ins(%x, %w0 : tensor<1x64x64x64xf32>, tensor<64x64x1x1xf32>)
      outs(%e64 : tensor<1x64x64x64xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x64x64xf32>
  %e128 = tensor.empty() : tensor<1x64x128x128xf32>
  %v = hip.resize(%ctx) ins(%c : tensor<1x64x64x64xf32>) outs(%e128 : tensor<1x64x128x128xf32>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x64x128x128xf32>
  %p = hip.leaky_relu(%ctx) ins(%v : tensor<1x64x128x128xf32>) outs(%e128 : tensor<1x64x128x128xf32>) {alpha = 0.1 : f64} : tensor<1x64x128x128xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x128x128xf32>, tensor<64x64x3x3xf32>)
      outs(%e128 : tensor<1x64x128x128xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x128x128xf32>
  return %y : tensor<1x64x128x128xf32>
}

// -----

// 18
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// CHECK: hip.sigmoid
// FUSE: hip.conv
// FUSE: hip.sigmoid
// FUSE: hip.mul
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.sigmoid
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.sigmoid
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x40x40xf32>)
    -> tensor<1x64x40x40xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x40x40xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x40x40xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x40x40xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x40x40xf32>
  %s = hip.sigmoid(%ctx) ins(%c : tensor<1x64x40x40xf32>) outs(%e : tensor<1x64x40x40xf32>) : tensor<1x64x40x40xf32>
  %y = hip.mul(%ctx) ins(%c, %s : tensor<1x64x40x40xf32>, tensor<1x64x40x40xf32>) outs(%e : tensor<1x64x40x40xf32>) -> tensor<1x64x40x40xf32>
  return %y : tensor<1x64x40x40xf32>
}

// -----

// 18
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// CHECK: hip.sigmoid
// FUSE: hip.conv
// FUSE: hip.sigmoid
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.sigmoid
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.sigmoid
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x40x40xf32>)
    -> (tensor<1x64x40x40xf32>, tensor<1x64x40x40xf32>) {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x40x40xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x40x40xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x40x40xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x40x40xf32>
  %s = hip.sigmoid(%ctx) ins(%c : tensor<1x64x40x40xf32>) outs(%e : tensor<1x64x40x40xf32>) : tensor<1x64x40x40xf32>
  return %s, %c : tensor<1x64x40x40xf32>, tensor<1x64x40x40xf32>
}

// -----

// 19
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.winograd_conv
// CHECK: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-COUNT-2: {{= hip\.[a-z_]+\(}}
// FUSE-NOT: {{= hip\.[a-z_]+\(}}
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-NOT: hip.add
// WINO: hip.winograd_conv
// WINO-NOT: hip.add
// WINO: hip.rocmlir(
// WINO-NOT: hip.add
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x40x40xf32>)
    -> (tensor<1x64x40x40xf32>, tensor<1x64x40x40xf32>) {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x40x40xf32>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x1x1xf32>} : tensor<64x64x1x1xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x40x40xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x40x40xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x40x40xf32>
  %d = hip.conv(%ctx) ins(%x, %w1 : tensor<1x64x40x40xf32>, tensor<64x64x1x1xf32>)
      outs(%e : tensor<1x64x40x40xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x40x40xf32>
  %y = hip.add(%ctx) ins(%c, %d : tensor<1x64x40x40xf32>, tensor<1x64x40x40xf32>) outs(%e : tensor<1x64x40x40xf32>) -> tensor<1x64x40x40xf32>
  return %y, %c : tensor<1x64x40x40xf32>, tensor<1x64x40x40xf32>
}

// -----

// 20
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE: hip.conv
// FUSE: hip.quantize_linear
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.quantize_linear
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.quantize_linear
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x40x40xf32>)
    -> tensor<1x64x40x40xi8> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x40x40xf32>
  %k = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x40x40xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x40x40xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x40x40xf32>
  %ei = tensor.empty() : tensor<1x64x40x40xi8>
  %y = hip.quantize_linear(%ctx) ins(%c, %k : tensor<1x64x40x40xf32>, tensor<f32>)
      outs(%ei : tensor<1x64x40x40xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x64x40x40xi8>
  return %y : tensor<1x64x40x40xi8>
}

// -----

// 21
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.rocmlir(
// FUSE: hip.mod
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x40x40xf32>, %m: tensor<1x64x40x40xf32>)
    -> tensor<1x64x40x40xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x40x40xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x40x40xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x40x40xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x40x40xf32>
  %y = hip.mod(%ctx) ins(%c, %m : tensor<1x64x40x40xf32>, tensor<1x64x40x40xf32>) outs(%e : tensor<1x64x40x40xf32>) {fmod = 1 : i64} : tensor<1x64x40x40xf32>
  return %y : tensor<1x64x40x40xf32>
}

// -----

// 22
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.rocmlir(
// FUSE: hip.prelu
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x40x40xf32>)
    -> tensor<1x64x40x40xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x40x40xf32>
  %k = hip.constant {value = dense<0.5> : tensor<1xf32>} : tensor<1xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x40x40xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x40x40xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x40x40xf32>
  %y = hip.prelu(%ctx) ins(%c, %k : tensor<1x64x40x40xf32>, tensor<1xf32>) outs(%e : tensor<1x64x40x40xf32>) : tensor<1x64x40x40xf32>
  return %y : tensor<1x64x40x40xf32>
}

// -----

// 23
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE: hip.prelu
// FUSE: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.prelu
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.prelu
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x256x32x32xf32>)
    -> tensor<1x64x32x32xf32> {
  %w1 = hip.constant {value = dense<0.5> : tensor<64x256x1x1xf32>} : tensor<64x256x1x1xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %k = hip.constant {value = dense<0.5> : tensor<1xf32>} : tensor<1xf32>
  %e = tensor.empty() : tensor<1x64x32x32xf32>
  %c = hip.conv(%ctx) ins(%x, %w1 : tensor<1x256x32x32xf32>, tensor<64x256x1x1xf32>)
      outs(%e : tensor<1x64x32x32xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf32>
  %p = hip.prelu(%ctx) ins(%c, %k : tensor<1x64x32x32xf32>, tensor<1xf32>) outs(%e : tensor<1x64x32x32xf32>) : tensor<1x64x32x32xf32>
  %y = hip.conv(%ctx) ins(%p, %w : tensor<1x64x32x32xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x32x32xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf32>
  return %y : tensor<1x64x32x32xf32>
}

// -----

// 24
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// FUSE: hip.dequantize_linear
// FUSE: hip.conv
// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.dequantize_linear
// FUSE: hip.rocmlir(
// FUSE-NOT: hip.dequantize_linear
// FUSE: return
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-1: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x40x40xi8>)
    -> tensor<1x64x40x40xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x40x40xf32>
  %k = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %a = hip.dequantize_linear(%ctx) ins(%x, %k : tensor<1x64x40x40xi8>, tensor<f32>)
      outs(%e : tensor<1x64x40x40xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<1x64x40x40xf32>
  %y = hip.conv(%ctx) ins(%a, %w : tensor<1x64x40x40xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x40x40xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x40x40xf32>
  return %y : tensor<1x64x40x40xf32>
}

// -----

// 24
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.dequantize_linear
// FUSE: hip.rocmlir(
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x40x40xi8>)
    -> (tensor<1x64x40x40xf32>, tensor<1x64x40x40xf32>) {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x40x40xf32>
  %k = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %a = hip.dequantize_linear(%ctx) ins(%x, %k : tensor<1x64x40x40xi8>, tensor<f32>)
      outs(%e : tensor<1x64x40x40xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<1x64x40x40xf32>
  %y = hip.conv(%ctx) ins(%a, %w : tensor<1x64x40x40xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x40x40xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x40x40xf32>
  return %y, %a : tensor<1x64x40x40xf32>, tensor<1x64x40x40xf32>
}

// -----

// 24
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.dequantize_linear
// FUSE: hip.rocmlir(
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x40x40xi8>)
    -> tensor<1x256x40x40xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x40x40xf32>
  %w2 = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf32>} : tensor<256x64x3x3xf32>
  %e2 = tensor.empty() : tensor<1x256x40x40xf32>
  %k = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %a = hip.dequantize_linear(%ctx) ins(%x, %k : tensor<1x64x40x40xi8>, tensor<f32>)
      outs(%e : tensor<1x64x40x40xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<1x64x40x40xf32>
  %y = hip.conv(%ctx) ins(%a, %w2 : tensor<1x64x40x40xf32>, tensor<256x64x3x3xf32>)
      outs(%e2 : tensor<1x256x40x40xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x40x40xf32>
  return %y : tensor<1x256x40x40xf32>
}

// -----

// 25
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// FUSE-LABEL: func.func @main_graph
// FUSE: hip.rocmlir(
// FUSE: hip.add
// WINO-LABEL: func.func @main_graph
// WINO-COUNT-2: {{= hip\.[a-z_]+\(}}
// WINO-NOT: {{= hip\.[a-z_]+\(}}
// WINO: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x40x40xf32>, %r: tensor<2x64x40x40xf32>)
    -> tensor<2x64x40x40xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x40x40xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x40x40xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x40x40xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x40x40xf32>
  %e2 = tensor.empty() : tensor<2x64x40x40xf32>
  %y = hip.add(%ctx) ins(%c, %r : tensor<1x64x40x40xf32>, tensor<2x64x40x40xf32>)
      outs(%e2 : tensor<2x64x40x40xf32>) -> tensor<2x64x40x40xf32>
  return %y : tensor<2x64x40x40xf32>
}
