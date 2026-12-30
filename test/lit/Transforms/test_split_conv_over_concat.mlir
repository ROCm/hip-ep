// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip-split-conv-over-concat: a conv that alone reads the channel
// concat of two tensors becomes one conv per tensor, each with its slice of
// the filter, and a hip.add; the concat goes away. The condition is
// structural: a two-piece concat whose pieces fill whole vector loads.
//
// Test cases:
// 1. insert_slice   - the importer's concat (insert_slice chain): split; the
//                     first conv has no bias, the second the bias
// 2. hip_concat     - a hip.concat on axis 1: split
// 3. upsample_second - the piece behind a hip.resize becomes the partial conv
// 4. three_pieces   - a three-input concat is left alone
// 5. two_readers    - a concat with a second reader is left alone
// 6. odd_channels   - a piece that does not fill whole vector loads: no split
// 7. winograd_form  - a conv the Winograd gate admits is split like any
//                     other; in front of hip-winograd-conv its partial conv
//                     gets a zero bias
// 8. pointwise_small - a 1x1 conv over few channels is split too: no size
//                     decides
// 9. derived        - a conv with the derived mark is left alone
// 10. linear_upsample - in front of hip-winograd-conv, a conv it takes whole
//                     is not split when the half that reads a linear resize
//                     would lose Winograd (a resize is a view it does not
//                     read); with view-read=linear the resize is a producer,
//                     both halves keep Winograd, and the conv is split
// 11. chained        - the result of one split conv is a piece of the next
//                     one's concat: both are split, and the second reads the
//                     sum that replaced the first
// 12. empty_piece   - a piece with zero channels: no split
// 13. no_output_channels - a conv with zero output channels: no split
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-split-conv-over-concat | FileCheck %s --check-prefixes=CHECK,PLAIN
// RUN: hip-mlir-opt %s --split-input-file --hip-split-conv-over-concat="winograd=true" | FileCheck %s --check-prefixes=CHECK,WINO
// RUN: hip-mlir-opt %s --split-input-file --hip-split-conv-over-concat="winograd=true view-read=linear" | FileCheck %s --check-prefixes=CHECK,LINEAR

// CHECK-LABEL: func.func @insert_slice
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<1x448x72x84xf16>, %[[B:[a-z0-9]+]]: tensor<1x256x72x84xf16>
// CHECK-NOT: tensor.insert_slice
// CHECK-DAG: %[[WA:.*]] = hip.constant {{.*}} : tensor<256x448x3x3xf16>
// CHECK-DAG: %[[WB:.*]] = hip.constant {{.*}} : tensor<256x256x3x3xf16>
// CHECK: %[[T:.*]] = hip.conv(%{{.*}}) ins(%[[A]], %[[WA]] : tensor<1x448x72x84xf16>, tensor<256x448x3x3xf16>) outs(%{{.*}} : tensor<1x256x72x84xf16>)
// CHECK: %[[Y0:.*]] = hip.conv(%{{.*}}) ins(%[[B]], %[[WB]], %{{.*}} : tensor<1x256x72x84xf16>, tensor<256x256x3x3xf16>, tensor<256xf16>) outs(%{{.*}} : tensor<1x256x72x84xf16>)
// CHECK: %[[Y:.*]] = hip.add(%{{.*}}) ins(%[[Y0]], %[[T]] :
// CHECK: hip.leaky_relu(%{{.*}}) ins(%[[Y]] :
func.func @insert_slice(%ctx: !hip.context, %a: tensor<1x448x72x84xf16>,
                        %b: tensor<1x256x72x84xf16>) -> tensor<1x256x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<256x704x3x3xf16>} : tensor<256x704x3x3xf16>
  %bias = hip.constant {value = dense<1.0> : tensor<256xf16>} : tensor<256xf16>
  %e = tensor.empty() : tensor<1x704x72x84xf16>
  %s0 = tensor.insert_slice %a into %e[0, 0, 0, 0] [1, 448, 72, 84] [1, 1, 1, 1]
      : tensor<1x448x72x84xf16> into tensor<1x704x72x84xf16>
  %s1 = tensor.insert_slice %b into %s0[0, 448, 0, 0] [1, 256, 72, 84] [1, 1, 1, 1]
      : tensor<1x256x72x84xf16> into tensor<1x704x72x84xf16>
  %i0 = tensor.empty() : tensor<1x256x72x84xf16>
  %c = hip.conv(%ctx) ins(%s1, %w, %bias : tensor<1x704x72x84xf16>,
      tensor<256x704x3x3xf16>, tensor<256xf16>) outs(%i0 : tensor<1x256x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x72x84xf16>
  %i1 = tensor.empty() : tensor<1x256x72x84xf16>
  %y = hip.leaky_relu(%ctx) ins(%c : tensor<1x256x72x84xf16>)
      outs(%i1 : tensor<1x256x72x84xf16>) {alpha = 0.1 : f64} : tensor<1x256x72x84xf16>
  return %y : tensor<1x256x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @hip_concat
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<1x448x72x84xf16>, %[[B:[a-z0-9]+]]: tensor<1x256x72x84xf16>
// CHECK-NOT: hip.concat
// CHECK: %[[T:.*]] = hip.conv(%{{.*}}) ins(%[[A]], %{{.*}} : tensor<1x448x72x84xf16>, tensor<256x448x1x1xf16>)
// CHECK: %[[Y0:.*]] = hip.conv(%{{.*}}) ins(%[[B]], %{{.*}} : tensor<1x256x72x84xf16>, tensor<256x256x1x1xf16>)
// CHECK: hip.add(%{{.*}}) ins(%[[Y0]], %[[T]] :
func.func @hip_concat(%ctx: !hip.context, %a: tensor<1x448x72x84xf16>,
                      %b: tensor<1x256x72x84xf16>) -> tensor<1x256x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<256x704x1x1xf16>} : tensor<256x704x1x1xf16>
  %e = tensor.empty() : tensor<1x704x72x84xf16>
  %s = hip.concat(%ctx) ins(%a, %b : tensor<1x448x72x84xf16>, tensor<1x256x72x84xf16>)
      outs(%e : tensor<1x704x72x84xf16>) {axis = 1 : i64} : tensor<1x704x72x84xf16>
  %i0 = tensor.empty() : tensor<1x256x72x84xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x704x72x84xf16>,
      tensor<256x704x1x1xf16>) outs(%i0 : tensor<1x256x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x72x84xf16>
  return %c : tensor<1x256x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @upsample_second
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<1x256x72x84xf16>, %[[D:[a-z0-9]+]]: tensor<1x448x36x42xf16>
// CHECK: %[[U:.*]] = hip.resize(%{{.*}}) ins(%[[D]]
// CHECK: %[[T:.*]] = hip.conv(%{{.*}}) ins(%[[U]], %{{.*}} : tensor<1x448x72x84xf16>, tensor<256x448x3x3xf16>)
// CHECK: %[[Y0:.*]] = hip.conv(%{{.*}}) ins(%[[A]], %{{.*}}, %{{.*}} : tensor<1x256x72x84xf16>, tensor<256x256x3x3xf16>, tensor<256xf16>)
// CHECK: hip.add(%{{.*}}) ins(%[[Y0]], %[[T]] :
func.func @upsample_second(%ctx: !hip.context, %a: tensor<1x256x72x84xf16>,
                           %d: tensor<1x448x36x42xf16>) -> tensor<1x256x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<256x704x3x3xf16>} : tensor<256x704x3x3xf16>
  %bias = hip.constant {value = dense<1.0> : tensor<256xf16>} : tensor<256xf16>
  %iu = tensor.empty() : tensor<1x448x72x84xf16>
  %u = hip.resize(%ctx) ins(%d : tensor<1x448x36x42xf16>)
      outs(%iu : tensor<1x448x72x84xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x448x72x84xf16>
  %e = tensor.empty() : tensor<1x704x72x84xf16>
  %s0 = tensor.insert_slice %a into %e[0, 0, 0, 0] [1, 256, 72, 84] [1, 1, 1, 1]
      : tensor<1x256x72x84xf16> into tensor<1x704x72x84xf16>
  %s1 = tensor.insert_slice %u into %s0[0, 256, 0, 0] [1, 448, 72, 84] [1, 1, 1, 1]
      : tensor<1x448x72x84xf16> into tensor<1x704x72x84xf16>
  %i0 = tensor.empty() : tensor<1x256x72x84xf16>
  %c = hip.conv(%ctx) ins(%s1, %w, %bias : tensor<1x704x72x84xf16>,
      tensor<256x704x3x3xf16>, tensor<256xf16>) outs(%i0 : tensor<1x256x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x72x84xf16>
  return %c : tensor<1x256x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @three_pieces
// CHECK-NOT: hip.add
// CHECK: hip.concat
// CHECK: hip.conv
func.func @three_pieces(%ctx: !hip.context, %a: tensor<1x256x72x84xf16>,
                        %b: tensor<1x256x72x84xf16>, %c3: tensor<1x192x72x84xf16>)
    -> tensor<1x256x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<256x704x3x3xf16>} : tensor<256x704x3x3xf16>
  %e = tensor.empty() : tensor<1x704x72x84xf16>
  %s = hip.concat(%ctx) ins(%a, %b, %c3 : tensor<1x256x72x84xf16>, tensor<1x256x72x84xf16>, tensor<1x192x72x84xf16>)
      outs(%e : tensor<1x704x72x84xf16>) {axis = 1 : i64} : tensor<1x704x72x84xf16>
  %i0 = tensor.empty() : tensor<1x256x72x84xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x704x72x84xf16>,
      tensor<256x704x3x3xf16>) outs(%i0 : tensor<1x256x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x72x84xf16>
  return %c : tensor<1x256x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @two_readers
// CHECK-NOT: hip.add
// CHECK: hip.concat
// CHECK: hip.conv
func.func @two_readers(%ctx: !hip.context, %a: tensor<1x448x72x84xf16>,
                       %b: tensor<1x256x72x84xf16>)
    -> (tensor<1x256x72x84xf16>, tensor<1x704x72x84xf16>) {
  %w = hip.constant {value = dense<0.5> : tensor<256x704x3x3xf16>} : tensor<256x704x3x3xf16>
  %e = tensor.empty() : tensor<1x704x72x84xf16>
  %s = hip.concat(%ctx) ins(%a, %b : tensor<1x448x72x84xf16>, tensor<1x256x72x84xf16>)
      outs(%e : tensor<1x704x72x84xf16>) {axis = 1 : i64} : tensor<1x704x72x84xf16>
  %i0 = tensor.empty() : tensor<1x256x72x84xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x704x72x84xf16>,
      tensor<256x704x3x3xf16>) outs(%i0 : tensor<1x256x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x72x84xf16>
  return %c, %s : tensor<1x256x72x84xf16>, tensor<1x704x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @odd_channels
// CHECK-NOT: hip.add
// CHECK: hip.conv
func.func @odd_channels(%ctx: !hip.context, %a: tensor<1x444x72x84xf16>,
                        %b: tensor<1x260x72x84xf16>) -> tensor<1x256x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<256x704x3x3xf16>} : tensor<256x704x3x3xf16>
  %e = tensor.empty() : tensor<1x704x72x84xf16>
  %s = hip.concat(%ctx) ins(%a, %b : tensor<1x444x72x84xf16>, tensor<1x260x72x84xf16>)
      outs(%e : tensor<1x704x72x84xf16>) {axis = 1 : i64} : tensor<1x704x72x84xf16>
  %i0 = tensor.empty() : tensor<1x256x72x84xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x704x72x84xf16>,
      tensor<256x704x3x3xf16>) outs(%i0 : tensor<1x256x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x72x84xf16>
  return %c : tensor<1x256x72x84xf16>
}

// -----

// 128 -> 48 channels at 64x64 is a shape the Winograd gate admits.
// CHECK-LABEL: func.func @winograd_form
// PLAIN-NOT: hip.concat
// PLAIN: %[[T:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x80x64x64xf16>, tensor<48x80x3x3xf16>)
// PLAIN: hip.add
// WINO-NOT: hip.concat
// WINO-DAG: %[[Z:.*]] = hip.constant {value = dense<0.000000e+00> : tensor<48xf16>} : tensor<48xf16>
// WINO: %[[T:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[Z]] : tensor<1x80x64x64xf16>, tensor<48x80x3x3xf16>, tensor<48xf16>)
// WINO: %[[Y0:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x48x64x64xf16>, tensor<48x48x3x3xf16>, tensor<48xf16>)
// WINO: hip.add(%{{.*}}) ins(%[[Y0]], %[[T]] :
func.func @winograd_form(%ctx: !hip.context, %a: tensor<1x80x64x64xf16>,
                         %b: tensor<1x48x64x64xf16>) -> tensor<1x48x64x64xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x128x3x3xf16>} : tensor<48x128x3x3xf16>
  %bias = hip.constant {value = dense<1.0> : tensor<48xf16>} : tensor<48xf16>
  %e = tensor.empty() : tensor<1x128x64x64xf16>
  %s = hip.concat(%ctx) ins(%a, %b : tensor<1x80x64x64xf16>, tensor<1x48x64x64xf16>)
      outs(%e : tensor<1x128x64x64xf16>) {axis = 1 : i64} : tensor<1x128x64x64xf16>
  %i0 = tensor.empty() : tensor<1x48x64x64xf16>
  %c = hip.conv(%ctx) ins(%s, %w, %bias : tensor<1x128x64x64xf16>,
      tensor<48x128x3x3xf16>, tensor<48xf16>) outs(%i0 : tensor<1x48x64x64xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x64x64xf16>
  return %c : tensor<1x48x64x64xf16>
}

// -----

// CHECK-LABEL: func.func @pointwise_small
// CHECK-NOT: hip.concat
// CHECK: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x16x72x84xf16>, tensor<16x16x1x1xf16>)
// CHECK: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x16x72x84xf16>, tensor<16x16x1x1xf16>)
// CHECK: hip.add
func.func @pointwise_small(%ctx: !hip.context, %a: tensor<1x16x72x84xf16>,
                           %b: tensor<1x16x72x84xf16>) -> tensor<1x16x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<16x32x1x1xf16>} : tensor<16x32x1x1xf16>
  %e = tensor.empty() : tensor<1x32x72x84xf16>
  %s = hip.concat(%ctx) ins(%a, %b : tensor<1x16x72x84xf16>, tensor<1x16x72x84xf16>)
      outs(%e : tensor<1x32x72x84xf16>) {axis = 1 : i64} : tensor<1x32x72x84xf16>
  %i0 = tensor.empty() : tensor<1x16x72x84xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x32x72x84xf16>,
      tensor<16x32x1x1xf16>) outs(%i0 : tensor<1x16x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x72x84xf16>
  return %c : tensor<1x16x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @derived
// CHECK: hip.concat
// CHECK-NOT: hip.add
// CHECK: return
func.func @derived(%ctx: !hip.context, %a: tensor<1x16x72x84xf16>,
                           %b: tensor<1x16x72x84xf16>) -> tensor<1x16x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<16x32x1x1xf16>} : tensor<16x32x1x1xf16>
  %e = tensor.empty() : tensor<1x32x72x84xf16>
  %s = hip.concat(%ctx) ins(%a, %b : tensor<1x16x72x84xf16>, tensor<1x16x72x84xf16>)
      outs(%e : tensor<1x32x72x84xf16>) {axis = 1 : i64} : tensor<1x32x72x84xf16>
  %i0 = tensor.empty() : tensor<1x16x72x84xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x32x72x84xf16>,
      tensor<16x32x1x1xf16>) outs(%i0 : tensor<1x16x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64, hip.fusion_derived} : tensor<1x16x72x84xf16>
  return %c : tensor<1x16x72x84xf16>
}

// -----

// 160 -> 96 channels at 96x96, a shape the Winograd gate admits whole and
// for each half; the second piece is a linear 2x resize.
// CHECK-LABEL: func.func @linear_upsample
// PLAIN-NOT: hip.concat
// PLAIN: hip.add
// WINO-NOT: hip.add
// WINO: hip.concat
// WINO: hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x160x96x96xf16>
// WINO-NOT: hip.add
// LINEAR-NOT: hip.concat
// LINEAR: hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x96x96x96xf16>, tensor<96x96x3x3xf16>, tensor<96xf16>)
// LINEAR: hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x64x96x96xf16>, tensor<96x64x3x3xf16>, tensor<96xf16>)
// LINEAR: hip.add
func.func @linear_upsample(%ctx: !hip.context, %a: tensor<1x64x96x96xf16>,
                           %d: tensor<1x96x48x48xf16>) -> tensor<1x96x96x96xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<96x160x3x3xf16>} : tensor<96x160x3x3xf16>
  %bias = hip.constant {value = dense<1.0> : tensor<96xf16>} : tensor<96xf16>
  %iu = tensor.empty() : tensor<1x96x96x96xf16>
  %u = hip.resize(%ctx) ins(%d : tensor<1x96x48x48xf16>)
      outs(%iu : tensor<1x96x96x96xf16>)
      {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64,
       scales = [1.0, 1.0, 2.0, 2.0]} : tensor<1x96x96x96xf16>
  %e = tensor.empty() : tensor<1x160x96x96xf16>
  %s = hip.concat(%ctx) ins(%a, %u : tensor<1x64x96x96xf16>, tensor<1x96x96x96xf16>)
      outs(%e : tensor<1x160x96x96xf16>) {axis = 1 : i64} : tensor<1x160x96x96xf16>
  %i0 = tensor.empty() : tensor<1x96x96x96xf16>
  %c = hip.conv(%ctx) ins(%s, %w, %bias : tensor<1x160x96x96xf16>,
      tensor<96x160x3x3xf16>, tensor<96xf16>) outs(%i0 : tensor<1x96x96x96xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x96x96xf16>
  return %c : tensor<1x96x96x96xf16>
}

// -----

// CHECK-LABEL: func.func @chained
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<1x16x24x32xf16>, %[[B:[a-z0-9]+]]: tensor<1x32x24x32xf16>, %[[C:[a-z0-9]+]]: tensor<1x48x24x32xf16>
// CHECK-NOT: hip.concat
// CHECK: %[[T1:.*]] = hip.conv(%{{.*}}) ins(%[[A]], %{{.*}} : tensor<1x16x24x32xf16>, tensor<64x16x1x1xf16>)
// CHECK: %[[L1:.*]] = hip.conv(%{{.*}}) ins(%[[B]], %{{.*}} : tensor<1x32x24x32xf16>, tensor<64x32x1x1xf16>)
// CHECK: %[[Y1:.*]] = hip.add(%{{.*}}) ins(%[[L1]], %[[T1]] :
// CHECK: %[[T2:.*]] = hip.conv(%{{.*}}) ins(%[[Y1]], %{{.*}} : tensor<1x64x24x32xf16>, tensor<16x64x1x1xf16>)
// CHECK: %[[L2:.*]] = hip.conv(%{{.*}}) ins(%[[C]], %{{.*}} : tensor<1x48x24x32xf16>, tensor<16x48x1x1xf16>)
// CHECK: %[[Y2:.*]] = hip.add(%{{.*}}) ins(%[[L2]], %[[T2]] :
// CHECK: return %[[Y2]]
func.func @chained(%ctx: !hip.context, %a: tensor<1x16x24x32xf16>,
                   %b: tensor<1x32x24x32xf16>, %c: tensor<1x48x24x32xf16>) -> tensor<1x16x24x32xf16> {
  %w1 = hip.constant {value = dense<0.5> : tensor<64x48x1x1xf16>} : tensor<64x48x1x1xf16>
  %e1 = tensor.empty() : tensor<1x48x24x32xf16>
  %k1 = hip.concat(%ctx) ins(%a, %b : tensor<1x16x24x32xf16>, tensor<1x32x24x32xf16>)
      outs(%e1 : tensor<1x48x24x32xf16>) {axis = 1 : i64} : tensor<1x48x24x32xf16>
  %i1 = tensor.empty() : tensor<1x64x24x32xf16>
  %y1 = hip.conv(%ctx) ins(%k1, %w1 : tensor<1x48x24x32xf16>, tensor<64x48x1x1xf16>)
      outs(%i1 : tensor<1x64x24x32xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x24x32xf16>
  %w2 = hip.constant {value = dense<0.25> : tensor<16x112x1x1xf16>} : tensor<16x112x1x1xf16>
  %e2 = tensor.empty() : tensor<1x112x24x32xf16>
  %k2 = hip.concat(%ctx) ins(%y1, %c : tensor<1x64x24x32xf16>, tensor<1x48x24x32xf16>)
      outs(%e2 : tensor<1x112x24x32xf16>) {axis = 1 : i64} : tensor<1x112x24x32xf16>
  %i2 = tensor.empty() : tensor<1x16x24x32xf16>
  %y2 = hip.conv(%ctx) ins(%k2, %w2 : tensor<1x112x24x32xf16>, tensor<16x112x1x1xf16>)
      outs(%i2 : tensor<1x16x24x32xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x24x32xf16>
  return %y2 : tensor<1x16x24x32xf16>
}

// -----

// A piece without channels: the conv is left alone, not split into itself and
// a conv that reads nothing.
// CHECK-LABEL: func.func @empty_piece
// CHECK: hip.concat
// CHECK: hip.conv
// CHECK-NOT: hip.conv
// CHECK-NOT: hip.add
// CHECK: return
func.func @empty_piece(%ctx: !hip.context, %a: tensor<1x16x16x16xf16>, %b: tensor<1x0x16x16xf16>) -> tensor<1x16x16x16xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<16x16x1x1xf16>} : tensor<16x16x1x1xf16>
  %e_k = tensor.empty() : tensor<1x16x16x16xf16>
  %k = hip.concat(%ctx) ins(%a, %b : tensor<1x16x16x16xf16>, tensor<1x0x16x16xf16>) outs(%e_k : tensor<1x16x16x16xf16>) {axis = 1 : i64} : tensor<1x16x16x16xf16>
  %e_c = tensor.empty() : tensor<1x16x16x16xf16>
  %c = hip.conv(%ctx) ins(%k, %w : tensor<1x16x16x16xf16>, tensor<16x16x1x1xf16>) outs(%e_c : tensor<1x16x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x16xf16>
  return %c : tensor<1x16x16x16xf16>
}

// -----

// A conv without output channels over a concat is left alone too.
// CHECK-LABEL: func.func @no_output_channels
// CHECK: hip.concat
// CHECK: hip.conv
// CHECK-NOT: hip.conv
// CHECK: return
func.func @no_output_channels(%ctx: !hip.context, %a: tensor<1x16x16x16xf16>, %b: tensor<1x16x16x16xf16>) -> tensor<1x0x16x16xf16> {
  %w = hip.constant {value = dense<> : tensor<0x32x1x1xf16>} : tensor<0x32x1x1xf16>
  %e_k = tensor.empty() : tensor<1x32x16x16xf16>
  %k = hip.concat(%ctx) ins(%a, %b : tensor<1x16x16x16xf16>, tensor<1x16x16x16xf16>) outs(%e_k : tensor<1x32x16x16xf16>) {axis = 1 : i64} : tensor<1x32x16x16xf16>
  %e_c = tensor.empty() : tensor<1x0x16x16xf16>
  %c = hip.conv(%ctx) ins(%k, %w : tensor<1x32x16x16xf16>, tensor<0x32x1x1xf16>) outs(%e_c : tensor<1x0x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x0x16x16xf16>
  return %c : tensor<1x0x16x16xf16>
}
