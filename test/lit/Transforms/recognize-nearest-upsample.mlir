// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-recognize-nearest-upsample replaces a chain of static reshapes,
// hip.expand broadcasts and hip.transposes that copies, for integer factors,
// result element (n, c, i, j) from input element (n, c, i / fi, j / fj) by
// one nearest hip.resize. It follows the elements through the chain, so the
// spelling of the chain does not matter.

// RUN: hip-mlir-opt --hip-recognize-nearest-upsample %s | FileCheck %s

// One axis at a time through a channels-last layout, as tf2onnx writes a 2x
// upsample: broadcast the rows, transpose, broadcast the columns, transpose
// back.

// CHECK-LABEL: func.func @rows_then_columns
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x4x3x5xf32>)
// CHECK-NEXT: %[[E:.*]] = tensor.empty() : tensor<1x4x6x10xf32>
// CHECK-NEXT: %[[Y:.*]] = hip.resize(%[[CTX]]) ins(%[[X]] : tensor<1x4x3x5xf32>) outs(%[[E]] : tensor<1x4x6x10xf32>) {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x4x6x10xf32>
// CHECK-NEXT: return %[[Y]] : tensor<1x4x6x10xf32>

func.func @rows_then_columns(%ctx: !hip.context, %x: tensor<1x4x3x5xf32>)
    -> tensor<1x4x6x10xf32> {
  %a = tensor.expand_shape %x [[0], [1], [2], [3, 4]] output_shape [1, 4, 3, 1, 5] : tensor<1x4x3x5xf32> into tensor<1x4x3x1x5xf32>
  %s0 = hip.constant {value = dense<[1, 4, 3, 2, 5]> : tensor<5xi64>} : tensor<5xi64>
  %e0 = tensor.empty() : tensor<1x4x3x2x5xf32>
  %b = hip.expand(%ctx) ins(%a, %s0 : tensor<1x4x3x1x5xf32>, tensor<5xi64>) outs(%e0 : tensor<1x4x3x2x5xf32>) : tensor<1x4x3x2x5xf32>
  %e1 = tensor.empty() : tensor<1x3x2x5x4xf32>
  %c = hip.transpose(%ctx) ins(%b : tensor<1x4x3x2x5xf32>) outs(%e1 : tensor<1x3x2x5x4xf32>) {perm = [0, 2, 3, 4, 1]} : tensor<1x3x2x5x4xf32>
  %d = tensor.collapse_shape %c [[0, 1, 2, 3, 4]] : tensor<1x3x2x5x4xf32> into tensor<120xf32>
  %f = tensor.expand_shape %d [[0, 1, 2, 3, 4]] output_shape [1, 6, 5, 1, 4] : tensor<120xf32> into tensor<1x6x5x1x4xf32>
  %s1 = hip.constant {value = dense<[1, 6, 5, 2, 4]> : tensor<5xi64>} : tensor<5xi64>
  %e2 = tensor.empty() : tensor<1x6x5x2x4xf32>
  %g = hip.expand(%ctx) ins(%f, %s1 : tensor<1x6x5x1x4xf32>, tensor<5xi64>) outs(%e2 : tensor<1x6x5x2x4xf32>) : tensor<1x6x5x2x4xf32>
  %h = tensor.collapse_shape %g [[0], [1], [2, 3], [4]] : tensor<1x6x5x2x4xf32> into tensor<1x6x10x4xf32>
  %e3 = tensor.empty() : tensor<1x4x6x10xf32>
  %y = hip.transpose(%ctx) ins(%h : tensor<1x6x10x4xf32>) outs(%e3 : tensor<1x4x6x10xf32>) {perm = [0, 3, 1, 2]} : tensor<1x4x6x10xf32>
  return %y : tensor<1x4x6x10xf32>
}

// Both axes with one broadcast, with different factors, in f16.

// CHECK-LABEL: func.func @one_broadcast
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x4x3x5xf16>)
// CHECK-NEXT: %[[E:.*]] = tensor.empty() : tensor<2x4x6x15xf16>
// CHECK-NEXT: %[[Y:.*]] = hip.resize(%[[CTX]]) ins(%[[X]] : tensor<2x4x3x5xf16>) outs(%[[E]] : tensor<2x4x6x15xf16>) {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<2x4x6x15xf16>
// CHECK-NEXT: return %[[Y]]

func.func @one_broadcast(%ctx: !hip.context, %x: tensor<2x4x3x5xf16>)
    -> tensor<2x4x6x15xf16> {
  %a = tensor.expand_shape %x [[0], [1], [2, 3], [4, 5]] output_shape [2, 4, 3, 1, 5, 1] : tensor<2x4x3x5xf16> into tensor<2x4x3x1x5x1xf16>
  %s = hip.constant {value = dense<[2, 4, 3, 2, 5, 3]> : tensor<6xi64>} : tensor<6xi64>
  %e = tensor.empty() : tensor<2x4x3x2x5x3xf16>
  %b = hip.expand(%ctx) ins(%a, %s : tensor<2x4x3x1x5x1xf16>, tensor<6xi64>) outs(%e : tensor<2x4x3x2x5x3xf16>) : tensor<2x4x3x2x5x3xf16>
  %y = tensor.collapse_shape %b [[0], [1], [2, 3], [4, 5]] : tensor<2x4x3x2x5x3xf16> into tensor<2x4x6x15xf16>
  return %y : tensor<2x4x6x15xf16>
}

// One spatial axis of a rank-3 tensor.

// CHECK-LABEL: func.func @one_axis
// CHECK: %[[Y:.*]] = hip.resize(%{{.*}}) ins(%{{.*}} : tensor<1x4x5xf32>) outs(%{{.*}} : tensor<1x4x10xf32>)
// CHECK-NEXT: return %[[Y]]

func.func @one_axis(%ctx: !hip.context, %x: tensor<1x4x5xf32>)
    -> tensor<1x4x10xf32> {
  %a = tensor.expand_shape %x [[0], [1], [2, 3]] output_shape [1, 4, 5, 1] : tensor<1x4x5xf32> into tensor<1x4x5x1xf32>
  %s = hip.constant {value = dense<[1, 4, 5, 2]> : tensor<4xi64>} : tensor<4xi64>
  %e = tensor.empty() : tensor<1x4x5x2xf32>
  %b = hip.expand(%ctx) ins(%a, %s : tensor<1x4x5x1xf32>, tensor<4xi64>) outs(%e : tensor<1x4x5x2xf32>) : tensor<1x4x5x2xf32>
  %y = tensor.collapse_shape %b [[0], [1], [2, 3]] : tensor<1x4x5x2xf32> into tensor<1x4x10xf32>
  return %y : tensor<1x4x10xf32>
}

// The chain starts with a transpose from channels-last that is not part of
// an upsample: only the run behind it is replaced.

// CHECK-LABEL: func.func @behind_a_transpose
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x3x5x4xf32>)
// CHECK: %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[X]] : tensor<1x3x5x4xf32>) outs(%{{.*}} : tensor<1x4x3x5xf32>) {perm = [0, 3, 1, 2]}
// CHECK-NOT: hip.expand
// CHECK: %[[Y:.*]] = hip.resize(%[[CTX]]) ins(%[[T]] : tensor<1x4x3x5xf32>) outs(%{{.*}} : tensor<1x4x6x10xf32>)
// CHECK-NEXT: return %[[Y]]

func.func @behind_a_transpose(%ctx: !hip.context, %x: tensor<1x3x5x4xf32>)
    -> tensor<1x4x6x10xf32> {
  %et = tensor.empty() : tensor<1x4x3x5xf32>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x3x5x4xf32>) outs(%et : tensor<1x4x3x5xf32>) {perm = [0, 3, 1, 2]} : tensor<1x4x3x5xf32>
  %a = tensor.expand_shape %t [[0], [1], [2, 3], [4, 5]] output_shape [1, 4, 3, 1, 5, 1] : tensor<1x4x3x5xf32> into tensor<1x4x3x1x5x1xf32>
  %s = hip.constant {value = dense<[1, 4, 3, 2, 5, 2]> : tensor<6xi64>} : tensor<6xi64>
  %e = tensor.empty() : tensor<1x4x3x2x5x2xf32>
  %b = hip.expand(%ctx) ins(%a, %s : tensor<1x4x3x1x5x1xf32>, tensor<6xi64>) outs(%e : tensor<1x4x3x2x5x2xf32>) : tensor<1x4x3x2x5x2xf32>
  %y = tensor.collapse_shape %b [[0], [1], [2, 3], [4, 5]] : tensor<1x4x3x2x5x2xf32> into tensor<1x4x6x10xf32>
  return %y : tensor<1x4x6x10xf32>
}

// A Tile repeats the whole axis: row i of the result is row i mod 3 of the
// input, not row i / 2, although the shapes are those of an upsample.

// CHECK-LABEL: func.func @tile_is_not_an_upsample
// CHECK-NOT: hip.resize
// CHECK: hip.expand
// CHECK: return

func.func @tile_is_not_an_upsample(%ctx: !hip.context, %x: tensor<1x4x3x5xf32>)
    -> tensor<1x4x6x5xf32> {
  %a = tensor.expand_shape %x [[0], [1], [2, 3], [4]] output_shape [1, 4, 1, 3, 5] : tensor<1x4x3x5xf32> into tensor<1x4x1x3x5xf32>
  %s = hip.constant {value = dense<[1, 4, 2, 3, 5]> : tensor<5xi64>} : tensor<5xi64>
  %e = tensor.empty() : tensor<1x4x2x3x5xf32>
  %b = hip.expand(%ctx) ins(%a, %s : tensor<1x4x1x3x5xf32>, tensor<5xi64>) outs(%e : tensor<1x4x2x3x5xf32>) : tensor<1x4x2x3x5xf32>
  %y = tensor.collapse_shape %b [[0], [1], [2, 3], [4]] : tensor<1x4x2x3x5xf32> into tensor<1x4x6x5xf32>
  return %y : tensor<1x4x6x5xf32>
}

// Repeating the channels changes the second axis, which a resize copies.

// CHECK-LABEL: func.func @channel_repeat_stays
// CHECK-NOT: hip.resize
// CHECK: hip.expand
// CHECK: return

func.func @channel_repeat_stays(%ctx: !hip.context, %x: tensor<1x4x3x5xf32>)
    -> tensor<1x8x3x5xf32> {
  %a = tensor.expand_shape %x [[0], [1, 2], [3], [4]] output_shape [1, 4, 1, 3, 5] : tensor<1x4x3x5xf32> into tensor<1x4x1x3x5xf32>
  %s = hip.constant {value = dense<[1, 4, 2, 3, 5]> : tensor<5xi64>} : tensor<5xi64>
  %e = tensor.empty() : tensor<1x4x2x3x5xf32>
  %b = hip.expand(%ctx) ins(%a, %s : tensor<1x4x1x3x5xf32>, tensor<5xi64>) outs(%e : tensor<1x4x2x3x5xf32>) : tensor<1x4x2x3x5xf32>
  %y = tensor.collapse_shape %b [[0], [1, 2], [3], [4]] : tensor<1x4x2x3x5xf32> into tensor<1x8x3x5xf32>
  return %y : tensor<1x8x3x5xf32>
}

// A broadcast of a unit axis alone repeats one element; it stays a
// hip.expand, which a kernel can read as a view.

// CHECK-LABEL: func.func @unit_axis_broadcast_stays
// CHECK-NOT: hip.resize
// CHECK: hip.expand
// CHECK: return

func.func @unit_axis_broadcast_stays(%ctx: !hip.context, %x: tensor<1x4x1x1xf32>)
    -> tensor<1x4x6x5xf32> {
  %s = hip.constant {value = dense<[1, 4, 6, 5]> : tensor<4xi64>} : tensor<4xi64>
  %e = tensor.empty() : tensor<1x4x6x5xf32>
  %y = hip.expand(%ctx) ins(%x, %s : tensor<1x4x1x1xf32>, tensor<4xi64>) outs(%e : tensor<1x4x6x5xf32>) : tensor<1x4x6x5xf32>
  return %y : tensor<1x4x6x5xf32>
}

// The broadcast has a second reader, so it would stay next to the resize.

// CHECK-LABEL: func.func @second_reader_stays
// CHECK-NOT: hip.resize
// CHECK: hip.expand
// CHECK: return

func.func @second_reader_stays(%ctx: !hip.context, %x: tensor<1x4x5xf32>)
    -> (tensor<1x4x10xf32>, tensor<1x4x5x2xf32>) {
  %a = tensor.expand_shape %x [[0], [1], [2, 3]] output_shape [1, 4, 5, 1] : tensor<1x4x5xf32> into tensor<1x4x5x1xf32>
  %s = hip.constant {value = dense<[1, 4, 5, 2]> : tensor<4xi64>} : tensor<4xi64>
  %e = tensor.empty() : tensor<1x4x5x2xf32>
  %b = hip.expand(%ctx) ins(%a, %s : tensor<1x4x5x1xf32>, tensor<4xi64>) outs(%e : tensor<1x4x5x2xf32>) : tensor<1x4x5x2xf32>
  %y = tensor.collapse_shape %b [[0], [1], [2, 3]] : tensor<1x4x5x2xf32> into tensor<1x4x10xf32>
  return %y, %b : tensor<1x4x10xf32>, tensor<1x4x5x2xf32>
}

// Integer data keeps its chain: the rewrite is limited to the float types.

// CHECK-LABEL: func.func @integer_stays
// CHECK-NOT: hip.resize
// CHECK: hip.expand
// CHECK: return

func.func @integer_stays(%ctx: !hip.context, %x: tensor<1x4x5xi64>)
    -> tensor<1x4x10xi64> {
  %a = tensor.expand_shape %x [[0], [1], [2, 3]] output_shape [1, 4, 5, 1] : tensor<1x4x5xi64> into tensor<1x4x5x1xi64>
  %s = hip.constant {value = dense<[1, 4, 5, 2]> : tensor<4xi64>} : tensor<4xi64>
  %e = tensor.empty() : tensor<1x4x5x2xi64>
  %b = hip.expand(%ctx) ins(%a, %s : tensor<1x4x5x1xi64>, tensor<4xi64>) outs(%e : tensor<1x4x5x2xi64>) : tensor<1x4x5x2xi64>
  %y = tensor.collapse_shape %b [[0], [1], [2, 3]] : tensor<1x4x5x2xi64> into tensor<1x4x10xi64>
  return %y : tensor<1x4x10xi64>
}
