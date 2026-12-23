// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// RUN: hip-mlir-opt %s --split-input-file --hip-reshape-by-extents | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-reshape-by-extents \
// RUN:   --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" \
// RUN:   | FileCheck %s --check-prefix=BUF

// A dynamic reshape whose shape is assembled from scalars: a collapse to one
// dimension and an expansion sized by the scalars, so bufferization makes
// views rather than a shape buffer the host writes and reads back.
// CHECK-LABEL: func.func @assembled_extents(
// CHECK-SAME:    %[[X:.*]]: tensor<1x?x1x8192xf32>, %[[N:.*]]: i64
// CHECK:         %[[FLAT:.*]] = tensor.collapse_shape %[[X]] {{\[}}[0, 1, 2, 3]]
// CHECK-SAME:      tensor<1x?x1x8192xf32> into tensor<?xf32>
// CHECK:         %[[EXTENT:.*]] = arith.index_cast %[[N]] : i64 to index
// CHECK:         %[[R:.*]] = tensor.expand_shape %[[FLAT]] {{\[}}[0, 1, 2, 3]]
// CHECK-SAME:      output_shape [1, %[[EXTENT]], 4, 2048]
// CHECK-SAME:      tensor<?xf32> into tensor<1x?x4x2048xf32>
// CHECK-NOT:     tensor.reshape
// CHECK:         return %[[R]]
// BUF-LABEL: func.func @assembled_extents(
// BUF-NOT:     memref.alloc
// BUF-NOT:     memref.store
// BUF:         memref.collapse_shape
// BUF:         memref.expand_shape
// BUF-NOT:     memref.reshape
func.func @assembled_extents(%x: tensor<1x?x1x8192xf32>, %n: i64)
    -> tensor<1x?x4x2048xf32> {
  %c1 = arith.constant 1 : i64
  %c4 = arith.constant 4 : i64
  %c2048 = arith.constant 2048 : i64
  %shape = tensor.from_elements %c1, %n, %c4, %c2048 : tensor<4xi64>
  %r = tensor.reshape %x(%shape)
      : (tensor<1x?x1x8192xf32>, tensor<4xi64>) -> tensor<1x?x4x2048xf32>
  return %r : tensor<1x?x4x2048xf32>
}

// -----

// Index extents are used as they are; a static source is made dynamic before
// it expands to dynamic extents.
// CHECK-LABEL: func.func @index_extents_static_source(
// CHECK-SAME:    %[[X:.*]]: tensor<6x4xf32>, %[[A:.*]]: index, %[[B:.*]]: index
// CHECK:         %[[FLAT:.*]] = tensor.collapse_shape %[[X]] {{\[}}[0, 1]]
// CHECK:         %[[DYN:.*]] = tensor.cast %[[FLAT]] : tensor<24xf32> to tensor<?xf32>
// CHECK:         tensor.expand_shape %[[DYN]] {{\[}}[0, 1]] output_shape [%[[A]], %[[B]]]
// CHECK-SAME:      tensor<?xf32> into tensor<?x?xf32>
// BUF-LABEL: func.func @index_extents_static_source(
func.func @index_extents_static_source(%x: tensor<6x4xf32>, %a: index,
                                       %b: index) -> tensor<?x?xf32> {
  %shape = tensor.from_elements %a, %b : tensor<2xindex>
  %r = tensor.reshape %x(%shape)
      : (tensor<6x4xf32>, tensor<2xindex>) -> tensor<?x?xf32>
  return %r : tensor<?x?xf32>
}

// -----

// A one-dimensional result is the collapse itself.
// CHECK-LABEL: func.func @flatten(
// CHECK:         %[[FLAT:.*]] = tensor.collapse_shape %{{.*}} {{\[}}[0, 1]]
// CHECK-SAME:      tensor<?x8xf32> into tensor<?xf32>
// CHECK-NOT:     tensor.reshape
// CHECK:         return %[[FLAT]]
func.func @flatten(%x: tensor<?x8xf32>, %n: i64) -> tensor<?xf32> {
  %shape = tensor.from_elements %n : tensor<1xi64>
  %r = tensor.reshape %x(%shape)
      : (tensor<?x8xf32>, tensor<1xi64>) -> tensor<?xf32>
  return %r : tensor<?xf32>
}

// -----

// A static result keeps its reshape: its lowering reads no extent.
// CHECK-LABEL: func.func @static_result(
// CHECK:         tensor.reshape
// CHECK-NOT:     tensor.expand_shape
func.func @static_result(%x: tensor<2x8xf32>, %n: i64) -> tensor<4x4xf32> {
  %c4 = arith.constant 4 : i64
  %shape = tensor.from_elements %c4, %c4 : tensor<2xi64>
  %r = tensor.reshape %x(%shape)
      : (tensor<2x8xf32>, tensor<2xi64>) -> tensor<4x4xf32>
  return %r : tensor<4x4xf32>
}

// -----

// A shape that is not assembled from scalars keeps its reshape.
// CHECK-LABEL: func.func @shape_argument(
// CHECK:         tensor.reshape
// CHECK-NOT:     tensor.expand_shape
func.func @shape_argument(%x: tensor<?x8xf32>, %shape: tensor<2xi64>)
    -> tensor<?x4xf32> {
  %r = tensor.reshape %x(%shape)
      : (tensor<?x8xf32>, tensor<2xi64>) -> tensor<?x4xf32>
  return %r : tensor<?x4xf32>
}
