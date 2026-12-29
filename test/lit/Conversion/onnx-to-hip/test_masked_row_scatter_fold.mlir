// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

// The conversion requires a @main_graph entry function.
func.func @main_graph(%arg0: tensor<1xf16>) -> tensor<1xf16> {
  return %arg0 : tensor<1xf16>
}

// Two Expands of the mask and rank 2 features. The scatter consumes the
// logical Slice view, not the backing capacity retained for an empty mask.
// CHECK-LABEL: func.func @fold_rank2_features(
// CHECK-SAME:      %[[CTX:[^:]*]]: !hip.context, %[[DATA:[^:]*]]: tensor<?x?x8xf16>, %[[MASK:[^:]*]]: tensor<?x?xui8>, %[[FEATURES:[^:]*]]: tensor<?x8xf16>
// CHECK:           %[[ZERO:.*]] = hip.constant {{.*}}value = dense<0> : tensor<1xi64>
// CHECK:           %[[ROW_SHAPE:.*]] = tensor.from_elements %{{.*}}, %{{.*}} : tensor<2xi64>
// CHECK:           %[[ROW_MASK:.*]] = hip.expand(%[[CTX]]) ins(%[[MASK]], %[[ROW_SHAPE]] : tensor<?x?xui8>, tensor<2xi64>)
// CHECK-NOT:       hip.expand
// CHECK:           %[[NZ:.*]]:2 = hip.nonzero(%[[CTX]]) ins(%[[ROW_MASK]] : tensor<?x?xui8>) outs(%{{.*}}, %{{.*}} : tensor<2x?xi64>, tensor<i32>)
// CHECK:           %[[COORDS:.*]] = tensor.extract_slice %[[NZ]]#0
// CHECK:           %[[INDICES:.*]] = hip.transpose(%[[CTX]]) ins(%[[COORDS]] : tensor<2x?xi64>)
// CHECK:           %[[R:.*]] = tensor.dim %[[INDICES]], %{{.*}} : tensor<?x2xi64>
// CHECK:           %[[R_I64:.*]] = arith.index_cast %[[R]] : index to i64
// CHECK:           %[[COUNT:.*]] = tensor.from_elements %[[R_I64]] : tensor<1xi64>
// CHECK:           %[[BACKING:.*]] = hip.slice(%[[CTX]]) ins(%[[FEATURES]], %[[ZERO]], %[[COUNT]] : tensor<?x8xf16>, tensor<1xi64>, tensor<1xi64>) axes(%[[ZERO]] : tensor<1xi64>)
// CHECK:           %[[UPDATES:.*]] = tensor.extract_slice %[[BACKING]][0, 0] [%{{[^,]+}}, 8] [1, 1] : tensor<?x8xf16> to tensor<?x8xf16>
// CHECK:           %[[OUT:.*]] = hip.scatter_nd(%[[CTX]]) ins(%[[DATA]], %[[INDICES]], %[[UPDATES]] : tensor<?x?x8xf16>, tensor<?x2xi64>, tensor<?x8xf16>)
// CHECK:           return %[[OUT]] : tensor<?x?x8xf16>
func.func @fold_rank2_features(
    %data: tensor<?x?x8xf16>, %mask: tensor<?x?xui8>, %features: tensor<?x8xf16>
) -> tensor<?x?x8xf16> {
  %minus1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %zero = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %zero1 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %flat = "onnx.Reshape"(%features, %minus1) {allowzero = 0 : si64} : (tensor<?x8xf16>, tensor<1xi64>) -> tensor<?xf16>
  %m1 = "onnx.Unsqueeze"(%mask, %minus1) : (tensor<?x?xui8>, tensor<1xi64>) -> tensor<?x?x1xui8>
  %shape = "onnx.Shape"(%data) {start = 0 : si64} : (tensor<?x?x8xf16>) -> tensor<3xi64>
  %e0 = "onnx.Expand"(%m1, %shape) : (tensor<?x?x1xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %e1 = "onnx.Expand"(%e0, %shape) : (tensor<?x?x?xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %nz = "onnx.NonZero"(%e1) : (tensor<?x?x?xui8>) -> tensor<3x?xi64>
  %idx = "onnx.Transpose"(%nz) {perm = [1, 0]} : (tensor<3x?xi64>) -> tensor<?x3xi64>
  %idx_shape = "onnx.Shape"(%idx) {start = 0 : si64} : (tensor<?x3xi64>) -> tensor<2xi64>
  %n = "onnx.Gather"(%idx_shape, %zero) {axis = 0 : si64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  %n1 = "onnx.Unsqueeze"(%n, %zero1) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %upd = "onnx.Slice"(%flat, %zero1, %n1, %zero1) : (tensor<?xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf16>
  %r = "onnx.ScatterND"(%data, %idx, %upd) {reduction = "none"} : (tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>) -> tensor<?x?x8xf16>
  return %r : tensor<?x?x8xf16>
}

// One Expand, and rank 3 features whose [-1, H] Reshape lost the static H.
// CHECK-LABEL: func.func @fold_rank3_features(
// CHECK-SAME:      %[[CTX:[^:]*]]: !hip.context, %[[DATA:[^:]*]]: tensor<?x?x8xf16>, %[[MASK:[^:]*]]: tensor<?x?xui8>, %[[FEATURES:[^:]*]]: tensor<?x?x8xf16>
// CHECK:           %[[ZERO:.*]] = hip.constant {{.*}}value = dense<0> : tensor<1xi64>
// CHECK:           %[[ROW_SHAPE:.*]] = tensor.from_elements %{{.*}}, %{{.*}} : tensor<2xi64>
// CHECK:           %[[ROW_MASK:.*]] = hip.expand(%[[CTX]]) ins(%[[MASK]], %[[ROW_SHAPE]] : tensor<?x?xui8>, tensor<2xi64>)
// CHECK-NOT:       hip.expand
// CHECK:           %[[NZ:.*]]:2 = hip.nonzero(%[[CTX]]) ins(%[[ROW_MASK]] : tensor<?x?xui8>) outs(%{{.*}}, %{{.*}} : tensor<2x?xi64>, tensor<i32>)
// CHECK:           %[[COORDS:.*]] = tensor.extract_slice %[[NZ]]#0
// CHECK:           %[[INDICES:.*]] = hip.transpose(%[[CTX]]) ins(%[[COORDS]] : tensor<2x?xi64>)
// CHECK:           %[[ROWS:.*]] = tensor.collapse_shape %[[FEATURES]] {{\[\[}}0, 1], [2]] : tensor<?x?x8xf16> into tensor<?x8xf16>
// CHECK:           %[[R:.*]] = tensor.dim %[[INDICES]], %{{.*}} : tensor<?x2xi64>
// CHECK:           %[[R_I64:.*]] = arith.index_cast %[[R]] : index to i64
// CHECK:           %[[COUNT:.*]] = tensor.from_elements %[[R_I64]] : tensor<1xi64>
// CHECK:           %[[BACKING:.*]] = hip.slice(%[[CTX]]) ins(%[[ROWS]], %[[ZERO]], %[[COUNT]] : tensor<?x8xf16>, tensor<1xi64>, tensor<1xi64>) axes(%[[ZERO]] : tensor<1xi64>)
// CHECK:           %[[UPDATES:.*]] = tensor.extract_slice %[[BACKING]][0, 0] [%{{[^,]+}}, 8] [1, 1] : tensor<?x8xf16> to tensor<?x8xf16>
// CHECK:           %[[OUT:.*]] = hip.scatter_nd(%[[CTX]]) ins(%[[DATA]], %[[INDICES]], %[[UPDATES]] : tensor<?x?x8xf16>, tensor<?x2xi64>, tensor<?x8xf16>)
// CHECK:           return %[[OUT]] : tensor<?x?x8xf16>
func.func @fold_rank3_features(
    %data: tensor<?x?x8xf16>, %mask: tensor<?x?xui8>, %features: tensor<?x?x8xf16>, %rows: tensor<2xi64>
) -> tensor<?x?x8xf16> {
  %minus1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %two = "onnx.Constant"() {value = dense<2> : tensor<1xi64>} : () -> tensor<1xi64>
  %zero = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %zero1 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %f2 = "onnx.Reshape"(%features, %rows) {allowzero = 0 : si64} : (tensor<?x?x8xf16>, tensor<2xi64>) -> tensor<?x?xf16>
  %flat = "onnx.Reshape"(%f2, %minus1) {allowzero = 0 : si64} : (tensor<?x?xf16>, tensor<1xi64>) -> tensor<?xf16>
  %m1 = "onnx.Unsqueeze"(%mask, %two) : (tensor<?x?xui8>, tensor<1xi64>) -> tensor<?x?x1xui8>
  %shape = "onnx.Shape"(%data) {start = 0 : si64} : (tensor<?x?x8xf16>) -> tensor<3xi64>
  %e0 = "onnx.Expand"(%m1, %shape) : (tensor<?x?x1xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %nz = "onnx.NonZero"(%e0) : (tensor<?x?x?xui8>) -> tensor<3x?xi64>
  %idx = "onnx.Transpose"(%nz) {perm = [1, 0]} : (tensor<3x?xi64>) -> tensor<?x3xi64>
  %idx_shape = "onnx.Shape"(%idx) {start = 0 : si64} : (tensor<?x3xi64>) -> tensor<2xi64>
  %n = "onnx.Gather"(%idx_shape, %zero) {axis = 0 : si64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  %n1 = "onnx.Unsqueeze"(%n, %zero1) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %upd = "onnx.Slice"(%flat, %zero1, %n1, %zero1) : (tensor<?xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf16>
  %r = "onnx.ScatterND"(%data, %idx, %upd) {reduction = "none"} : (tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>) -> tensor<?x?x8xf16>
  return %r : tensor<?x?x8xf16>
}

// The mask is expanded to a shape that is not known to be that of data.
// CHECK-LABEL: func.func @no_fold_other_shape(
// CHECK:           hip.scatter_nd({{.*}} : tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>)
func.func @no_fold_other_shape(
    %data: tensor<?x?x8xf16>, %mask: tensor<?x?xui8>, %features: tensor<?x8xf16>, %other: tensor<3xi64>
) -> tensor<?x?x8xf16> {
  %minus1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %zero = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %zero1 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %flat = "onnx.Reshape"(%features, %minus1) {allowzero = 0 : si64} : (tensor<?x8xf16>, tensor<1xi64>) -> tensor<?xf16>
  %m1 = "onnx.Unsqueeze"(%mask, %minus1) : (tensor<?x?xui8>, tensor<1xi64>) -> tensor<?x?x1xui8>
  %shape = "onnx.Shape"(%data) {start = 0 : si64} : (tensor<?x?x8xf16>) -> tensor<3xi64>
  %e0 = "onnx.Expand"(%m1, %other) : (tensor<?x?x1xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %nz = "onnx.NonZero"(%e0) : (tensor<?x?x?xui8>) -> tensor<3x?xi64>
  %idx = "onnx.Transpose"(%nz) {perm = [1, 0]} : (tensor<3x?xi64>) -> tensor<?x3xi64>
  %idx_shape = "onnx.Shape"(%idx) {start = 0 : si64} : (tensor<?x3xi64>) -> tensor<2xi64>
  %n = "onnx.Gather"(%idx_shape, %zero) {axis = 0 : si64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  %n1 = "onnx.Unsqueeze"(%n, %zero1) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %upd = "onnx.Slice"(%flat, %zero1, %n1, %zero1) : (tensor<?xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf16>
  %r = "onnx.ScatterND"(%data, %idx, %upd) {reduction = "none"} : (tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>) -> tensor<?x?x8xf16>
  return %r : tensor<?x?x8xf16>
}

// H is dynamic, so the features are not known to be rows of H elements.
// CHECK-LABEL: func.func @no_fold_dynamic_hidden(
// CHECK:           hip.scatter_nd({{.*}} : tensor<?x?x?xf16>, tensor<?x3xi64>, tensor<?xf16>)
func.func @no_fold_dynamic_hidden(
    %data: tensor<?x?x?xf16>, %mask: tensor<?x?xui8>, %features: tensor<?x?xf16>
) -> tensor<?x?x?xf16> {
  %minus1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %zero = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %zero1 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %flat = "onnx.Reshape"(%features, %minus1) {allowzero = 0 : si64} : (tensor<?x?xf16>, tensor<1xi64>) -> tensor<?xf16>
  %m1 = "onnx.Unsqueeze"(%mask, %minus1) : (tensor<?x?xui8>, tensor<1xi64>) -> tensor<?x?x1xui8>
  %shape = "onnx.Shape"(%data) {start = 0 : si64} : (tensor<?x?x?xf16>) -> tensor<3xi64>
  %e0 = "onnx.Expand"(%m1, %shape) : (tensor<?x?x1xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %nz = "onnx.NonZero"(%e0) : (tensor<?x?x?xui8>) -> tensor<3x?xi64>
  %idx = "onnx.Transpose"(%nz) {perm = [1, 0]} : (tensor<3x?xi64>) -> tensor<?x3xi64>
  %idx_shape = "onnx.Shape"(%idx) {start = 0 : si64} : (tensor<?x3xi64>) -> tensor<2xi64>
  %n = "onnx.Gather"(%idx_shape, %zero) {axis = 0 : si64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  %n1 = "onnx.Unsqueeze"(%n, %zero1) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %upd = "onnx.Slice"(%flat, %zero1, %n1, %zero1) : (tensor<?xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf16>
  %r = "onnx.ScatterND"(%data, %idx, %upd) {reduction = "none"} : (tensor<?x?x?xf16>, tensor<?x3xi64>, tensor<?xf16>) -> tensor<?x?x?xf16>
  return %r : tensor<?x?x?xf16>
}

// A reduction reads the elements it updates.
// CHECK-LABEL: func.func @no_fold_reduction(
// CHECK:           hip.scatter_nd({{.*}} : tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>)
func.func @no_fold_reduction(
    %data: tensor<?x?x8xf16>, %mask: tensor<?x?xui8>, %features: tensor<?x8xf16>
) -> tensor<?x?x8xf16> {
  %minus1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %zero = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %zero1 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %flat = "onnx.Reshape"(%features, %minus1) {allowzero = 0 : si64} : (tensor<?x8xf16>, tensor<1xi64>) -> tensor<?xf16>
  %m1 = "onnx.Unsqueeze"(%mask, %minus1) : (tensor<?x?xui8>, tensor<1xi64>) -> tensor<?x?x1xui8>
  %shape = "onnx.Shape"(%data) {start = 0 : si64} : (tensor<?x?x8xf16>) -> tensor<3xi64>
  %e0 = "onnx.Expand"(%m1, %shape) : (tensor<?x?x1xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %nz = "onnx.NonZero"(%e0) : (tensor<?x?x?xui8>) -> tensor<3x?xi64>
  %idx = "onnx.Transpose"(%nz) {perm = [1, 0]} : (tensor<3x?xi64>) -> tensor<?x3xi64>
  %idx_shape = "onnx.Shape"(%idx) {start = 0 : si64} : (tensor<?x3xi64>) -> tensor<2xi64>
  %n = "onnx.Gather"(%idx_shape, %zero) {axis = 0 : si64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  %n1 = "onnx.Unsqueeze"(%n, %zero1) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %upd = "onnx.Slice"(%flat, %zero1, %n1, %zero1) : (tensor<?xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf16>
  %r = "onnx.ScatterND"(%data, %idx, %upd) {reduction = "add"} : (tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>) -> tensor<?x?x8xf16>
  return %r : tensor<?x?x8xf16>
}

// The updates skip the first element, so they are not whole rows.
// CHECK-LABEL: func.func @no_fold_offset_updates(
// CHECK:           hip.scatter_nd({{.*}} : tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>)
func.func @no_fold_offset_updates(
    %data: tensor<?x?x8xf16>, %mask: tensor<?x?xui8>, %features: tensor<?x8xf16>
) -> tensor<?x?x8xf16> {
  %minus1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %zero = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %zero1 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %one1 = "onnx.Constant"() {value = dense<1> : tensor<1xi64>} : () -> tensor<1xi64>
  %flat = "onnx.Reshape"(%features, %minus1) {allowzero = 0 : si64} : (tensor<?x8xf16>, tensor<1xi64>) -> tensor<?xf16>
  %m1 = "onnx.Unsqueeze"(%mask, %minus1) : (tensor<?x?xui8>, tensor<1xi64>) -> tensor<?x?x1xui8>
  %shape = "onnx.Shape"(%data) {start = 0 : si64} : (tensor<?x?x8xf16>) -> tensor<3xi64>
  %e0 = "onnx.Expand"(%m1, %shape) : (tensor<?x?x1xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %nz = "onnx.NonZero"(%e0) : (tensor<?x?x?xui8>) -> tensor<3x?xi64>
  %idx = "onnx.Transpose"(%nz) {perm = [1, 0]} : (tensor<3x?xi64>) -> tensor<?x3xi64>
  %idx_shape = "onnx.Shape"(%idx) {start = 0 : si64} : (tensor<?x3xi64>) -> tensor<2xi64>
  %n = "onnx.Gather"(%idx_shape, %zero) {axis = 0 : si64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  %n1 = "onnx.Unsqueeze"(%n, %zero1) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %upd = "onnx.Slice"(%flat, %one1, %n1, %zero1) : (tensor<?xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf16>
  %r = "onnx.ScatterND"(%data, %idx, %upd) {reduction = "none"} : (tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>) -> tensor<?x?x8xf16>
  return %r : tensor<?x?x8xf16>
}

// The element coordinates are also returned.
// CHECK-LABEL: func.func @no_fold_shared_coordinates(
// CHECK:           hip.scatter_nd({{.*}} : tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>)
func.func @no_fold_shared_coordinates(
    %data: tensor<?x?x8xf16>, %mask: tensor<?x?xui8>, %features: tensor<?x8xf16>
) -> (tensor<?x?x8xf16>, tensor<3x?xi64>) {
  %minus1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %zero = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %zero1 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %flat = "onnx.Reshape"(%features, %minus1) {allowzero = 0 : si64} : (tensor<?x8xf16>, tensor<1xi64>) -> tensor<?xf16>
  %m1 = "onnx.Unsqueeze"(%mask, %minus1) : (tensor<?x?xui8>, tensor<1xi64>) -> tensor<?x?x1xui8>
  %shape = "onnx.Shape"(%data) {start = 0 : si64} : (tensor<?x?x8xf16>) -> tensor<3xi64>
  %e0 = "onnx.Expand"(%m1, %shape) : (tensor<?x?x1xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %nz = "onnx.NonZero"(%e0) : (tensor<?x?x?xui8>) -> tensor<3x?xi64>
  %idx = "onnx.Transpose"(%nz) {perm = [1, 0]} : (tensor<3x?xi64>) -> tensor<?x3xi64>
  %idx_shape = "onnx.Shape"(%idx) {start = 0 : si64} : (tensor<?x3xi64>) -> tensor<2xi64>
  %n = "onnx.Gather"(%idx_shape, %zero) {axis = 0 : si64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  %n1 = "onnx.Unsqueeze"(%n, %zero1) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %upd = "onnx.Slice"(%flat, %zero1, %n1, %zero1) : (tensor<?xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf16>
  %r = "onnx.ScatterND"(%data, %idx, %upd) {reduction = "none"} : (tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>) -> tensor<?x?x8xf16>
  return %r, %nz : tensor<?x?x8xf16>, tensor<3x?xi64>
}

// The element count is also returned.
// CHECK-LABEL: func.func @no_fold_shared_count(
// CHECK:           hip.scatter_nd({{.*}} : tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>)
func.func @no_fold_shared_count(
    %data: tensor<?x?x8xf16>, %mask: tensor<?x?xui8>, %features: tensor<?x8xf16>
) -> (tensor<?x?x8xf16>, tensor<1xi64>) {
  %minus1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %zero = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %zero1 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %flat = "onnx.Reshape"(%features, %minus1) {allowzero = 0 : si64} : (tensor<?x8xf16>, tensor<1xi64>) -> tensor<?xf16>
  %m1 = "onnx.Unsqueeze"(%mask, %minus1) : (tensor<?x?xui8>, tensor<1xi64>) -> tensor<?x?x1xui8>
  %shape = "onnx.Shape"(%data) {start = 0 : si64} : (tensor<?x?x8xf16>) -> tensor<3xi64>
  %e0 = "onnx.Expand"(%m1, %shape) : (tensor<?x?x1xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %nz = "onnx.NonZero"(%e0) : (tensor<?x?x?xui8>) -> tensor<3x?xi64>
  %idx = "onnx.Transpose"(%nz) {perm = [1, 0]} : (tensor<3x?xi64>) -> tensor<?x3xi64>
  %idx_shape = "onnx.Shape"(%idx) {start = 0 : si64} : (tensor<?x3xi64>) -> tensor<2xi64>
  %n = "onnx.Gather"(%idx_shape, %zero) {axis = 0 : si64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  %n1 = "onnx.Unsqueeze"(%n, %zero1) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %upd = "onnx.Slice"(%flat, %zero1, %n1, %zero1) : (tensor<?xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf16>
  %r = "onnx.ScatterND"(%data, %idx, %upd) {reduction = "none"} : (tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>) -> tensor<?x?x8xf16>
  return %r, %n1 : tensor<?x?x8xf16>, tensor<1xi64>
}

// The updates are also returned.
// CHECK-LABEL: func.func @no_fold_shared_updates(
// CHECK:           hip.scatter_nd({{.*}} : tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>)
func.func @no_fold_shared_updates(
    %data: tensor<?x?x8xf16>, %mask: tensor<?x?xui8>, %features: tensor<?x8xf16>
) -> (tensor<?x?x8xf16>, tensor<?xf16>) {
  %minus1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %zero = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %zero1 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %flat = "onnx.Reshape"(%features, %minus1) {allowzero = 0 : si64} : (tensor<?x8xf16>, tensor<1xi64>) -> tensor<?xf16>
  %m1 = "onnx.Unsqueeze"(%mask, %minus1) : (tensor<?x?xui8>, tensor<1xi64>) -> tensor<?x?x1xui8>
  %shape = "onnx.Shape"(%data) {start = 0 : si64} : (tensor<?x?x8xf16>) -> tensor<3xi64>
  %e0 = "onnx.Expand"(%m1, %shape) : (tensor<?x?x1xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %nz = "onnx.NonZero"(%e0) : (tensor<?x?x?xui8>) -> tensor<3x?xi64>
  %idx = "onnx.Transpose"(%nz) {perm = [1, 0]} : (tensor<3x?xi64>) -> tensor<?x3xi64>
  %idx_shape = "onnx.Shape"(%idx) {start = 0 : si64} : (tensor<?x3xi64>) -> tensor<2xi64>
  %n = "onnx.Gather"(%idx_shape, %zero) {axis = 0 : si64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  %n1 = "onnx.Unsqueeze"(%n, %zero1) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %upd = "onnx.Slice"(%flat, %zero1, %n1, %zero1) : (tensor<?xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf16>
  %r = "onnx.ScatterND"(%data, %idx, %upd) {reduction = "none"} : (tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>) -> tensor<?x?x8xf16>
  return %r, %upd : tensor<?x?x8xf16>, tensor<?xf16>
}

// A row of data takes two rows of features.
// CHECK-LABEL: func.func @no_fold_other_feature_width(
// CHECK:           hip.scatter_nd({{.*}} : tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>)
func.func @no_fold_other_feature_width(
    %data: tensor<?x?x8xf16>, %mask: tensor<?x?xui8>, %features: tensor<?x4xf16>
) -> tensor<?x?x8xf16> {
  %minus1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %zero = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %zero1 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %flat = "onnx.Reshape"(%features, %minus1) {allowzero = 0 : si64} : (tensor<?x4xf16>, tensor<1xi64>) -> tensor<?xf16>
  %m1 = "onnx.Unsqueeze"(%mask, %minus1) : (tensor<?x?xui8>, tensor<1xi64>) -> tensor<?x?x1xui8>
  %shape = "onnx.Shape"(%data) {start = 0 : si64} : (tensor<?x?x8xf16>) -> tensor<3xi64>
  %e0 = "onnx.Expand"(%m1, %shape) : (tensor<?x?x1xui8>, tensor<3xi64>) -> tensor<?x?x?xui8>
  %nz = "onnx.NonZero"(%e0) : (tensor<?x?x?xui8>) -> tensor<3x?xi64>
  %idx = "onnx.Transpose"(%nz) {perm = [1, 0]} : (tensor<3x?xi64>) -> tensor<?x3xi64>
  %idx_shape = "onnx.Shape"(%idx) {start = 0 : si64} : (tensor<?x3xi64>) -> tensor<2xi64>
  %n = "onnx.Gather"(%idx_shape, %zero) {axis = 0 : si64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  %n1 = "onnx.Unsqueeze"(%n, %zero1) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %upd = "onnx.Slice"(%flat, %zero1, %n1, %zero1) : (tensor<?xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xf16>
  %r = "onnx.ScatterND"(%data, %idx, %upd) {reduction = "none"} : (tensor<?x?x8xf16>, tensor<?x3xi64>, tensor<?xf16>) -> tensor<?x?x8xf16>
  return %r : tensor<?x?x8xf16>
}
