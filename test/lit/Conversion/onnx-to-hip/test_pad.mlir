// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // Constant pad (default mode), no constant_value, no axes.
  // Default mode is elided from attr-dict, so just check the op shape.
  func.func @pad_constant_default(%data: tensor<3x4xf32>, %pads: tensor<4xi64>) -> tensor<5x6xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %none) {mode = "constant"} : (tensor<3x4xf32>, tensor<4xi64>, none, none) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_constant_default
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[D:.*]]: tensor<3x4xf32>, %[[P:.*]]: tensor<4xi64>)
  // CHECK: tensor.empty() : tensor<5x6xf32>
  // CHECK: hip.pad(%[[CTX]]) ins(%[[D]], %[[P]] : tensor<3x4xf32>, tensor<4xi64>) outs({{.*}} : tensor<5x6xf32>)

  // Constant pad with explicit constant_value scalar.
  func.func @pad_constant_with_cval(%data: tensor<3x4xf32>, %pads: tensor<4xi64>, %cval: tensor<f32>) -> tensor<5x6xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %cval, %none) {mode = "constant"} : (tensor<3x4xf32>, tensor<4xi64>, tensor<f32>, none) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_constant_with_cval
  // CHECK: hip.pad({{.*}}) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<4xi64>) cval({{.*}} : tensor<f32>) outs({{.*}} : tensor<5x6xf32>)

  // Opset <= 10: one data operand, pad amounts in the pads attribute.
  // CHECK-LABEL: func.func @pad_attribute
  // CHECK: %[[PADS:.*]] = hip.constant {{.*}}dense<[0, 0, 4, 4, 0, 0, 4, 4]> : tensor<8xi64>{{.*}} : tensor<8xi64>
  // CHECK: hip.pad({{.*}}) ins({{.*}}, %[[PADS]] : tensor<1x3x224x224xf32>, tensor<8xi64>) outs({{.*}} : tensor<1x3x232x232xf32>) {mode = "reflect", static_lower_pads = array<i64: 0, 0, 4, 4>}
  func.func @pad_attribute(%data: tensor<1x3x224x224xf32>) -> tensor<1x3x232x232xf32> {
    %r = "onnx.Pad"(%data) {mode = "reflect", pads = [0, 0, 4, 4, 0, 0, 4, 4], value = 0.000000e+00 : f32}
        : (tensor<1x3x224x224xf32>) -> tensor<1x3x232x232xf32>
    return %r : tensor<1x3x232x232xf32>
  }

  // Reflect mode is non-default, so it stays in the attr-dict.
  func.func @pad_reflect(%data: tensor<3x4xf32>, %pads: tensor<4xi64>) -> tensor<5x6xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %none) {mode = "reflect"} : (tensor<3x4xf32>, tensor<4xi64>, none, none) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_reflect
  // CHECK: hip.pad({{.*}}) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<4xi64>) outs({{.*}} : tensor<5x6xf32>) {mode = "reflect"}

  func.func @pad_edge(%data: tensor<3x4xf32>, %pads: tensor<4xi64>) -> tensor<5x6xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %none) {mode = "edge"} : (tensor<3x4xf32>, tensor<4xi64>, none, none) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_edge
  // CHECK: hip.pad({{.*}}) {{.*}} {mode = "edge"}

  // With axes input.
  func.func @pad_axes(%data: tensor<3x4xf32>, %pads: tensor<2xi64>, %axes: tensor<1xi64>) -> tensor<3x6xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %axes) {mode = "constant"} : (tensor<3x4xf32>, tensor<2xi64>, none, tensor<1xi64>) -> tensor<3x6xf32>
    return %r : tensor<3x6xf32>
  }

  // CHECK-LABEL: func.func @pad_axes
  // CHECK: hip.pad({{.*}}) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<2xi64>) axes({{.*}} : tensor<1xi64>) outs({{.*}} : tensor<3x6xf32>)

  // ONNX allows int32 axes, and the runtime reads them as int64. Constant
  // axes become an int64 constant.
  func.func @pad_axes_i32_const(%data: tensor<?x4x5xf32>, %pads: tensor<4xi64>) -> tensor<?x?x?xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %axes = "onnx.Constant"() {value = dense<[1, -1]> : tensor<2xi32>} : () -> tensor<2xi32>
    %r = "onnx.Pad"(%data, %pads, %none, %axes) {mode = "constant"} : (tensor<?x4x5xf32>, tensor<4xi64>, none, tensor<2xi32>) -> tensor<?x?x?xf32>
    return %r : tensor<?x?x?xf32>
  }

  // CHECK-LABEL: func.func @pad_axes_i32_const
  // CHECK: %[[AXES:.*]] = hip.constant {{.*}}dense<[1, -1]> : tensor<2xi64>
  // CHECK-NOT: hip.cast
  // CHECK: hip.pad({{.*}}) ins({{.*}} : tensor<?x4x5xf32>, tensor<4xi64>) axes(%[[AXES]] : tensor<2xi64>)

  // Axes only known at run time are cast.
  func.func @pad_axes_i32_runtime(%data: tensor<3x4xf32>, %pads: tensor<2xi64>, %axes: tensor<1xi32>) -> tensor<3x6xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %axes) {mode = "constant"} : (tensor<3x4xf32>, tensor<2xi64>, none, tensor<1xi32>) -> tensor<3x6xf32>
    return %r : tensor<3x6xf32>
  }

  // CHECK-LABEL: func.func @pad_axes_i32_runtime
  // CHECK-SAME: %[[A32:[^ ]*]]: tensor<1xi32>)
  // CHECK: %[[A64:.*]] = hip.cast({{.*}}) ins(%[[A32]] : tensor<1xi32>) outs({{.*}} : tensor<1xi64>)
  // CHECK: hip.pad({{.*}}) ins({{.*}} : tensor<3x4xf32>, tensor<2xi64>) axes(%[[A64]] : tensor<1xi64>)

  // Dynamic output dims with a compile-time constant `pads`: the
  // pattern resolves each padded axis's output extent to
  //   data_dim[i] + pads[i] + pads[i + N]
  // entirely at IR-build time. data dim 0 is dynamic so its
  // contribution is a tensor.dim; both pad amounts are arith.constants
  // sourced from the constant `pads` vector.
  func.func @pad_dyn_output_const_pads(%data: tensor<?x4xf32>) -> tensor<?x6xf32> {
    %pads = arith.constant dense<[1, 1, 2, 1]> : tensor<4xi64>
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %none) {mode = "constant"} : (tensor<?x4xf32>, tensor<4xi64>, none, none) -> tensor<?x6xf32>
    return %r : tensor<?x6xf32>
  }

  // CHECK-LABEL: func.func @pad_dyn_output_const_pads
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[D:.*]]: tensor<?x4xf32>)
  // CHECK-DAG: %[[A0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[D0:.*]] = tensor.dim %[[D]], %[[A0]] : tensor<?x4xf32>
  // CHECK-DAG: %[[B0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[E0:.*]] = arith.constant 2 : index
  // CHECK: %[[S0:.*]] = arith.addi %[[D0]], %[[B0]] : index
  // CHECK: %[[OUT0:.*]] = arith.addi %[[S0]], %[[E0]] : index
  // CHECK: tensor.empty(%[[OUT0]]) : tensor<?x6xf32>
  // CHECK: hip.pad({{.*}}) ins({{.*}}, {{.*}} : tensor<?x4xf32>, tensor<4xi64>) outs({{.*}} : tensor<?x6xf32>)

  // Dynamic output with `pads` supplied as an onnx.Constant -- the form that
  // lowerOnnxConstants turns into a carrier. The pre-lowering PadShapeFold
  // stamps the constant onto the op BEFORE carrier conversion and later
  // externalization, so the output shape folds to arith.constants here: no
  // hip.readback_scalar and no device read of the pads buffer.
  func.func @pad_dyn_output_onnx_const_pads(%data: tensor<?x4xf32>) -> tensor<?x6xf32> {
    %pads = "onnx.Constant"() {value = dense<[1, 1, 2, 1]> : tensor<4xi64>} : () -> tensor<4xi64>
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %none) {mode = "constant"} : (tensor<?x4xf32>, tensor<4xi64>, none, none) -> tensor<?x6xf32>
    return %r : tensor<?x6xf32>
  }

  // CHECK-LABEL: func.func @pad_dyn_output_onnx_const_pads
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[D:.*]]: tensor<?x4xf32>)
  // No readback / extract_slice anywhere in the body: the pad amounts were
  // folded at compile time, so the only operand feeding tensor.empty is the
  // tensor.dim of the data plus arith.constant pad amounts.
  // CHECK-NOT: hip.readback_scalar
  // CHECK-NOT: tensor.extract_slice
  // CHECK: tensor.empty({{.*}}) : tensor<?x6xf32>
  // CHECK: hip.pad({{.*}}) ins({{.*}} : tensor<?x4xf32>, tensor<4xi64>) outs({{.*}} : tensor<?x6xf32>)

  // Dynamic output dims with a non-constant `pads` (function arg): the
  // per-axis padding amounts are read on the HOST through a synchronized
  // hip.readback_scalar (extract_slice -> collapse_shape -> readback_scalar ->
  // index_cast), NOT a bare tensor.extract. A bare extract bufferizes to an
  // unsynchronized host load of the device-resident pads buffer and SEGVs when
  // `pads` is an externalized constant on a true-device-memory target -- see
  // PadConversion.cpp's extractAsIndex.
  func.func @pad_dyn_output_dyn_pads(%data: tensor<?x?xf32>, %pads: tensor<4xi64>) -> tensor<?x?xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %none) {mode = "constant"} : (tensor<?x?xf32>, tensor<4xi64>, none, none) -> tensor<?x?xf32>
    return %r : tensor<?x?xf32>
  }

  // CHECK-LABEL: func.func @pad_dyn_output_dyn_pads
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[D:.*]]: tensor<?x?xf32>, %[[P:.*]]: tensor<4xi64>)
  // Each padded axis's two pad entries are read via the synchronized readback
  // path; the index_cast results feed the addi chain into tensor.empty.
  // CHECK: tensor.extract_slice %[[P]]
  // CHECK: tensor.collapse_shape
  // CHECK: hip.readback_scalar(%[[CTX]], %{{.*}} : tensor<i64>) -> i64
  // CHECK: arith.index_cast %{{.*}} : i64 to index
  // CHECK: tensor.empty(%{{.*}}, %{{.*}}) : tensor<?x?xf32>
  // CHECK: hip.pad

  // Legacy opset<11 schema: `pads` rides as an attribute and `data` is the
  // only operand. Nothing upgrades opsets in this pipeline, so a tf2onnx
  // opset-9 export arrives in exactly this shape; PadLegacyAttrsToOperands
  // materializes the constant and the ordinary operand-form conversion takes
  // over. Reading operand 1 without that rewrite walks off the operand list.
  func.func @pad_legacy_attrs(%data: tensor<3x4xf32>) -> tensor<5x6xf32> {
    %r = "onnx.Pad"(%data) {mode = "reflect", pads = [1, 1, 1, 1]} : (tensor<3x4xf32>) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_legacy_attrs
  // CHECK: hip.pad({{.*}}) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<4xi64>) outs({{.*}} : tensor<5x6xf32>) {mode = "reflect", static_lower_pads = array<i64: 1, 1>}

  // The legacy `value` attribute is the older spelling of `constant_value`, so
  // a non-zero fill has to become the cval operand rather than be dropped.
  func.func @pad_legacy_value(%data: tensor<3x4xf32>) -> tensor<5x6xf32> {
    %r = "onnx.Pad"(%data) {mode = "constant", pads = [1, 1, 1, 1], value = 2.500000e+00 : f32} : (tensor<3x4xf32>) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // A compile-time cval is recorded with the pads, so the pad stays on the
  // host-only path.
  // CHECK-LABEL: func.func @pad_legacy_value
  // CHECK: hip.pad({{.*}}) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<4xi64>) cval({{.*}} : tensor<f32>) outs({{.*}} : tensor<5x6xf32>) {static_constant_value = 2.500000e+00 : f32, static_lower_pads = array<i64: 1, 1>}

  // A zero fill is the default on both schemas, so it needs no cval operand.
  func.func @pad_legacy_zero_value(%data: tensor<3x4xf32>) -> tensor<5x6xf32> {
    %r = "onnx.Pad"(%data) {mode = "constant", pads = [1, 1, 1, 1], value = 0.000000e+00 : f32} : (tensor<3x4xf32>) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_legacy_zero_value
  // CHECK-NOT: cval
  // CHECK: hip.pad({{.*}}) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<4xi64>) outs({{.*}} : tensor<5x6xf32>)

  // `pads` carries two entries per axis, so a short attribute is malformed.
  // Refusing it here keeps the output-shape math from indexing past its end;
  // the op stays as onnx.Pad instead of converting.
  func.func @pad_legacy_short_pads(%data: tensor<3x4xf32>) -> tensor<5x6xf32> {
    %r = "onnx.Pad"(%data) {mode = "constant", pads = [1, 1]} : (tensor<3x4xf32>) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_legacy_short_pads
  // CHECK: onnx.Pad
  // CHECK-NOT: hip.pad

  // An export whose shape inference gave up reaches conversion with no rank on
  // the result, which gives the output buffer no shape to be built from. The
  // op is left alone rather than reinterpreting the type.
  func.func @pad_unranked_result(%data: tensor<3x4xf32>, %pads: tensor<4xi64>) -> tensor<*xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %none) {mode = "constant"} : (tensor<3x4xf32>, tensor<4xi64>, none, none) -> tensor<*xf32>
    return %r : tensor<*xf32>
  }

  // CHECK-LABEL: func.func @pad_unranked_result
  // CHECK: onnx.Pad
  // CHECK-NOT: hip.pad

  // -0.0 is not the default fill: the sign survives into padded cells, so it
  // has to become a cval operand like any other non-default value.
  func.func @pad_legacy_neg_zero_value(%data: tensor<3x4xf32>) -> tensor<5x6xf32> {
    %r = "onnx.Pad"(%data) {mode = "constant", pads = [1, 1, 1, 1], value = -0.000000e+00 : f32} : (tensor<3x4xf32>) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_legacy_neg_zero_value
  // CHECK: hip.pad({{.*}}) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<4xi64>) cval({{.*}} : tensor<f32>) outs({{.*}} : tensor<5x6xf32>)

  // `pads` may also arrive as a dense i64 array rather than an ArrayAttr.
  func.func @pad_legacy_dense_pads(%data: tensor<3x4xf32>) -> tensor<5x6xf32> {
    %r = "onnx.Pad"(%data) {mode = "edge", pads = array<i64: 1, 1, 1, 1>} : (tensor<3x4xf32>) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_legacy_dense_pads
  // CHECK: hip.pad({{.*}}) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<4xi64>) outs({{.*}} : tensor<5x6xf32>) {mode = "edge", static_lower_pads = array<i64: 1, 1>}

  // A non-zero fill on integer data cannot be materialized. The rewrite has
  // to decline before it creates the pads constant, not after.
  func.func @pad_legacy_int_value(%data: tensor<3x4xi32>) -> tensor<5x6xi32> {
    %r = "onnx.Pad"(%data) {mode = "constant", pads = [1, 1, 1, 1], value = 1.000000e+00 : f32} : (tensor<3x4xi32>) -> tensor<5x6xi32>
    return %r : tensor<5x6xi32>
  }

  // CHECK-LABEL: func.func @pad_legacy_int_value
  // CHECK-NOT: onnx.Constant
  // CHECK: onnx.Pad
  // CHECK-NOT: hip.pad

  // The modern schema has at most four operands; a fifth would be dropped
  // silently, so the op is left unconverted instead.
  func.func @pad_too_many_operands(%data: tensor<3x4xf32>, %pads: tensor<4xi64>, %extra: tensor<1xi64>) -> tensor<5x6xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %none, %extra) {mode = "constant"} : (tensor<3x4xf32>, tensor<4xi64>, none, none, tensor<1xi64>) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_too_many_operands
  // CHECK: onnx.Pad
  // CHECK-NOT: hip.pad

  // A static result needs nothing from the input to size the output, but
  // hip.pad still takes ranked operands only, so unranked data is refused.
  func.func @pad_unranked_data(%data: tensor<*xf32>, %pads: tensor<4xi64>) -> tensor<5x6xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%data, %pads, %none, %none) {mode = "constant"} : (tensor<*xf32>, tensor<4xi64>, none, none) -> tensor<5x6xf32>
    return %r : tensor<5x6xf32>
  }

  // CHECK-LABEL: func.func @pad_unranked_data
  // CHECK: onnx.Pad
  // CHECK-NOT: hip.pad

  // A scalar has no axes to pad and the runtime rejects rank 0, so the legacy
  // form is not normalized into a call that can only fail.
  func.func @pad_legacy_scalar(%data: tensor<f32>) -> tensor<f32> {
    %r = "onnx.Pad"(%data) {mode = "constant", pads = []} : (tensor<f32>) -> tensor<f32>
    return %r : tensor<f32>
  }

  // CHECK-LABEL: func.func @pad_legacy_scalar
  // CHECK-NOT: onnx.Constant
  // CHECK: onnx.Pad
  // CHECK-NOT: hip.pad
}
