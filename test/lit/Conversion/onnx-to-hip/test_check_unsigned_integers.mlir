// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --onnx-check-unsigned-integers --split-input-file --verify-diagnostics %s | FileCheck %s

// The runtime has no uint32 or uint64, so only the bitwise ops and the ops that
// move whole elements take them.

// CHECK-LABEL: func.func @bitwise
// CHECK: onnx.BitwiseAnd
// CHECK: onnx.BitwiseNot
func.func @bitwise(%a: tensor<4xui32>) -> tensor<4xui32> {
  %c = "onnx.Constant"() {value = dense<4294967295> : tensor<4xui32>} : () -> tensor<4xui32>
  %0 = "onnx.BitwiseAnd"(%a, %c) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
  %1 = "onnx.BitwiseNot"(%0) : (tensor<4xui32>) -> tensor<4xui32>
  return %1 : tensor<4xui32>
}

// -----

// A move copies the bits. The second operand of CastLike only names a type.
// CHECK-LABEL: func.func @moves
// CHECK: onnx.Transpose
// CHECK: onnx.ScatterND
// CHECK: onnx.CastLike
func.func @moves(%a: tensor<2x4xui64>, %i: tensor<1x1xi64>,
                 %u: tensor<1x2xui64>, %f: tensor<2xf32>)
    -> (tensor<4x2xui64>, tensor<2xui8>) {
  %0 = "onnx.Transpose"(%a) {perm = [1, 0]} : (tensor<2x4xui64>) -> tensor<4x2xui64>
  %1 = "onnx.ScatterND"(%0, %i, %u) {reduction = "none"} : (tensor<4x2xui64>, tensor<1x1xi64>, tensor<1x2xui64>) -> tensor<4x2xui64>
  %2 = "onnx.Constant"() {value = dense<1> : tensor<2xui8>} : () -> tensor<2xui8>
  %3 = "onnx.CastLike"(%2, %1) : (tensor<2xui8>, tensor<4x2xui64>) -> tensor<2xui8>
  return %1, %3 : tensor<4x2xui64>, tensor<2xui8>
}

// -----

// With a reduction a scatter computes.
func.func @scatter_add(%a: tensor<4x2xui32>, %i: tensor<1x1xi64>,
                       %u: tensor<1x2xui32>) -> tensor<4x2xui32> {
  // expected-error @+1 {{no GPU kernel for 'onnx.ScatterND' on element type 'ui32'}}
  %1 = "onnx.ScatterND"(%a, %i, %u) {reduction = "add"} : (tensor<4x2xui32>, tensor<1x1xi64>, tensor<1x2xui32>) -> tensor<4x2xui32>
  return %1 : tensor<4x2xui32>
}

// -----

// The narrow unsigned types and the signed ones are not touched.
// CHECK-LABEL: func.func @other_types
func.func @other_types(%a: tensor<4xui8>, %b: tensor<4xui16>, %c: tensor<4xi64>)
    -> (tensor<4xf32>, tensor<4xf32>, tensor<4xi64>) {
  %0 = "onnx.Cast"(%a) {to = f32} : (tensor<4xui8>) -> tensor<4xf32>
  %1 = "onnx.Cast"(%b) {to = f32} : (tensor<4xui16>) -> tensor<4xf32>
  %2 = "onnx.Add"(%c, %c) : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
  return %0, %1, %2 : tensor<4xf32>, tensor<4xf32>, tensor<4xi64>
}

// -----

func.func @operand(%a: tensor<4xui64>, %b: tensor<4xui64>) -> tensor<4xui8> {
  // expected-error @+1 {{no GPU kernel for 'onnx.Less' on element type 'ui64'}}
  %0 = "onnx.Less"(%a, %b) : (tensor<4xui64>, tensor<4xui64>) -> tensor<4xui8>
  return %0 : tensor<4xui8>
}

// -----

func.func @result(%a: tensor<*xf32>) -> tensor<*xui32> {
  // expected-error @+1 {{no GPU kernel for 'onnx.Cast' on element type 'ui32'}}
  %0 = "onnx.Cast"(%a) {to = ui32} : (tensor<*xf32>) -> tensor<*xui32>
  return %0 : tensor<*xui32>
}

// -----

// An op in the body of an If is refused too.
func.func @region(%c: tensor<ui8>, %a: tensor<4xi64>) -> tensor<4xi64> {
  %r = "onnx.If"(%c) ({
    // expected-error @+1 {{no GPU kernel for 'onnx.Cast' on element type 'ui64'}}
    %0 = "onnx.Cast"(%a) {to = ui64} : (tensor<4xi64>) -> tensor<4xui64>
    %1 = "onnx.Cast"(%0) {to = i64} : (tensor<4xui64>) -> tensor<4xi64>
    "onnx.Yield"(%1) : (tensor<4xi64>) -> ()
  }, {
    "onnx.Yield"(%a) : (tensor<4xi64>) -> ()
  }) : (tensor<ui8>) -> tensor<4xi64>
  return %r : tensor<4xi64>
}

// -----

// Values of OneHot are copied. CastLike to the same type forwards its input.
// CHECK-LABEL: func.func @onehot_values
// CHECK: onnx.OneHot
// CHECK: onnx.CastLike
func.func @onehot_values(%i: tensor<3xi64>, %d: tensor<i64>, %v: tensor<2xui32>)
    -> tensor<3x4xui32> {
  %0 = "onnx.OneHot"(%i, %d, %v) : (tensor<3xi64>, tensor<i64>, tensor<2xui32>) -> tensor<3x4xui32>
  %1 = "onnx.CastLike"(%0, %v) : (tensor<3x4xui32>, tensor<2xui32>) -> tensor<3x4xui32>
  return %1 : tensor<3x4xui32>
}

// -----

// The kernel would read the index 4294967295 as -1, the last class.
func.func @onehot_indices(%i: tensor<3xui32>, %d: tensor<i64>, %v: tensor<2xf32>)
    -> tensor<3x4xf32> {
  // expected-error @+1 {{no GPU kernel for 'onnx.OneHot' on element type 'ui32'}}
  %0 = "onnx.OneHot"(%i, %d, %v) : (tensor<3xui32>, tensor<i64>, tensor<2xf32>) -> tensor<3x4xf32>
  return %0 : tensor<3x4xf32>
}

// -----

func.func @castlike_converts(%a: tensor<4xi32>, %b: tensor<1xui32>) -> tensor<4xui32> {
  // expected-error @+1 {{no GPU kernel for 'onnx.CastLike' on element type 'ui32'}}
  %0 = "onnx.CastLike"(%a, %b) : (tensor<4xi32>, tensor<1xui32>) -> tensor<4xui32>
  return %0 : tensor<4xui32>
}

// -----

// Nearest sampling copies, and it is the default mode.
// CHECK-LABEL: func.func @nearest
// CHECK: onnx.Resize
// CHECK: onnx.Upsample
func.func @nearest(%a: tensor<1x1x2x2xui32>, %none: none, %s: tensor<4xf32>)
    -> tensor<1x1x8x8xui32> {
  %0 = "onnx.Resize"(%a, %none, %s) {mode = "nearest"} : (tensor<1x1x2x2xui32>, none, tensor<4xf32>) -> tensor<1x1x4x4xui32>
  %1 = "onnx.Upsample"(%0, %s) : (tensor<1x1x4x4xui32>, tensor<4xf32>) -> tensor<1x1x8x8xui32>
  return %1 : tensor<1x1x8x8xui32>
}

// -----

func.func @resize_linear(%a: tensor<1x1x2x2xui32>, %none: none, %s: tensor<4xf32>)
    -> tensor<1x1x4x4xui32> {
  // expected-error @+1 {{no GPU kernel for 'onnx.Resize' on element type 'ui32'}}
  %0 = "onnx.Resize"(%a, %none, %s) {mode = "linear"} : (tensor<1x1x2x2xui32>, none, tensor<4xf32>) -> tensor<1x1x4x4xui32>
  return %0 : tensor<1x1x4x4xui32>
}

// -----

func.func @upsample_linear(%a: tensor<1x1x2x2xui64>, %s: tensor<4xf32>)
    -> tensor<1x1x4x4xui64> {
  // expected-error @+1 {{no GPU kernel for 'onnx.Upsample' on element type 'ui64'}}
  %0 = "onnx.Upsample"(%a, %s) {mode = "linear"} : (tensor<1x1x2x2xui64>, tensor<4xf32>) -> tensor<1x1x4x4xui64>
  return %0 : tensor<1x1x4x4xui64>
}

// -----

// An op in the body of a Loop is refused, although the Loop passes the value.
func.func @loop_body(%n: tensor<i64>, %c: tensor<ui8>, %a: tensor<4xui32>)
    -> tensor<4xui32> {
  %r = "onnx.Loop"(%n, %c, %a) ({
  ^bb0(%i: tensor<i64>, %ci: tensor<ui8>, %v: tensor<4xui32>):
    // expected-error @+1 {{no GPU kernel for 'onnx.Add' on element type 'ui32'}}
    %0 = "onnx.Add"(%v, %v) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
    "onnx.Yield"(%ci, %0) : (tensor<ui8>, tensor<4xui32>) -> ()
  }) : (tensor<i64>, tensor<ui8>, tensor<4xui32>) -> tensor<4xui32>
  return %r : tensor<4xui32>
}
