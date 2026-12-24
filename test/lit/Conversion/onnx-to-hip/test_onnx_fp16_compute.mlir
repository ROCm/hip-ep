// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// onnx-fp16-compute, the opt-in pass behind rocmlir_precision=fp16. It runs an
// fp32 graph's Conv / ConvTranspose / MatMul / Gemm in f16 behind casts, keeps
// the activations of the pointwise / layout ops between them in f16 (no cast
// pair), and falls back to f32 at Softmax, LayerNormalization, ReduceMean and
// every unknown op. Graph inputs and outputs stay f32.
//
// Cases: conv_chain (weights folded to f16, one cast down, one up, Relu/Add in
// f16), softmax_island, layernorm_island, reducemean_island, matmul_attention
// (activation x activation MatMul), nonconst_weight (Conv with an activation
// weight stays f32), overflow_constant (a weight that does not fit in f16 stays
// f32), shape_reader (onnx.Shape does not force a cast),
// resize_scales_stay_f32, resize_computed_scales_stay_f32,
// resize_shape_derived_scales_keep_data_f16,
// upsample_and_range_metadata_stay_f32, external_weight (ORT-memory constant),
// plus the no-change cases: half precision model, quantized model.
// ============================================================================

// RUN: hip-mlir-opt --onnx-fp16-compute %s --split-input-file | FileCheck %s

// A Conv / Relu / Add chain: the input is cast down once, the weights and bias
// are folded to f16 constants, Relu and Add follow in f16 and the f32 result is
// one cast up at the return. No f16 -> f32 -> f16 pair appears in between.
// CHECK-LABEL: func.func @conv_chain
// CHECK-SAME: (%[[X:.*]]: tensor<1x3x8x8xf32>) -> tensor<1x4x8x8xf32>
// CHECK: %[[XH:.*]] = "onnx.Cast"(%[[X]]) {to = f16} : (tensor<1x3x8x8xf32>) -> tensor<1x3x8x8xf16>
// CHECK-DAG: %[[W:.*]] = "onnx.Constant"() {value = dense<{{.*}}> : tensor<4x3x1x1xf16>} : () -> tensor<4x3x1x1xf16>
// CHECK-DAG: %[[B:.*]] = "onnx.Constant"() {value = dense<{{.*}}> : tensor<4xf16>} : () -> tensor<4xf16>
// CHECK: %[[C:.*]] = "onnx.Conv"(%[[XH]], %[[W]], %[[B]]) {{.*}} : (tensor<1x3x8x8xf16>, tensor<4x3x1x1xf16>, tensor<4xf16>) -> tensor<1x4x8x8xf16>
// CHECK: %[[R:.*]] = "onnx.Relu"(%[[C]]) : (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16>
// CHECK: %[[A:.*]] = "onnx.Add"(%[[R]], %[[C]]) : (tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16>
// CHECK: %[[Y:.*]] = "onnx.Cast"(%[[A]]) {to = f32} : (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf32>
// CHECK-NOT: onnx.Cast
// CHECK: return %[[Y]]
module {
  func.func @conv_chain(%x: tensor<1x3x8x8xf32>) -> tensor<1x4x8x8xf32> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %b = "onnx.Constant"() {value = dense<[0.1, 0.2, 0.3, 0.4]> : tensor<4xf32>} : () -> tensor<4xf32>
    %c = "onnx.Conv"(%x, %w, %b) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>, tensor<4xf32>) -> tensor<1x4x8x8xf32>
    %r = "onnx.Relu"(%c) : (tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32>
    %a = "onnx.Add"(%r, %c) : (tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32>
    return %a : tensor<1x4x8x8xf32>
  }
}

// -----

// Softmax stays f32: the f16 MatMul result is cast up in front of it, and the
// f32 Softmax result is cast down for the next MatMul. Each value is cast once.
// CHECK-LABEL: func.func @softmax_island
// CHECK: %[[M:.*]] = "onnx.MatMul"({{.*}}) : (tensor<4x8xf16>, tensor<8x8xf16>) -> tensor<4x8xf16>
// CHECK: %[[MF:.*]] = "onnx.Cast"(%[[M]]) {to = f32} : (tensor<4x8xf16>) -> tensor<4x8xf32>
// CHECK: %[[S:.*]] = "onnx.Softmax"(%[[MF]]) {axis = -1 : si64} : (tensor<4x8xf32>) -> tensor<4x8xf32>
// CHECK: %[[SH:.*]] = "onnx.Cast"(%[[S]]) {to = f16} : (tensor<4x8xf32>) -> tensor<4x8xf16>
// CHECK: "onnx.MatMul"(%[[SH]], {{.*}}) : (tensor<4x8xf16>, tensor<8x8xf16>) -> tensor<4x8xf16>
module {
  func.func @softmax_island(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %w = "onnx.Constant"() {value = dense<0.25> : tensor<8x8xf32>} : () -> tensor<8x8xf32>
    %m = "onnx.MatMul"(%x, %w) : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %s = "onnx.Softmax"(%m) {axis = -1 : si64} : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %o = "onnx.MatMul"(%s, %w) : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    return %o : tensor<4x8xf32>
  }
}

// -----

// LayerNormalization keeps its f32 scale and bias and its f32 data.
// CHECK-LABEL: func.func @layernorm_island
// CHECK: %[[M:.*]] = "onnx.MatMul"
// CHECK: %[[MF:.*]] = "onnx.Cast"(%[[M]]) {to = f32}
// CHECK: "onnx.LayerNormalization"(%[[MF]], %{{.*}}, %{{.*}}) {{.*}} : (tensor<4x8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
module {
  func.func @layernorm_island(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %w = "onnx.Constant"() {value = dense<0.25> : tensor<8x8xf32>} : () -> tensor<8x8xf32>
    %g = "onnx.Constant"() {value = dense<1.0> : tensor<8xf32>} : () -> tensor<8xf32>
    %b = "onnx.Constant"() {value = dense<0.0> : tensor<8xf32>} : () -> tensor<8xf32>
    %m = "onnx.MatMul"(%x, %w) : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %n = "onnx.LayerNormalization"(%m, %g, %b) {axis = -1 : si64, epsilon = 1.0e-5 : f32} : (tensor<4x8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
    return %n : tensor<4x8xf32>
  }
}

// -----

// ReduceMean is an island, and so is everything after it that no f16 value
// feeds: the f32 Mul by a constant stays f32.
// CHECK-LABEL: func.func @reducemean_island
// CHECK: %[[C:.*]] = "onnx.Conv"
// CHECK: %[[CF:.*]] = "onnx.Cast"(%[[C]]) {to = f32}
// CHECK: %[[RM:.*]] = "onnx.ReduceMean"(%[[CF]]) {{.*}} -> tensor<1x4x1x1xf32>
// CHECK: "onnx.Mul"(%[[RM]], %{{.*}}) : (tensor<1x4x1x1xf32>, tensor<f32>) -> tensor<1x4x1x1xf32>
module {
  func.func @reducemean_island(%x: tensor<1x3x8x8xf32>) -> tensor<1x4x1x1xf32> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %two = "onnx.Constant"() {value = dense<2.0> : tensor<f32>} : () -> tensor<f32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    %m = "onnx.ReduceMean"(%c) {axes = [2, 3], keepdims = 1 : si64} : (tensor<1x4x8x8xf32>) -> tensor<1x4x1x1xf32>
    %o = "onnx.Mul"(%m, %two) : (tensor<1x4x1x1xf32>, tensor<f32>) -> tensor<1x4x1x1xf32>
    return %o : tensor<1x4x1x1xf32>
  }
}

// -----

// Attention scores: MatMul of two activations runs in f16 as well; the Mul by a
// constant scale follows in f16, with the scale folded to an f16 constant.
// CHECK-LABEL: func.func @matmul_attention
// CHECK: %[[Q:.*]] = "onnx.Cast"(%arg0) {to = f16}
// CHECK: %[[K:.*]] = "onnx.Cast"(%arg1) {to = f16}
// CHECK: %[[S:.*]] = "onnx.MatMul"(%[[Q]], %[[K]]) : (tensor<4x8xf16>, tensor<8x4xf16>) -> tensor<4x4xf16>
// CHECK: "onnx.Mul"(%[[S]], %{{.*}}) : (tensor<4x4xf16>, tensor<f16>) -> tensor<4x4xf16>
module {
  func.func @matmul_attention(%q: tensor<4x8xf32>, %k: tensor<8x4xf32>) -> tensor<4x4xf32> {
    %scale = "onnx.Constant"() {value = dense<0.125> : tensor<f32>} : () -> tensor<f32>
    %s = "onnx.MatMul"(%q, %k) : (tensor<4x8xf32>, tensor<8x4xf32>) -> tensor<4x4xf32>
    %o = "onnx.Mul"(%s, %scale) : (tensor<4x4xf32>, tensor<f32>) -> tensor<4x4xf32>
    return %o : tensor<4x4xf32>
  }
}

// -----

// A layout op that only feeds anchors takes the cast to f16 before it, so the
// reshapes of one f32 tensor share one cast and their projections read one f16
// tensor. A Reshape that an f32 op also reads stays f32.
// CHECK-LABEL: func.func @layout_before_anchor
// CHECK: %[[H:.*]] = "onnx.Cast"(%arg0) {to = f16} : (tensor<1x4x8xf32>) -> tensor<1x4x8xf16>
// CHECK-NOT: onnx.Cast
// CHECK: %[[R1:.*]] = "onnx.Reshape"(%[[H]], %{{.*}}) : (tensor<1x4x8xf16>, tensor<2xi64>) -> tensor<4x8xf16>
// CHECK: "onnx.MatMul"(%[[R1]], %{{.*}}) : (tensor<4x8xf16>, tensor<8x8xf16>) -> tensor<4x8xf16>
// CHECK: %[[R2:.*]] = "onnx.Reshape"(%[[H]], %{{.*}}) : (tensor<1x4x8xf16>, tensor<2xi64>) -> tensor<4x8xf16>
// CHECK: "onnx.MatMul"(%[[R2]], %{{.*}}) : (tensor<4x8xf16>, tensor<8x8xf16>) -> tensor<4x8xf16>
// CHECK: %[[R3:.*]] = "onnx.Reshape"(%arg0, %{{.*}}) : (tensor<1x4x8xf32>, tensor<2xi64>) -> tensor<4x8xf32>
// CHECK: "onnx.Softmax"(%[[R3]])
module {
  func.func @layout_before_anchor(%x: tensor<1x4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>) {
    %w = "onnx.Constant"() {value = dense<0.25> : tensor<8x8xf32>} : () -> tensor<8x8xf32>
    %shape = "onnx.Constant"() {value = dense<[4, 8]> : tensor<2xi64>} : () -> tensor<2xi64>
    %r1 = "onnx.Reshape"(%x, %shape) : (tensor<1x4x8xf32>, tensor<2xi64>) -> tensor<4x8xf32>
    %m1 = "onnx.MatMul"(%r1, %w) : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %r2 = "onnx.Reshape"(%x, %shape) : (tensor<1x4x8xf32>, tensor<2xi64>) -> tensor<4x8xf32>
    %m2 = "onnx.MatMul"(%r2, %w) : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %r3 = "onnx.Reshape"(%x, %shape) : (tensor<1x4x8xf32>, tensor<2xi64>) -> tensor<4x8xf32>
    %s = "onnx.Softmax"(%r3) {axis = -1 : si64} : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %m3 = "onnx.MatMul"(%r3, %w) : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    return %m1, %m2, %s : tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>
  }
}

// -----

// A layout op whose only consumer is an anchor that rejects conversion (here a
// Conv with an f16-overflowing weight) stays f32 rather than round-tripping
// the activation through f16 without accelerating the Conv.
// CHECK-LABEL: func.func @layout_before_rejected_anchor
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @layout_before_rejected_anchor(%x: tensor<1x3x64xf32>) -> tensor<1x4x8x8xf32> {
    %shape = "onnx.Constant"() {value = dense<[1, 3, 8, 8]> : tensor<4xi64>} : () -> tensor<4xi64>
    %w = "onnx.Constant"() {value = dense<1.0e6> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %r = "onnx.Reshape"(%x, %shape) : (tensor<1x3x64xf32>, tensor<4xi64>) -> tensor<1x3x8x8xf32>
    %c = "onnx.Conv"(%r, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    return %c : tensor<1x4x8x8xf32>
  }
}

// -----

// A Conv whose weight is an activation is not converted; neither is a
// pointwise op with no f16 operand.
// CHECK-LABEL: func.func @nonconst_weight
// CHECK-NOT: f16
module {
  func.func @nonconst_weight(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32> {
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    %r = "onnx.Relu"(%c) : (tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32>
    return %r : tensor<1x4x8x8xf32>
  }
}

// -----

// A weight with a finite value above the f16 maximum (65504) keeps its Conv in
// f32.
// CHECK-LABEL: func.func @overflow_constant
// CHECK-NOT: f16
module {
  func.func @overflow_constant(%x: tensor<1x3x8x8xf32>) -> tensor<1x4x8x8xf32> {
    %w = "onnx.Constant"() {value = dense<1.0e6> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    return %c : tensor<1x4x8x8xf32>
  }
}

// -----

// Shape reads only dimensions, so it takes the f16 value as is, with no cast.
// Div by an activation is an island; Div by a constant joins f16.
// CHECK-LABEL: func.func @shape_reader
// CHECK: %[[C:.*]] = "onnx.Conv"
// CHECK: "onnx.Shape"(%[[C]]) : (tensor<1x4x8x8xf16>) -> tensor<4xi64>
// CHECK: %[[D:.*]] = "onnx.Div"(%[[C]], %{{.*}}) : (tensor<1x4x8x8xf16>, tensor<f16>) -> tensor<1x4x8x8xf16>
// CHECK: %[[F:.*]] = "onnx.Cast"(%[[D]]) {to = f32}
// CHECK: "onnx.Div"(%[[F]], %[[F]]) : (tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32>
module {
  func.func @shape_reader(%x: tensor<1x3x8x8xf32>) -> (tensor<4xi64>, tensor<1x4x8x8xf32>) {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %two = "onnx.Constant"() {value = dense<2.0> : tensor<f32>} : () -> tensor<f32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    %s = "onnx.Shape"(%c) : (tensor<1x4x8x8xf32>) -> tensor<4xi64>
    %d = "onnx.Div"(%c, %two) : (tensor<1x4x8x8xf32>, tensor<f32>) -> tensor<1x4x8x8xf32>
    %e = "onnx.Div"(%d, %d) : (tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32>
    return %s, %e : tensor<4xi64>, tensor<1x4x8x8xf32>
  }
}

// -----

// Resize keeps roi and scales in f32 and only retypes the data.
// CHECK-LABEL: func.func @resize_scales_stay_f32
// CHECK: "onnx.Resize"(%{{.*}}, %{{.*}}, %{{.*}}) {{.*}} : (tensor<1x4x8x8xf16>, tensor<0xf32>, tensor<4xf32>) -> tensor<1x4x16x16xf16>
module {
  func.func @resize_scales_stay_f32(%x: tensor<1x3x8x8xf32>) -> tensor<1x4x16x16xf32> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %roi = "onnx.Constant"() {value = dense<[]> : tensor<0xf32>} : () -> tensor<0xf32>
    %scales = "onnx.Constant"() {value = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    %r = "onnx.Resize"(%c, %roi, %scales) {mode = "nearest"} : (tensor<1x4x8x8xf32>, tensor<0xf32>, tensor<4xf32>) -> tensor<1x4x16x16xf32>
    return %r : tensor<1x4x16x16xf32>
  }
}

// -----

// Computed Resize scales (MatMul -> Reshape -> Concat) stay f32 in a pure fp32
// graph so f16 rounding cannot alter output dimensions, while Resize's data
// input still converts to f16.
// CHECK-LABEL: func.func @resize_computed_scales_stay_f32
// CHECK: %[[C:.*]] = "onnx.Conv"({{.*}}) {{.*}} -> tensor<1x4x8x8xf16>
// CHECK: %[[M:.*]] = "onnx.MatMul"({{.*}}) : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
// CHECK: %[[RS:.*]] = "onnx.Reshape"(%[[M]], %{{.*}}) : (tensor<1x2xf32>, tensor<1xi64>) -> tensor<2xf32>
// CHECK: %[[SC:.*]] = "onnx.Concat"(%{{.*}}, %[[RS]]) {axis = 0 : si64} : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
// CHECK: %[[R:.*]] = "onnx.Resize"(%[[C]], %{{.*}}, %[[SC]]) {mode = "nearest"} : (tensor<1x4x8x8xf16>, tensor<0xf32>, tensor<4xf32>) -> tensor<1x4x16x16xf16>
// CHECK: %[[Y:.*]] = "onnx.Cast"(%[[R]]) {to = f32} : (tensor<1x4x16x16xf16>) -> tensor<1x4x16x16xf32>
// CHECK: return %[[Y]]
module {
  func.func @resize_computed_scales_stay_f32(%x: tensor<1x3x8x8xf32>, %a: tensor<1x2xf32>) -> tensor<1x4x16x16xf32> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %b = "onnx.Constant"() {value = dense<1.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
    %shape2 = "onnx.Constant"() {value = dense<[2]> : tensor<1xi64>} : () -> tensor<1xi64>
    %ones = "onnx.Constant"() {value = dense<[1.0, 1.0]> : tensor<2xf32>} : () -> tensor<2xf32>
    %roi = "onnx.Constant"() {value = dense<[]> : tensor<0xf32>} : () -> tensor<0xf32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    %m = "onnx.MatMul"(%a, %b) : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %rs = "onnx.Reshape"(%m, %shape2) : (tensor<1x2xf32>, tensor<1xi64>) -> tensor<2xf32>
    %scales = "onnx.Concat"(%ones, %rs) {axis = 0 : si64} : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
    %r = "onnx.Resize"(%c, %roi, %scales) {mode = "nearest"} : (tensor<1x4x8x8xf32>, tensor<0xf32>, tensor<4xf32>) -> tensor<1x4x16x16xf32>
    return %r : tensor<1x4x16x16xf32>
  }
}

// -----

// Scales derived through Shape(conv) -> Cast -> Div stop pinning at Shape so
// the data-path Conv and Resize still convert to f16 while the scale math stays
// f32.
// CHECK-LABEL: func.func @resize_shape_derived_scales_keep_data_f16
// CHECK: %[[C:.*]] = "onnx.Conv"({{.*}}) {{.*}} -> tensor<1x4x8x8xf16>
// CHECK: %[[S:.*]] = "onnx.Shape"(%[[C]]) : (tensor<1x4x8x8xf16>) -> tensor<4xi64>
// CHECK: %[[SF:.*]] = "onnx.Cast"(%[[S]]) {to = f32} : (tensor<4xi64>) -> tensor<4xf32>
// CHECK: %[[SC:.*]] = "onnx.Div"(%[[SF]], %{{.*}}) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
// CHECK: %[[R:.*]] = "onnx.Resize"(%[[C]], %{{.*}}, %[[SC]]) {mode = "nearest"} : (tensor<1x4x8x8xf16>, tensor<0xf32>, tensor<4xf32>) -> tensor<1x4x16x16xf16>
// CHECK: %[[Y:.*]] = "onnx.Cast"(%[[R]]) {to = f32} : (tensor<1x4x16x16xf16>) -> tensor<1x4x16x16xf32>
// CHECK: return %[[Y]]
module {
  func.func @resize_shape_derived_scales_keep_data_f16(%x: tensor<1x3x8x8xf32>) -> tensor<1x4x16x16xf32> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %denom = "onnx.Constant"() {value = dense<[1.0, 4.0, 4.0, 4.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %roi = "onnx.Constant"() {value = dense<[]> : tensor<0xf32>} : () -> tensor<0xf32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    %s = "onnx.Shape"(%c) : (tensor<1x4x8x8xf32>) -> tensor<4xi64>
    %sf = "onnx.Cast"(%s) {to = f32} : (tensor<4xi64>) -> tensor<4xf32>
    %sc = "onnx.Div"(%sf, %denom) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %r = "onnx.Resize"(%c, %roi, %sc) {mode = "nearest"} : (tensor<1x4x8x8xf32>, tensor<0xf32>, tensor<4xf32>) -> tensor<1x4x16x16xf32>
    return %r : tensor<1x4x16x16xf32>
  }
}

// -----

// Upsample scales and float Range bounds also determine output dimensions, so
// their backward slices stay f32 while unrelated data-path anchors convert.
// CHECK-LABEL: func.func @upsample_and_range_metadata_stay_f32
// CHECK: %[[C:.*]] = "onnx.Conv"({{.*}}) {{.*}} -> tensor<1x4x8x8xf16>
// CHECK: %[[M1:.*]] = "onnx.MatMul"({{.*}}) : (tensor<1x4xf32>, tensor<4x4xf32>) -> tensor<1x4xf32>
// CHECK: %[[S1:.*]] = "onnx.Reshape"(%[[M1]], %{{.*}}) : (tensor<1x4xf32>, tensor<1xi64>) -> tensor<4xf32>
// CHECK: %[[CF:.*]] = "onnx.Cast"(%[[C]]) {to = f32} : (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf32>
// CHECK: %[[U:.*]] = "onnx.Upsample"(%[[CF]], %[[S1]]) {mode = "nearest"} : (tensor<1x4x8x8xf32>, tensor<4xf32>) -> tensor<1x4x16x16xf32>
// CHECK: %[[M2:.*]] = "onnx.MatMul"({{.*}}) : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x1xf32>
// CHECK: %[[LIM:.*]] = "onnx.Squeeze"(%[[M2]], %{{.*}}) : (tensor<1x1xf32>, tensor<2xi64>) -> tensor<f32>
// CHECK: %[[RG:.*]] = "onnx.Range"(%{{.*}}, %[[LIM]], %{{.*}}) : (tensor<f32>, tensor<f32>, tensor<f32>) -> tensor<?xf32>
// CHECK: return %[[U]], %[[RG]]
module {
  func.func @upsample_and_range_metadata_stay_f32(%x: tensor<1x3x8x8xf32>, %a: tensor<1x4xf32>, %b: tensor<1x1xf32>) -> (tensor<1x4x16x16xf32>, tensor<?xf32>) {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %wm1 = "onnx.Constant"() {value = dense<1.0> : tensor<4x4xf32>} : () -> tensor<4x4xf32>
    %wm2 = "onnx.Constant"() {value = dense<2.0> : tensor<1x1xf32>} : () -> tensor<1x1xf32>
    %shape4 = "onnx.Constant"() {value = dense<[4]> : tensor<1xi64>} : () -> tensor<1xi64>
    %axes = "onnx.Constant"() {value = dense<[0, 1]> : tensor<2xi64>} : () -> tensor<2xi64>
    %zero = "onnx.Constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    %m1 = "onnx.MatMul"(%a, %wm1) : (tensor<1x4xf32>, tensor<4x4xf32>) -> tensor<1x4xf32>
    %s1 = "onnx.Reshape"(%m1, %shape4) : (tensor<1x4xf32>, tensor<1xi64>) -> tensor<4xf32>
    %u = "onnx.Upsample"(%c, %s1) {mode = "nearest"} : (tensor<1x4x8x8xf32>, tensor<4xf32>) -> tensor<1x4x16x16xf32>
    %m2 = "onnx.MatMul"(%b, %wm2) : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x1xf32>
    %lim = "onnx.Squeeze"(%m2, %axes) : (tensor<1x1xf32>, tensor<2xi64>) -> tensor<f32>
    %rg = "onnx.Range"(%zero, %lim, %one) : (tensor<f32>, tensor<f32>, tensor<f32>) -> tensor<?xf32>
    return %u, %rg : tensor<1x4x16x16xf32>, tensor<?xf32>
  }
}

// -----

// Large initializers arrive as a pointer into ORT-owned memory (location
// "*/_ORT_MEM_ADDR_/*", offset = address); this one is unreadable here (a null
// pointer with the wrong size) and keeps its Conv in f32.
// CHECK-LABEL: func.func @external_weight_wrong_size
// CHECK-NOT: f16
module {
  func.func @external_weight_wrong_size(%x: tensor<1x3x8x8xf32>) -> tensor<1x4x8x8xf32> {
    %w = "onnx.Constant"() {location = "*/_ORT_MEM_ADDR_/*", offset = 0 : i64, size = 8 : i64} : () -> tensor<4x3x1x1xf32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    return %c : tensor<1x4x8x8xf32>
  }
}

// -----

// Even with a matching byte size (4 * 3 * 1 * 1 * 4 = 48 bytes), standalone
// hip-mlir-opt has not authorized live process-memory backing storage, so
// neither a null address nor a non-null invalid address is dereferenced.
// CHECK-LABEL: func.func @external_weight_unauthorized_addr
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @external_weight_unauthorized_addr(%x: tensor<1x3x8x8xf32>) -> (tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) {
    %w_null = "onnx.Constant"() {location = "*/_ORT_MEM_ADDR_/*", offset = 0 : i64, size = 48 : i64} : () -> tensor<4x3x1x1xf32>
    %c0 = "onnx.Conv"(%x, %w_null) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    %w_bad = "onnx.Constant"() {location = "*/_ORT_MEM_ADDR_/*", offset = 4096 : i64, size = 48 : i64} : () -> tensor<4x3x1x1xf32>
    %c1 = "onnx.Conv"(%x, %w_bad) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    return %c0, %c1 : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>
  }
}

// -----

// A model that already has f16 tensors is left exactly as it is.
// CHECK-LABEL: func.func @already_half
// CHECK-NOT: onnx.Cast
// CHECK: "onnx.Conv"(%{{.*}}, %{{.*}}) {{.*}} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
module {
  func.func @already_half(%x: tensor<1x3x8x8xf32>, %h: tensor<2xf16>) -> tensor<1x4x8x8xf32> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    return %c : tensor<1x4x8x8xf32>
  }
}

// -----

// A Conv reading a DequantizeLinear result is pinned in f32 (see
// test_onnx_fp16_compute_qdq.mlir for full QDQ region and non-QDQ quant tests).
// CHECK-LABEL: func.func @quantized
// CHECK-NOT: f16
// CHECK-NOT: onnx.Cast
module {
  func.func @quantized(%x: tensor<1x3x8x8xf32>, %s: tensor<f32>, %z: tensor<i8>) -> tensor<1x4x8x8xf32> {
    %q = "onnx.QuantizeLinear"(%x, %s, %z) : (tensor<1x3x8x8xf32>, tensor<f32>, tensor<i8>) -> tensor<1x3x8x8xi8>
    %dq = "onnx.DequantizeLinear"(%q, %s, %z) : (tensor<1x3x8x8xi8>, tensor<f32>, tensor<i8>) -> tensor<1x3x8x8xf32>
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %c = "onnx.Conv"(%dq, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    return %c : tensor<1x4x8x8xf32>
  }
}

// -----

// When f64 survives into onnx-fp16-compute (e.g. demote-f64=false), f64 ops
// stay f64 islands: an f16 Conv result casts back to f32 before the f64 Cast,
// never emitting an f16 -> f64 cast.
// CHECK-LABEL: func.func @f64_island
// CHECK: %[[C:.*]] = "onnx.Conv"({{.*}}) {{.*}} -> tensor<1x4x8x8xf16>
// CHECK: %[[CF:.*]] = "onnx.Cast"(%[[C]]) {to = f32} : (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf32>
// CHECK: %[[D:.*]] = "onnx.Cast"(%[[CF]]) {to = f64} : (tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf64>
// CHECK: return %[[D]]
module {
  func.func @f64_island(%x: tensor<1x3x8x8xf32>) -> tensor<1x4x8x8xf64> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<4x3x1x1xf32>} : () -> tensor<4x3x1x1xf32>
    %c = "onnx.Conv"(%x, %w) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<1x3x8x8xf32>, tensor<4x3x1x1xf32>) -> tensor<1x4x8x8xf32>
    %d = "onnx.Cast"(%c) {to = f64} : (tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf64>
    return %d : tensor<1x4x8x8xf64>
  }
}
