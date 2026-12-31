// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-infer-loop-body-shapes %s | FileCheck %s

// What this file tests
// --------------------
// The `--hip-infer-loop-body-shapes` pass (lib/Dialect/Hip/Transforms/
// InferLoopBodyShapesPass.cpp), which rank-establishes `tensor<*xT>`
// values inside outlined `hip.loop` body functions BEFORE
// `convert-onnx-to-hip`:
//
//   - forward `onnx.Concat` shape rule ranks an unranked loop-carried
//     output from its ranked operands (`forward_concat`),
//   - loop-contract backstop ranks a returned value from $v_init when no
//     forward rule applies (`backstop_no_rule`),
//   - non-passthrough loops put cond_out at return slot 0 and v_carry at
//     slot 1 (`non_passthrough`),
//   - no-op when the body is already fully ranked (`already_ranked`),
//   - a main-graph Reshape whose shape vector has a static length gets
//     that rank, and ops that copy the shape pick it up
//     (`reshape_rank_from_shape`). A dynamic-length shape vector does
//     not (`reshape_rank_unknown`).
//   - AveragePool writes the pooled spatial size, an opset-7 Upsample
//     reads its scales attribute, and a Slice with runtime bounds keeps
//     the stored shape (`average_pool_static`, `upsample_scales_attribute`,
//     `slice_keeps_stored_shape`).
//   - A Pad whose pads are not constants keeps the input rank with each
//     padded axis dynamic (`pad_runtime_pads`), and stays unranked in the
//     forms pad lowering cannot size (`pad_runtime_pads_stay_unranked`,
//     `pad_no_axis_stays_unranked`).
//   - a constant Slice that feeds hip.loop updates the loop result and the
//     body signature to the refined v_init (`loop_follows_refined_slice`).
//   - binary Min and Max broadcast like Add, so an unranked tail after a
//     ranked producer gets a rank (`min_max_broadcast`). A later input can
//     still expand that shape (`min_variadic_broadcast`).
//   - Squeeze of a ranked input ranks an unranked result, including when
//     the dropped axis is dynamic (`squeeze_unit_axis`,
//     `squeeze_dynamic_axis_feeds_reshape`). Negative and repeated axes are
//     normalized first (`squeeze_negative_and_multiple`,
//     `squeeze_duplicate_axes`).
//   - A Slice whose bounds are not constants keeps the input rank with
//     each sliced axis dynamic, and the ops after it get their rank
//     (`slice_runtime_bounds`, `slice_runtime_ends_feed_add`). It stays
//     unranked in the forms slice lowering cannot size exactly
//     (`slice_runtime_bounds_stay_unranked`).
//   - Einsum gets one axis per output letter, explicit or implicit, with
//     the extent the operands give the letter (`einsum_explicit_output`,
//     `einsum_extent_from_other_operand`, `einsum_implicit_output`,
//     `einsum_ellipsis_broadcast`). An unranked operand or an equation
//     that does not fit the operands leaves the result alone
//     (`einsum_stays_unranked`).
//   - HardSigmoid keeps its input shape, so the Mul that gates a ranked
//     value with it is ranked too (`hard_sigmoid_gate`). A global pool keeps
//     N and C over unit spatial dims (`global_pool_unit_spatial`). Gemm is
//     rows of A by columns of B after the transposes, and stays unranked
//     when A is (`gemm_rows_and_columns`, `gemm_unranked_a_stays_unranked`).

// -----------------------------------------------------------------------
// Forward Concat rule: Concat((1x?x1152, ?x?x?), axis=1) -> 1x?x1152.
// Non-axis dims prefer any operand's literal extent; axis dim is dynamic
// because one operand is dynamic there.
// -----------------------------------------------------------------------
func.func @forward_concat(%ctx: !hip.context, %M: index, %cond: i1,
                          %acc: tensor<1x?x1152xf16>,
                          %other: tensor<?x?x?xf16>) -> tensor<1x?x1152xf16> {
  %r = hip.loop(%ctx, %M, %cond)
                 iter_args(%acc : tensor<1x?x1152xf16>)
                 captures(%other : tensor<?x?x?xf16>)
                 -> (tensor<1x?x1152xf16>)
                 body @body_concat
                 {num_loop_carried = 1 : i32, cond_is_passthrough}
  return %r : tensor<1x?x1152xf16>
}

// CHECK-LABEL: func.func private @body_concat
// CHECK-SAME:    -> tensor<1x?x1152xf16>
// CHECK:         %[[R:.*]] = "onnx.Concat"
// CHECK-SAME:      -> tensor<1x?x1152xf16>
// CHECK:         return %[[R]] : tensor<1x?x1152xf16>
func.func private @body_concat(%ctx: !hip.context, %iter: tensor<i64>,
                               %cond_in: tensor<ui8>,
                               %acc: tensor<1x?x1152xf16>,
                               %other: tensor<?x?x?xf16>) -> tensor<*xf16> {
  %r = "onnx.Concat"(%acc, %other) {axis = 1 : si64} :
         (tensor<1x?x1152xf16>, tensor<?x?x?xf16>) -> tensor<*xf16>
  return %r : tensor<*xf16>
}

// -----------------------------------------------------------------------
// Loop-contract backstop: an op with no forward rule still gets its
// returned (loop-carried) result ranked from $v_init.
// -----------------------------------------------------------------------
func.func @backstop_no_rule(%ctx: !hip.context, %M: index, %cond: i1,
                            %acc: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = hip.loop(%ctx, %M, %cond)
                 iter_args(%acc : tensor<4x8xf32>)
                 -> (tensor<4x8xf32>)
                 body @body_backstop
                 {num_loop_carried = 1 : i32, cond_is_passthrough}
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @body_backstop
// CHECK-SAME:    -> tensor<4x8xf32>
// CHECK:         %[[R:.*]] = "onnx.NoRuleOp"
// CHECK-SAME:      -> tensor<4x8xf32>
// CHECK:         return %[[R]] : tensor<4x8xf32>
func.func private @body_backstop(%ctx: !hip.context, %iter: tensor<i64>,
                                 %cond_in: tensor<ui8>,
                                 %acc: tensor<4x8xf32>) -> tensor<*xf32> {
  %r = "onnx.NoRuleOp"(%acc) : (tensor<4x8xf32>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}

// -----------------------------------------------------------------------
// Non-passthrough loop: return slot 0 is cond_out, v_carry is slot 1.
// -----------------------------------------------------------------------
func.func @non_passthrough(%ctx: !hip.context, %M: index, %cond: i1,
                           %acc: tensor<1x?x1152xf16>,
                           %other: tensor<?x?x?xf16>) -> tensor<1x?x1152xf16> {
  %r = hip.loop(%ctx, %M, %cond)
                 iter_args(%acc : tensor<1x?x1152xf16>)
                 captures(%other : tensor<?x?x?xf16>)
                 -> (tensor<1x?x1152xf16>)
                 body @body_non_passthrough
                 {num_loop_carried = 1 : i32}
  return %r : tensor<1x?x1152xf16>
}

// CHECK-LABEL: func.func private @body_non_passthrough
// CHECK-SAME:    -> (tensor<ui8>, tensor<1x?x1152xf16>)
// CHECK:         %[[R:.*]] = "onnx.Concat"
// CHECK-SAME:      -> tensor<1x?x1152xf16>
// CHECK:         return %{{.*}}, %[[R]] : tensor<ui8>, tensor<1x?x1152xf16>
func.func private @body_non_passthrough(%ctx: !hip.context, %iter: tensor<i64>,
                                        %cond_in: tensor<ui8>,
                                        %acc: tensor<1x?x1152xf16>,
                                        %other: tensor<?x?x?xf16>)
    -> (tensor<ui8>, tensor<*xf16>) {
  %r = "onnx.Concat"(%acc, %other) {axis = 1 : si64} :
         (tensor<1x?x1152xf16>, tensor<?x?x?xf16>) -> tensor<*xf16>
  return %cond_in, %r : tensor<ui8>, tensor<*xf16>
}

// -----------------------------------------------------------------------
// Already fully ranked: pass is a no-op (no type changes).
// -----------------------------------------------------------------------
func.func @already_ranked(%ctx: !hip.context, %M: index, %cond: i1,
                          %acc: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = hip.loop(%ctx, %M, %cond)
                 iter_args(%acc : tensor<4x8xf32>)
                 -> (tensor<4x8xf32>)
                 body @body_ranked
                 {num_loop_carried = 1 : i32, cond_is_passthrough}
  return %r : tensor<4x8xf32>
}

// CHECK-LABEL: func.func private @body_ranked
// CHECK-SAME:    -> tensor<4x8xf32>
// CHECK:         return %{{.*}} : tensor<4x8xf32>
func.func private @body_ranked(%ctx: !hip.context, %iter: tensor<i64>,
                               %cond_in: tensor<ui8>,
                               %acc: tensor<4x8xf32>) -> tensor<4x8xf32> {
  return %acc : tensor<4x8xf32>
}

// -----------------------------------------------------------------------
// Main graph, no loop. The shape vector length is the Reshape result rank.
// Cast copies that shape, MatMul keeps the weight's trailing extent, and
// ReduceMean drops nothing because keepdims = 1.
// -----------------------------------------------------------------------
// CHECK-LABEL: func.func @reshape_rank_from_shape
// CHECK-SAME:    -> tensor<?x?x1xf32>
// CHECK:         "onnx.Reshape"{{.*}} -> tensor<?x?x?xi64>
// CHECK:         "onnx.Cast"{{.*}} -> tensor<?x?x?xf32>
// CHECK:         "onnx.MatMul"{{.*}} -> tensor<?x?x768xf32>
// CHECK:         "onnx.ReduceMean"{{.*}} -> tensor<?x?x1xf32>
func.func @reshape_rank_from_shape(%x: tensor<?x256xi64>, %shape: tensor<3xi64>,
                                   %weight: tensor<768x768xf32>) -> tensor<*xf32> {
  %r = "onnx.Reshape"(%x, %shape) : (tensor<?x256xi64>, tensor<3xi64>) -> tensor<*xi64>
  %c = "onnx.Cast"(%r) {to = f32} : (tensor<*xi64>) -> tensor<*xf32>
  %m = "onnx.MatMul"(%c, %weight) : (tensor<*xf32>, tensor<768x768xf32>) -> tensor<*xf32>
  %y = "onnx.ReduceMean"(%m) {axes = [2], keepdims = 1 : si64} : (tensor<*xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// A shape vector of unknown length does not fix the rank.
// CHECK-LABEL: func.func @reshape_rank_unknown
// CHECK:         -> tensor<*xi64>
func.func @reshape_rank_unknown(%x: tensor<?x256xi64>, %shape: tensor<?xi64>) -> tensor<*xi64> {
  %r = "onnx.Reshape"(%x, %shape) : (tensor<?x256xi64>, tensor<?xi64>) -> tensor<*xi64>
  return %r : tensor<*xi64>
}

// Concat cannot establish a rank until its operands are ranked. The pass must
// decline that inference cleanly rather than dyn_casting a null type.
// CHECK-LABEL: func.func @concat_unranked_operands
// CHECK:         "onnx.Concat"{{.*}} -> tensor<*xf16>
func.func @concat_unranked_operands(%lhs: tensor<*xf16>,
                                    %rhs: tensor<*xf16>) -> tensor<*xf16> {
  %result = "onnx.Concat"(%lhs, %rhs) {axis = 1 : si64} :
      (tensor<*xf16>, tensor<*xf16>) -> tensor<*xf16>
  return %result : tensor<*xf16>
}

// `output_shape` fixes ConvTranspose spatial extents while the weight and
// group define its output channels.
// CHECK-LABEL: func.func @conv_transpose_output_shape
// CHECK:         "onnx.ConvTranspose"{{.*}} -> tensor<1x6x8x10xf32>
func.func @conv_transpose_output_shape(%x: tensor<1x4x3x4xf32>,
                                       %weight: tensor<4x3x4x4xf32>)
    -> tensor<*xf32> {
  %result = "onnx.ConvTranspose"(%x, %weight) {
      group = 2 : si64, output_shape = [8, 10]
    } : (tensor<1x4x3x4xf32>, tensor<4x3x4x4xf32>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// Constant entries of the shape vector are static dims. The runtime entry
// stays dynamic. Transpose then permutes those dims.
// CHECK-LABEL: func.func @reshape_static_shape_entries
// CHECK:         "onnx.Reshape"{{.*}} -> tensor<?x256x2xf32>
// CHECK:         "onnx.Transpose"{{.*}} -> tensor<2x?x256xf32>
func.func @reshape_static_shape_entries(%x: tensor<?x2xf32>, %batch: tensor<i64>) -> tensor<*xf32> {
  %c256 = "onnx.Constant"() {value = dense<256> : tensor<i64>} : () -> tensor<i64>
  %c2 = "onnx.Constant"() {value = dense<2> : tensor<i64>} : () -> tensor<i64>
  %b = "onnx.Unsqueeze"(%batch) {axes = [0]} : (tensor<i64>) -> tensor<1xi64>
  %d256 = "onnx.Unsqueeze"(%c256) {axes = [0]} : (tensor<i64>) -> tensor<1xi64>
  %d2 = "onnx.Unsqueeze"(%c2) {axes = [0]} : (tensor<i64>) -> tensor<1xi64>
  %shape = "onnx.Concat"(%b, %d256, %d2) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
  %r = "onnx.Reshape"(%x, %shape) : (tensor<?x2xf32>, tensor<3xi64>) -> tensor<*xf32>
  %t = "onnx.Transpose"(%r) {perm = [2, 0, 1]} : (tensor<*xf32>) -> tensor<*xf32>
  return %t : tensor<*xf32>
}

// Pad then Conv. Pads and the conv formula are static, so the unranked
// results become the concrete FNS-Candy shapes (224 padded by 4, 9x9 conv).
// CHECK-LABEL: func.func @pad_conv_static
// CHECK:         "onnx.Pad"{{.*}} -> tensor<1x3x232x232xf32>
// CHECK:         "onnx.Conv"{{.*}} -> tensor<1x32x224x224xf32>
// CHECK:         "onnx.InstanceNormalization"{{.*}} -> tensor<1x32x224x224xf32>
func.func @pad_conv_static(%x: tensor<1x3x224x224xf32>,
                          %w: tensor<32x3x9x9xf32>,
                          %b: tensor<32xf32>,
                          %scale: tensor<32xf32>,
                          %bias: tensor<32xf32>) -> tensor<*xf32> {
  %p = "onnx.Pad"(%x) {mode = "reflect", pads = [0, 0, 4, 4, 0, 0, 4, 4]}
      : (tensor<1x3x224x224xf32>) -> tensor<*xf32>
  %c = "onnx.Conv"(%p, %w, %b) {dilations = [1, 1], group = 1 : si64,
                                kernel_shape = [9, 9], pads = [0, 0, 0, 0],
                                strides = [1, 1]}
      : (tensor<*xf32>, tensor<32x3x9x9xf32>, tensor<32xf32>) -> tensor<*xf32>
  %n = "onnx.InstanceNormalization"(%c, %scale, %bias)
      : (tensor<*xf32>, tensor<32xf32>, tensor<32xf32>) -> tensor<*xf32>
  return %n : tensor<*xf32>
}

// Runtime pads keep the input rank and make each padded axis dynamic. The
// pad lowering needs a ranked result and reads the pads to size it. Without
// axes every axis is padded; with constant axes the others keep their
// extent, and the Relu after the Pad gets its rank.
// CHECK-LABEL: func.func @pad_runtime_pads
// CHECK:         "onnx.Pad"{{.*}} -> tensor<?x?x?x?xf32>
// CHECK:         "onnx.Pad"{{.*}} -> tensor<?x?x?x8xf32>
// CHECK:         "onnx.Relu"{{.*}} -> tensor<?x?x?x8xf32>
func.func @pad_runtime_pads(%x: tensor<?x64x64x8xf32>, %pads: tensor<8xi64>,
                            %some: tensor<4xi64>)
    -> (tensor<*xf32>, tensor<*xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %axes = "onnx.Constant"() {value = dense<[1, 2]> : tensor<2xi64>} : () -> tensor<2xi64>
  %all = "onnx.Pad"(%x, %pads, %none) {mode = "constant"}
      : (tensor<?x64x64x8xf32>, tensor<8xi64>, none) -> tensor<*xf32>
  %two = "onnx.Pad"(%x, %some, %none, %axes) {mode = "constant"}
      : (tensor<?x64x64x8xf32>, tensor<4xi64>, none, tensor<2xi64>)
        -> tensor<*xf32>
  %y = "onnx.Relu"(%two) : (tensor<*xf32>) -> tensor<*xf32>
  return %all, %y : tensor<*xf32>, tensor<*xf32>
}

// Forms the pad lowering cannot size stay unranked: runtime axes, pads
// without two entries per padded axis, and pads that are not int64.
// CHECK-LABEL: func.func @pad_runtime_pads_stay_unranked
// CHECK-COUNT-4: "onnx.Pad"{{.*}} -> tensor<*xf32>
func.func @pad_runtime_pads_stay_unranked(%x: tensor<?x64x64x8xf32>,
                                          %pads: tensor<8xi64>,
                                          %some: tensor<4xi64>,
                                          %open: tensor<?xi64>,
                                          %axes: tensor<2xi64>,
                                          %narrow: tensor<8xi32>)
    -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %runtime_axes = "onnx.Pad"(%x, %some, %none, %axes) {mode = "constant"}
      : (tensor<?x64x64x8xf32>, tensor<4xi64>, none, tensor<2xi64>)
        -> tensor<*xf32>
  %short_pads = "onnx.Pad"(%x, %some, %none) {mode = "constant"}
      : (tensor<?x64x64x8xf32>, tensor<4xi64>, none) -> tensor<*xf32>
  %open_pads = "onnx.Pad"(%x, %open, %none) {mode = "constant"}
      : (tensor<?x64x64x8xf32>, tensor<?xi64>, none) -> tensor<*xf32>
  %i32_pads = "onnx.Pad"(%x, %narrow, %none) {mode = "constant"}
      : (tensor<?x64x64x8xf32>, tensor<8xi32>, none) -> tensor<*xf32>
  return %runtime_axes, %short_pads, %open_pads, %i32_pads
      : tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>
}

// A Pad of no axis stays unranked too. The pad lowering reads an empty axes
// as every axis and would look for entries that empty pads do not have, and
// the runtime takes neither empty pads nor scalar data.
// CHECK-LABEL: func.func @pad_no_axis_stays_unranked
// CHECK-COUNT-2: "onnx.Pad"{{.*}} -> tensor<*xf32>
func.func @pad_no_axis_stays_unranked(%x: tensor<?x4xf32>,
                                      %scalar: tensor<f32>,
                                      %pads: tensor<0xi64>)
    -> (tensor<*xf32>, tensor<*xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %axes = "onnx.Constant"() {value = dense<> : tensor<0xi64>} : () -> tensor<0xi64>
  %empty_axes = "onnx.Pad"(%x, %pads, %none, %axes) {mode = "constant"}
      : (tensor<?x4xf32>, tensor<0xi64>, none, tensor<0xi64>) -> tensor<*xf32>
  %scalar_data = "onnx.Pad"(%scalar, %pads, %none) {mode = "constant"}
      : (tensor<f32>, tensor<0xi64>, none) -> tensor<*xf32>
  return %empty_axes, %scalar_data : tensor<*xf32>, tensor<*xf32>
}

// Upsample scales folded from Shape(x) * 2 / Shape(x), i.e. [1, 1, 2, 2].
// CHECK-LABEL: func.func @upsample_scales_from_shape
// CHECK:         "onnx.Upsample"{{.*}} -> tensor<1x128x112x112xf32>
func.func @upsample_scales_from_shape(%x: tensor<1x128x56x56xf32>) -> tensor<*xf32> {
  %two = "onnx.Constant"() {value = dense<2> : tensor<i64>} : () -> tensor<i64>
  %i2 = "onnx.Constant"() {value = dense<2> : tensor<i64>} : () -> tensor<i64>
  %i3 = "onnx.Constant"() {value = dense<3> : tensor<i64>} : () -> tensor<i64>
  %ones = "onnx.Constant"() {value = dense<[1.0, 1.0]> : tensor<2xf32>} : () -> tensor<2xf32>
  %sh = "onnx.Shape"(%x) : (tensor<1x128x56x56xf32>) -> tensor<*xi64>
  %h = "onnx.Gather"(%sh, %i2) {axis = 0 : si64} : (tensor<*xi64>, tensor<i64>) -> tensor<*xi64>
  %w = "onnx.Gather"(%sh, %i3) {axis = 0 : si64} : (tensor<*xi64>, tensor<i64>) -> tensor<*xi64>
  %h2 = "onnx.Mul"(%h, %two) : (tensor<*xi64>, tensor<i64>) -> tensor<*xi64>
  %w2 = "onnx.Mul"(%w, %two) : (tensor<*xi64>, tensor<i64>) -> tensor<*xi64>
  %hf = "onnx.Cast"(%h2) {to = 1 : si64} : (tensor<*xi64>) -> tensor<*xf32>
  %wf = "onnx.Cast"(%w2) {to = 1 : si64} : (tensor<*xi64>) -> tensor<*xf32>
  %hfloor = "onnx.Floor"(%hf) : (tensor<*xf32>) -> tensor<*xf32>
  %wfloor = "onnx.Floor"(%wf) : (tensor<*xf32>) -> tensor<*xf32>
  %hu = "onnx.Unsqueeze"(%hfloor) {axes = [0]} : (tensor<*xf32>) -> tensor<*xf32>
  %wu = "onnx.Unsqueeze"(%wfloor) {axes = [0]} : (tensor<*xf32>) -> tensor<*xf32>
  %hw = "onnx.Concat"(%hu, %wu) {axis = 0 : si64} : (tensor<*xf32>, tensor<*xf32>) -> tensor<*xf32>
  %spatial = "onnx.Slice"(%sh) {axes = [0], starts = [2], ends = [4]}
      : (tensor<*xi64>) -> tensor<*xi64>
  %spatialf = "onnx.Cast"(%spatial) {to = 1 : si64} : (tensor<*xi64>) -> tensor<*xf32>
  %scaleshw = "onnx.Div"(%hw, %spatialf) : (tensor<*xf32>, tensor<*xf32>) -> tensor<*xf32>
  %scales = "onnx.Concat"(%ones, %scaleshw) {axis = 0 : si64}
      : (tensor<2xf32>, tensor<*xf32>) -> tensor<*xf32>
  %y = "onnx.Upsample"(%x, %scales) {mode = "nearest"}
      : (tensor<1x128x56x56xf32>, tensor<*xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// Upsample results may already have rank but retain dynamic dimensions. Fold
// constant f16 scales through Div, Concat, and Cast to refine those dimensions.
// CHECK-LABEL: func.func @upsample_refines_dynamic_dims
// CHECK:         "onnx.Upsample"{{.*}} -> tensor<1x3x36x42xf32>
// CHECK:         "onnx.Cast"{{.*}} -> tensor<1x3x36x42xf16>
func.func @upsample_refines_dynamic_dims(%x: tensor<1x3x18x21xf32>) -> tensor<?x?x?x?xf16> {
  %one = "onnx.Constant"() {value = dense<1.0> : tensor<2xf16>} : () -> tensor<2xf16>
  %input = "onnx.Constant"() {value = dense<[18.0, 21.0]> : tensor<2xf16>} : () -> tensor<2xf16>
  %output = "onnx.Constant"() {value = dense<[36.0, 42.0]> : tensor<2xf16>} : () -> tensor<2xf16>
  %spatial_scales = "onnx.Div"(%output, %input) : (tensor<2xf16>, tensor<2xf16>) -> tensor<2xf16>
  %scales_f16 = "onnx.Concat"(%one, %spatial_scales) {axis = 0 : si64}
      : (tensor<2xf16>, tensor<2xf16>) -> tensor<4xf16>
  %scales = "onnx.Cast"(%scales_f16) {to = f32} : (tensor<4xf16>) -> tensor<4xf32>
  %upsample = "onnx.Upsample"(%x, %scales) {mode = "nearest"}
      : (tensor<1x3x18x21xf32>, tensor<4xf32>) -> tensor<?x?x?x?xf32>
  %result = "onnx.Cast"(%upsample) {to = f16}
      : (tensor<?x?x?x?xf32>) -> tensor<?x?x?x?xf16>
  return %result : tensor<?x?x?x?xf16>
}

// AveragePool of 1x64x512x512 with kernel 2 and stride 2 is 1x64x256x256.
// CHECK-LABEL: func.func @average_pool_static
// CHECK:         "onnx.AveragePool"{{.*}} -> tensor<1x64x256x256xf32>
func.func @average_pool_static(%x: tensor<1x64x512x512xf32>) -> tensor<*xf32> {
  %y = "onnx.AveragePool"(%x) {auto_pad = "NOTSET", kernel_shape = [2, 2],
                               pads = [0, 0, 0, 0], strides = [2, 2]}
      : (tensor<1x64x512x512xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// Opset 7-8 Upsample has no scales input. The scales attribute doubles H and W.
// CHECK-LABEL: func.func @upsample_scales_attribute
// CHECK:         "onnx.Upsample"{{.*}} -> tensor<1x64x112x112xf32>
func.func @upsample_scales_attribute(%x: tensor<1x64x56x56xf32>) -> tensor<*xf32> {
  %y = "onnx.Upsample"(%x) {mode = "nearest",
       scales = [1.0 : f32, 1.0 : f32, 2.0 : f32, 2.0 : f32]}
      : (tensor<1x64x56x56xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// Gemma Slice. starts/ends/axes are runtime tensors, so the rule returns no
// type and the stored 32 stays. It must not become tensor<?x?x?x?xf16>.
// CHECK-LABEL: func.func @slice_keeps_stored_shape
// CHECK:         "onnx.Slice"{{.*}} -> tensor<1x?x12x32xf16>
func.func @slice_keeps_stored_shape(%x: tensor<1x?x12x64xf16>,
                                    %starts: tensor<1xi64>,
                                    %ends: tensor<1xi64>,
                                    %axes: tensor<1xi64>) -> tensor<1x?x12x32xf16> {
  %y = "onnx.Slice"(%x, %starts, %ends, %axes)
      : (tensor<1x?x12x64xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<1x?x12x32xf16>
  return %y : tensor<1x?x12x32xf16>
}

// The same Slice fills a dynamic axis when starts/ends/axes are constants.
// CHECK-LABEL: func.func @slice_constant_bounds
// CHECK:         "onnx.Slice"{{.*}} -> tensor<1x?x12x32xf16>
func.func @slice_constant_bounds(%x: tensor<1x?x12x64xf16>) -> tensor<1x?x12x?xf16> {
  %starts = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %ends = "onnx.Constant"() {value = dense<32> : tensor<1xi64>} : () -> tensor<1xi64>
  %axes = "onnx.Constant"() {value = dense<3> : tensor<1xi64>} : () -> tensor<1xi64>
  %y = "onnx.Slice"(%x, %starts, %ends, %axes)
      : (tensor<1x?x12x64xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<1x?x12x?xf16>
  return %y : tensor<1x?x12x?xf16>
}

// MaskRCNN box decode: ends = INT64_MAX ("to the end") with step 2 keeps
// columns 1 and 3 of a ?x4 box tensor, not zero columns.
// CHECK-LABEL: func.func @slice_int64_max_end
// CHECK:         "onnx.Slice"{{.*}} -> tensor<?x2xf32>
func.func @slice_int64_max_end(%x: tensor<?x4xf32>) -> tensor<*xf32> {
  %starts = "onnx.Constant"() {value = dense<1> : tensor<1xi64>} : () -> tensor<1xi64>
  %ends = "onnx.Constant"() {value = dense<9223372036854775807> : tensor<1xi64>} : () -> tensor<1xi64>
  %axes = "onnx.Constant"() {value = dense<1> : tensor<1xi64>} : () -> tensor<1xi64>
  %steps = "onnx.Constant"() {value = dense<2> : tensor<1xi64>} : () -> tensor<1xi64>
  %y = "onnx.Slice"(%x, %starts, %ends, %axes, %steps)
      : (tensor<?x4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// Qwen attn_output. The Slice axis is dynamic, so constant starts = ends = 0
// keep that axis as `?` and copy the static dims. hip.loop was outlined while
// v_init was still tensor<?x?x?xf16>; its result and the body must follow.
// CHECK-LABEL: func.func @loop_follows_refined_slice
// CHECK-SAME:    -> tensor<1x?x1152xf16>
// CHECK:         "onnx.Slice"{{.*}} -> tensor<1x?x1152xf16>
// CHECK:         iter_args(%{{.*}} : tensor<1x?x1152xf16>)
// CHECK:         -> (tensor<1x?x1152xf16>)
// CHECK:         return {{.*}} : tensor<1x?x1152xf16>
func.func @loop_follows_refined_slice(%ctx: !hip.context, %M: index, %cond: i1,
                                      %x: tensor<1x?x1152xf16>) -> tensor<?x?x?xf16> {
  %starts = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %ends = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %axes = "onnx.Constant"() {value = dense<1> : tensor<1xi64>} : () -> tensor<1xi64>
  %slice = "onnx.Slice"(%x, %starts, %ends, %axes)
      : (tensor<1x?x1152xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<?x?x?xf16>
  %r = hip.loop(%ctx, %M, %cond)
                 iter_args(%slice : tensor<?x?x?xf16>)
                 -> (tensor<?x?x?xf16>)
                 body @body_slice_carry
                 {num_loop_carried = 1 : i32, cond_is_passthrough}
  return %r : tensor<?x?x?xf16>
}

// CHECK-LABEL: func.func private @body_slice_carry
// CHECK-SAME:    -> tensor<1x?x1152xf16>
// CHECK:         return %{{.*}} : tensor<1x?x1152xf16>
func.func private @body_slice_carry(%ctx: !hip.context, %iter: tensor<i64>,
                                    %cond_in: tensor<ui8>,
                                    %acc: tensor<?x?x?xf16>) -> tensor<?x?x?xf16> {
  return %acc : tensor<?x?x?xf16>
}

// Binary Min/Max use the same broadcast rule as Add. The result rank comes
// from the ranked producers; the unranked tail then follows.
// CHECK-LABEL: func.func @min_max_broadcast
// CHECK:         "onnx.Min"{{.*}} -> tensor<1x3x512x512xf32>
// CHECK:         "onnx.Sub"{{.*}} -> tensor<1x3x512x512xf32>
// CHECK:         "onnx.Add"{{.*}} -> tensor<1x3x512x512xf32>
// CHECK:         "onnx.Max"{{.*}} -> tensor<1x3x512x512xf32>
// CHECK:         "onnx.Transpose"{{.*}} -> tensor<1x512x512x3xf32>
func.func @min_max_broadcast(%lhs: tensor<1x3x512x512xf32>,
                             %rhs: tensor<1x3x512x512xf32>,
                             %bias: tensor<1x1x1x1xf32>) -> tensor<*xf32> {
  %min = "onnx.Min"(%lhs, %rhs)
      : (tensor<1x3x512x512xf32>, tensor<1x3x512x512xf32>) -> tensor<*xf32>
  %sub = "onnx.Sub"(%min, %min) : (tensor<*xf32>, tensor<*xf32>) -> tensor<*xf32>
  %add = "onnx.Add"(%bias, %sub)
      : (tensor<1x1x1x1xf32>, tensor<*xf32>) -> tensor<*xf32>
  %max = "onnx.Max"(%min, %add) : (tensor<*xf32>, tensor<*xf32>) -> tensor<*xf32>
  %y = "onnx.Transpose"(%max) {perm = [0, 2, 3, 1]}
      : (tensor<*xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// A later input can raise the size or the rank. An unranked input blocks
// inference, so the result type already on that Min stays.
// CHECK-LABEL: func.func @min_variadic_broadcast
// CHECK:         "onnx.Min"{{.*}} -> tensor<3xf32>
// CHECK:         "onnx.Max"{{.*}} -> tensor<1x3xf32>
// CHECK:         "onnx.Min"{{.*}} -> tensor<?xf32>
func.func @min_variadic_broadcast(%a: tensor<1xf32>, %b: tensor<1xf32>,
                                  %wide: tensor<3xf32>, %row: tensor<1x3xf32>,
                                  %unknown: tensor<*xf32>) -> tensor<?xf32> {
  %sized = "onnx.Min"(%a, %b, %wide)
      : (tensor<1xf32>, tensor<1xf32>, tensor<3xf32>) -> tensor<?xf32>
  %ranked = "onnx.Max"(%wide, %a, %row)
      : (tensor<3xf32>, tensor<1xf32>, tensor<1x3xf32>) -> tensor<*xf32>
  %open = "onnx.Min"(%a, %b, %unknown)
      : (tensor<1xf32>, tensor<1xf32>, tensor<*xf32>) -> tensor<?xf32>
  return %open : tensor<?xf32>
}

// Squeeze of a static unit axis. The unranked result takes the kept dims.
// CHECK-LABEL: func.func @squeeze_unit_axis
// CHECK:         "onnx.Squeeze"{{.*}} -> tensor<?x?x4xf32>
func.func @squeeze_unit_axis(%x: tensor<?x?x1x4xf32>) -> tensor<*xf32> {
  %y = "onnx.Squeeze"(%x) {axes = [2]} : (tensor<?x?x1x4xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// Dropping a dynamic axis still fixes the rank. Shape of that result has a
// static length, so the following Reshape gets the same rank.
// CHECK-LABEL: func.func @squeeze_dynamic_axis_feeds_reshape
// CHECK:         "onnx.Squeeze"{{.*}} -> tensor<?x?x?xf32>
// CHECK:         "onnx.Shape"{{.*}} -> tensor<3xi64>
// CHECK:         "onnx.Reshape"{{.*}} -> tensor<?x?x?xf32>
func.func @squeeze_dynamic_axis_feeds_reshape(%x: tensor<?x?x?x?xf32>,
                                              %data: tensor<?x4xf32>) -> tensor<*xf32> {
  %squeezed = "onnx.Squeeze"(%x) {axes = [0]}
      : (tensor<?x?x?x?xf32>) -> tensor<*xf32>
  %shape = "onnx.Shape"(%squeezed) : (tensor<*xf32>) -> tensor<?xi64>
  %reshaped = "onnx.Reshape"(%data, %shape)
      : (tensor<?x4xf32>, tensor<?xi64>) -> tensor<*xf32>
  return %reshaped : tensor<*xf32>
}

// Runtime starts and ends keep the input rank and make each sliced axis
// dynamic, which is the type slice lowering gives an unranked result. The
// lowering reads the bounds to size it, so tensor<10xf32> sliced from 2 to
// 5 is a length-3 tensor. Omitted axes are the leading len(starts) axes.
// CHECK-LABEL: func.func @slice_runtime_bounds
// CHECK:         "onnx.Slice"{{.*}} -> tensor<?xf32>
func.func @slice_runtime_bounds(%x: tensor<10xf32>,
                                %starts: tensor<1xi64>,
                                %ends: tensor<1xi64>) -> tensor<*xf32> {
  %y = "onnx.Slice"(%x, %starts, %ends)
      : (tensor<10xf32>, tensor<1xi64>, tensor<1xi64>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// Two slices that trim a padded grid back to a runtime height and width.
// Only the sliced axis of each becomes dynamic, and the Add after them gets
// its rank.
// CHECK-LABEL: func.func @slice_runtime_ends_feed_add
// CHECK:         "onnx.Slice"{{.*}} -> tensor<?x?x70x8xf32>
// CHECK:         "onnx.Slice"{{.*}} -> tensor<?x?x?x8xf32>
// CHECK:         "onnx.Add"{{.*}} -> tensor<?x?x?x8xf32>
func.func @slice_runtime_ends_feed_add(%x: tensor<?x70x70x8xf32>,
                                       %skip: tensor<?x64x64x8xf32>,
                                       %height: tensor<1xi64>,
                                       %width: tensor<1xi64>) -> tensor<*xf32> {
  %zero = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %one = "onnx.Constant"() {value = dense<1> : tensor<1xi64>} : () -> tensor<1xi64>
  %two = "onnx.Constant"() {value = dense<2> : tensor<1xi64>} : () -> tensor<1xi64>
  %rows = "onnx.Slice"(%x, %zero, %height, %one, %one)
      : (tensor<?x70x70x8xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>,
         tensor<1xi64>) -> tensor<*xf32>
  %cols = "onnx.Slice"(%rows, %zero, %width, %two, %one)
      : (tensor<*xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>,
         tensor<1xi64>) -> tensor<*xf32>
  %y = "onnx.Add"(%skip, %cols)
      : (tensor<?x64x64x8xf32>, tensor<*xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// Forms slice lowering cannot size exactly stay unranked, so it declines
// them instead of sizing a ranked result from the input extent: runtime
// axes, a negative step, axes that are constant only after folding a Cast,
// and bounds without one entry per axis. One value for both bounds stays
// unranked as well: the lowering makes that an exact empty tensor, while a
// ranked result would keep the input extent as capacity.
// CHECK-LABEL: func.func @slice_runtime_bounds_stay_unranked
// CHECK-COUNT-5: "onnx.Slice"{{.*}} -> tensor<*xf32>
func.func @slice_runtime_bounds_stay_unranked(%x: tensor<8x10xf32>,
                                              %starts: tensor<1xi64>,
                                              %ends: tensor<1xi64>,
                                              %axes: tensor<1xi64>,
                                              %open: tensor<?xi64>,
                                              %open_ends: tensor<?xi64>)
    -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>,
        tensor<*xf32>) {
  %one = "onnx.Constant"() {value = dense<1> : tensor<1xi64>} : () -> tensor<1xi64>
  %back = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
  %runtime_axes = "onnx.Slice"(%x, %starts, %ends, %axes)
      : (tensor<8x10xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<*xf32>
  %negative_step = "onnx.Slice"(%x, %starts, %ends, %one, %back)
      : (tensor<8x10xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>,
         tensor<1xi64>) -> tensor<*xf32>
  %cast_axes = "onnx.Cast"(%one) {to = 7 : si64} : (tensor<1xi64>) -> tensor<1xi64>
  %folded_axes = "onnx.Slice"(%x, %starts, %ends, %cast_axes)
      : (tensor<8x10xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<*xf32>
  %open_bounds = "onnx.Slice"(%x, %open, %open_ends, %one)
      : (tensor<8x10xf32>, tensor<?xi64>, tensor<?xi64>, tensor<1xi64>)
        -> tensor<*xf32>
  %same_bounds = "onnx.Slice"(%x, %starts, %starts, %one)
      : (tensor<8x10xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>)
        -> tensor<*xf32>
  return %runtime_axes, %negative_step, %folded_axes, %open_bounds, %same_bounds
      : tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>
}

// Negative axes are normalized, then both are dropped. A repeated axis is
// not merged: the result stays unranked.
// CHECK-LABEL: func.func @squeeze_negative_and_multiple
// CHECK:         "onnx.Squeeze"{{.*}} -> tensor<?x4xf32>
func.func @squeeze_negative_and_multiple(%x: tensor<1x?x1x4xf32>) -> tensor<*xf32> {
  %y = "onnx.Squeeze"(%x) {axes = [-4, -2]} : (tensor<1x?x1x4xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// CHECK-LABEL: func.func @squeeze_duplicate_axes
// CHECK:         "onnx.Squeeze"{{.*}} -> tensor<*xf32>
func.func @squeeze_duplicate_axes(%x: tensor<?x?x1x4xf32>) -> tensor<*xf32> {
  %y = "onnx.Squeeze"(%x) {axes = [2, -2]} : (tensor<?x?x1x4xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// ConstantOfShape: a constant shape vector gives static extents; a runtime
// one of static length fixes only the rank.
// CHECK-LABEL: func.func @constant_of_shape_extents
// CHECK:         "onnx.ConstantOfShape"{{.*}} -> tensor<2x3xf32>
// CHECK:         "onnx.ConstantOfShape"{{.*}} -> tensor<?x?x?xf32>
func.func @constant_of_shape_extents(%s: tensor<3xi64>)
    -> (tensor<*xf32>, tensor<*xf32>) {
  %c = "onnx.Constant"() {value = dense<[2, 3]> : tensor<2xi64>} : () -> tensor<2xi64>
  %a = "onnx.ConstantOfShape"(%c) {value = dense<0.0> : tensor<1xf32>}
      : (tensor<2xi64>) -> tensor<*xf32>
  %b = "onnx.ConstantOfShape"(%s) {value = dense<0.0> : tensor<1xf32>}
      : (tensor<3xi64>) -> tensor<*xf32>
  return %a, %b : tensor<*xf32>, tensor<*xf32>
}

// Expand broadcasts the input against the shape vector: a 1 in the shape
// keeps the input dim, and a longer shape adds leading dims.
// CHECK-LABEL: func.func @expand_broadcast
// CHECK:         "onnx.Expand"{{.*}} -> tensor<2x3x4xf32>
func.func @expand_broadcast(%x: tensor<1x4xf32>) -> tensor<*xf32> {
  %s = "onnx.Constant"() {value = dense<[2, 3, 1]> : tensor<3xi64>} : () -> tensor<3xi64>
  %y = "onnx.Expand"(%x, %s) : (tensor<1x4xf32>, tensor<3xi64>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// NonZero: one row per input dim, a runtime count of columns.
// CHECK-LABEL: func.func @nonzero_rows
// CHECK:         "onnx.NonZero"{{.*}} -> tensor<2x?xi64>
func.func @nonzero_rows(%x: tensor<?x3xf32>) -> tensor<*xi64> {
  %y = "onnx.NonZero"(%x) : (tensor<?x3xf32>) -> tensor<*xi64>
  return %y : tensor<*xi64>
}

// Flatten folds dims before `axis` into the first output dim; a dynamic dim
// makes its side dynamic.
// CHECK-LABEL: func.func @flatten_axis
// CHECK:         "onnx.Flatten"{{.*}} -> tensor<6x20xf32>
// CHECK:         "onnx.Flatten"{{.*}} -> tensor<?x12xf32>
func.func @flatten_axis(%x: tensor<2x3x4x5xf32>, %d: tensor<?x3x4xf32>)
    -> (tensor<*xf32>, tensor<*xf32>) {
  %a = "onnx.Flatten"(%x) {axis = 2 : si64} : (tensor<2x3x4x5xf32>) -> tensor<*xf32>
  %b = "onnx.Flatten"(%d) {axis = -2 : si64} : (tensor<?x3x4xf32>) -> tensor<*xf32>
  return %a, %b : tensor<*xf32>, tensor<*xf32>
}

// TopK: both results keep the input shape with a constant k on `axis`.
// CHECK-LABEL: func.func @topk_constant_k
// CHECK:         "onnx.TopK"{{.*}} -> (tensor<?x10xf32>, tensor<?x10xi64>)
func.func @topk_constant_k(%x: tensor<?x100xf32>) -> (tensor<*xf32>, tensor<*xi64>) {
  %k = "onnx.Constant"() {value = dense<10> : tensor<1xi64>} : () -> tensor<1xi64>
  %v, %i = "onnx.TopK"(%x, %k) {axis = 1 : si64, largest = 1 : si64, sorted = 1 : si64}
      : (tensor<?x100xf32>, tensor<1xi64>) -> (tensor<*xf32>, tensor<*xi64>)
  return %v, %i : tensor<*xf32>, tensor<*xi64>
}

// Clip keeps the input shape; Where broadcasts all three operands.
// CHECK-LABEL: func.func @clip_and_where
// CHECK:         "onnx.Clip"{{.*}} -> tensor<?x4xf32>
// CHECK:         "onnx.Where"{{.*}} -> tensor<?x4xf32>
func.func @clip_and_where(%x: tensor<?x4xf32>, %c: tensor<?x1xi1>,
                          %a: tensor<1x4xf32>, %b: tensor<f32>)
    -> (tensor<*xf32>, tensor<*xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %y = "onnx.Clip"(%x, %none, %none) : (tensor<?x4xf32>, none, none) -> tensor<*xf32>
  %w = "onnx.Where"(%c, %a, %b) : (tensor<?x1xi1>, tensor<1x4xf32>, tensor<f32>) -> tensor<*xf32>
  return %y, %w : tensor<*xf32>, tensor<*xf32>
}

// Einsum: one result axis per output letter, with the extent the operands
// give that letter. `b` is dynamic, and `k` comes from the second operand.
// The op after it then gets its rank too.
// CHECK-LABEL: func.func @einsum_explicit_output
// CHECK:         "onnx.Einsum"{{.*}} -> tensor<?x14x14x27xf16>
// CHECK:         "onnx.Relu"{{.*}} -> tensor<?x14x14x27xf16>
func.func @einsum_explicit_output(%x: tensor<?x14x14x64xf16>,
                                  %r: tensor<14x27x64xf16>) -> tensor<*xf16> {
  %y = "onnx.Einsum"(%x, %r) {equation = "bhwc,hkc->bhwk"}
      : (tensor<?x14x14x64xf16>, tensor<14x27x64xf16>) -> tensor<*xf16>
  %z = "onnx.Relu"(%y) : (tensor<*xf16>) -> tensor<*xf16>
  return %z : tensor<*xf16>
}

// A letter that is dynamic on one operand takes the static extent another
// operand gives it (`c` and `h`); one that is dynamic everywhere stays
// dynamic (`b`, `w`, `k`).
// CHECK-LABEL: func.func @einsum_extent_from_other_operand
// CHECK:         "onnx.Einsum"{{.*}} -> tensor<?x14x?x?xf16>
func.func @einsum_extent_from_other_operand(%x: tensor<?x?x?x?xf16>,
                                            %r: tensor<14x?x64xf16>)
    -> tensor<*xf16> {
  %y = "onnx.Einsum"(%x, %r) {equation = "bhwc,hkc->bhwk"}
      : (tensor<?x?x?x?xf16>, tensor<14x?x64xf16>) -> tensor<*xf16>
  return %y : tensor<*xf16>
}

// Without `->` the result is the letters that occur once, in alphabetical
// order: `j` is contracted, and `k` comes before `z`.
// CHECK-LABEL: func.func @einsum_implicit_output
// CHECK:         "onnx.Einsum"{{.*}} -> tensor<5x?xf32>
func.func @einsum_implicit_output(%a: tensor<?x3xf32>, %b: tensor<3x5xf32>)
    -> tensor<*xf32> {
  %y = "onnx.Einsum"(%a, %b) {equation = "zj,jk"}
      : (tensor<?x3xf32>, tensor<3x5xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// `...` is the axes an operand has beyond its letters, aligned at the right.
// A unit axis broadcasts against the other operand's extent.
// CHECK-LABEL: func.func @einsum_ellipsis_broadcast
// CHECK:         "onnx.Einsum"{{.*}} -> tensor<2x?x4x6xf32>
func.func @einsum_ellipsis_broadcast(%a: tensor<2x1x4x5xf32>,
                                     %b: tensor<2x?x5x6xf32>) -> tensor<*xf32> {
  %y = "onnx.Einsum"(%a, %b) {equation = "...ij,...jk->...ik"}
      : (tensor<2x1x4x5xf32>, tensor<2x?x5x6xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// The ellipsis rank needs every operand's rank, so an unranked operand
// leaves the result alone. So does an equation that does not fit the
// operands: two terms for one operand, and three letters for a matrix.
// CHECK-LABEL: func.func @einsum_stays_unranked
// CHECK:         "onnx.Einsum"(%{{.*}}, %{{.*}}) {equation = "...ij,...jk->...ik"}{{.*}} -> tensor<*xf32>
// CHECK:         "onnx.Einsum"(%{{.*}}) {equation = "ij,jk->ik"}{{.*}} -> tensor<*xf32>
// CHECK:         "onnx.Einsum"(%{{.*}}) {equation = "ijk->i"}{{.*}} -> tensor<*xf32>
func.func @einsum_stays_unranked(%a: tensor<*xf32>, %b: tensor<2x3x5x6xf32>,
                                 %c: tensor<4x5xf32>)
    -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %x = "onnx.Einsum"(%a, %b) {equation = "...ij,...jk->...ik"}
      : (tensor<*xf32>, tensor<2x3x5x6xf32>) -> tensor<*xf32>
  %y = "onnx.Einsum"(%c) {equation = "ij,jk->ik"}
      : (tensor<4x5xf32>) -> tensor<*xf32>
  %z = "onnx.Einsum"(%c) {equation = "ijk->i"}
      : (tensor<4x5xf32>) -> tensor<*xf32>
  return %x, %y, %z : tensor<*xf32>, tensor<*xf32>, tensor<*xf32>
}

// HardSigmoid keeps the input shape. Without that, the Mul gating %x with it
// has one unranked operand and loses the rank for everything after it.
// CHECK-LABEL: func.func @hard_sigmoid_gate
// CHECK:         "onnx.HardSigmoid"{{.*}} -> tensor<?x16x63x112xf32>
// CHECK:         "onnx.Mul"{{.*}} -> tensor<?x16x63x112xf32>
func.func @hard_sigmoid_gate(%x: tensor<?x16x63x112xf32>) -> tensor<*xf32> {
  %g = "onnx.HardSigmoid"(%x) {alpha = 0.166666672 : f32, beta = 5.000000e-01 : f32}
      : (tensor<?x16x63x112xf32>) -> tensor<*xf32>
  %y = "onnx.Mul"(%x, %g) : (tensor<?x16x63x112xf32>, tensor<*xf32>) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// A global pool keeps N and C and reduces every spatial dim to 1, for any
// number of spatial dims.
// CHECK-LABEL: func.func @global_pool_unit_spatial
// CHECK:         "onnx.GlobalAveragePool"{{.*}} -> tensor<?x16x1x1xf32>
// CHECK:         "onnx.GlobalMaxPool"{{.*}} -> tensor<2x?x1x1x1xf32>
// CHECK:         "onnx.GlobalLpPool"{{.*}} -> tensor<?x16x1x1xf32>
func.func @global_pool_unit_spatial(%x: tensor<?x16x63x112xf32>,
                                    %v: tensor<2x?x4x5x6xf32>)
    -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %a = "onnx.GlobalAveragePool"(%x) : (tensor<?x16x63x112xf32>) -> tensor<*xf32>
  %m = "onnx.GlobalMaxPool"(%v) : (tensor<2x?x4x5x6xf32>) -> tensor<*xf32>
  %l = "onnx.GlobalLpPool"(%x) {p = 2 : si64} : (tensor<?x16x63x112xf32>) -> tensor<*xf32>
  return %a, %m, %l : tensor<*xf32>, tensor<*xf32>, tensor<*xf32>
}

// Gemm is [rows(A'), columns(B')]: transB reads the columns from B's first
// dim, transA reads the rows from A's second dim, and C fixes nothing.
// CHECK-LABEL: func.func @gemm_rows_and_columns
// CHECK:         "onnx.Gemm"{{.*}}transB = 1{{.*}} -> tensor<?x3xf32>
// CHECK:         "onnx.Gemm"{{.*}}transA = 1{{.*}} -> tensor<?x3xf32>
// CHECK:         "onnx.Gemm"{{.*}} -> tensor<?x576xf32>
func.func @gemm_rows_and_columns(%a: tensor<?x576xf32>, %w: tensor<3x576xf32>,
                                 %bias: tensor<3xf32>, %t: tensor<576x?xf32>,
                                 %wt: tensor<576x3xf32>, %s: tensor<576x576xf32>)
    -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %y0 = "onnx.Gemm"(%a, %w, %bias) {alpha = 1.0 : f32, beta = 1.0 : f32, transB = 1 : si64}
      : (tensor<?x576xf32>, tensor<3x576xf32>, tensor<3xf32>) -> tensor<*xf32>
  %y1 = "onnx.Gemm"(%t, %wt, %bias) {transA = 1 : si64}
      : (tensor<576x?xf32>, tensor<576x3xf32>, tensor<3xf32>) -> tensor<*xf32>
  %none = "onnx.NoValue"() {value} : () -> none
  %y2 = "onnx.Gemm"(%a, %s, %none) : (tensor<?x576xf32>, tensor<576x576xf32>, none) -> tensor<*xf32>
  return %y0, %y1, %y2 : tensor<*xf32>, tensor<*xf32>, tensor<*xf32>
}

// An unranked A does not say how many rows there are, so the result keeps
// its unknown rank.
// CHECK-LABEL: func.func @gemm_unranked_a_stays_unranked
// CHECK:         "onnx.Gemm"{{.*}} -> tensor<*xf32>
func.func @gemm_unranked_a_stays_unranked(%a: tensor<*xf32>, %w: tensor<3x576xf32>)
    -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y = "onnx.Gemm"(%a, %w, %none) {transB = 1 : si64}
      : (tensor<*xf32>, tensor<3x576xf32>, none) -> tensor<*xf32>
  return %y : tensor<*xf32>
}

// QuantizeLinear and DequantizeLinear keep the input shape and change only the
// element type. The rank then reaches Shape and ConstantOfShape, whose own
// rules need a ranked input.
// CHECK-LABEL: func.func @quantize_dequantize_keep_shape
// CHECK:         "onnx.QuantizeLinear"{{.*}} -> tensor<?x2x2xui8>
// CHECK:         "onnx.DequantizeLinear"{{.*}} -> tensor<?x2x2xf32>
// CHECK:         "onnx.Shape"{{.*}} -> tensor<3xi64>
// CHECK:         "onnx.ConstantOfShape"{{.*}} -> tensor<?x?x?xf32>
func.func @quantize_dequantize_keep_shape(%x: tensor<?x2x2xf32>, %s: tensor<f32>,
                                          %z: tensor<ui8>) -> tensor<*xf32> {
  %q = "onnx.QuantizeLinear"(%x, %s, %z)
      : (tensor<?x2x2xf32>, tensor<f32>, tensor<ui8>) -> tensor<*xui8>
  %d = "onnx.DequantizeLinear"(%q, %s, %z)
      : (tensor<*xui8>, tensor<f32>, tensor<ui8>) -> tensor<*xf32>
  %n = "onnx.Shape"(%d) : (tensor<*xf32>) -> tensor<?xi64>
  %c = "onnx.ConstantOfShape"(%n) {value = dense<0.0> : tensor<1xf32>}
      : (tensor<?xi64>) -> tensor<*xf32>
  return %c : tensor<*xf32>
}

// A per-axis scale has its own shape; the result still follows the data.
// CHECK-LABEL: func.func @dequantize_per_axis
// CHECK:         "onnx.DequantizeLinear"{{.*}} -> tensor<?x4x8xf32>
func.func @dequantize_per_axis(%x: tensor<?x4x8xi8>, %s: tensor<4xf32>,
                               %z: tensor<4xi8>) -> tensor<*xf32> {
  %d = "onnx.DequantizeLinear"(%x, %s, %z) {axis = 1 : si64}
      : (tensor<?x4x8xi8>, tensor<4xf32>, tensor<4xi8>) -> tensor<*xf32>
  return %d : tensor<*xf32>
}

// The com.microsoft spellings arrive as onnx.Custom.
// CHECK-LABEL: func.func @custom_quantized_ops_keep_shape
// CHECK:         function_name = "QuantizeLinear"{{.*}} -> tensor<?x4xui8>
// CHECK:         function_name = "QLinearSigmoid"{{.*}} -> tensor<?x4xui8>
// CHECK:         function_name = "QLinearLeakyRelu"{{.*}} -> tensor<?x4xui8>
// CHECK:         function_name = "DequantizeLinear"{{.*}} -> tensor<?x4xf32>
func.func @custom_quantized_ops_keep_shape(%x: tensor<?x4xf32>, %s: tensor<f32>,
                                           %z: tensor<ui8>) -> tensor<*xf32> {
  %q = "onnx.Custom"(%x, %s, %z)
      {domain_name = "com.microsoft", function_name = "QuantizeLinear"}
      : (tensor<?x4xf32>, tensor<f32>, tensor<ui8>) -> tensor<*xui8>
  %g = "onnx.Custom"(%q, %s, %z, %s, %z)
      {domain_name = "com.microsoft", function_name = "QLinearSigmoid"}
      : (tensor<*xui8>, tensor<f32>, tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<*xui8>
  %l = "onnx.Custom"(%g, %s, %z, %s, %z)
      {domain_name = "com.microsoft", function_name = "QLinearLeakyRelu"}
      : (tensor<*xui8>, tensor<f32>, tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<*xui8>
  %d = "onnx.Custom"(%l, %s, %z)
      {domain_name = "com.microsoft", function_name = "DequantizeLinear"}
      : (tensor<*xui8>, tensor<f32>, tensor<ui8>) -> tensor<*xf32>
  return %d : tensor<*xf32>
}

// A custom op with no rule, and one from another domain, say nothing about
// their result.
// CHECK-LABEL: func.func @custom_unknown_stays_unranked
// CHECK:         function_name = "Mystery"{{.*}} -> tensor<*xf32>
// CHECK:         domain_name = "other"{{.*}} -> tensor<*xui8>
func.func @custom_unknown_stays_unranked(%x: tensor<?x4xf32>)
    -> (tensor<*xf32>, tensor<*xui8>) {
  %a = "onnx.Custom"(%x) {domain_name = "com.microsoft", function_name = "Mystery"}
      : (tensor<?x4xf32>) -> tensor<*xf32>
  %b = "onnx.Custom"(%x) {domain_name = "other", function_name = "QuantizeLinear"}
      : (tensor<?x4xf32>) -> tensor<*xui8>
  return %a, %b : tensor<*xf32>, tensor<*xui8>
}
