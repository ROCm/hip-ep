// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Exercise the simplify-onnx pass in isolation (no other passes, no HIP
// dialect involved). Covers each invariant documented on SimplifyOnnxPass:
//
//   * onnx.CastLike(input, target) -> onnx.Cast(input); type-donor function
//     argument that becomes use-empty is dropped.
//   * Identity CastLike (same input/result element type) is forwarded; both
//     the op and the now-dead type-donor arg are dropped.
//   * Function arguments that were ALREADY dead in the input IR are preserved
//     by this pass. convert-onnx-to-hip later drops unread @main_graph
//     arguments when it records the runtime input list.
//   * No-CastLike functions are left fully unchanged.
//   * f64 tensors inside a function whose signature has none are demoted to
//     f32 (values, constants, cast dtype attributes); identity casts are
//     forwarded. Functions with f64 at the boundary or a non-inline f64
//     constant are left alone.
//   * An f64 block argument in any block, including an unreachable non-entry
//     block, keeps its function at double precision.
//   * Functions with call sites keep their argument lists, so func.call
//     operands stay valid even when the callee's argument becomes use-empty.
//
// The pass is pure ONNX-dialect, so the RUN line invokes it standalone (no
// --hip-add-context-arg). The end-to-end chain through convert-onnx-to-hip
// is covered separately by test_castlike.mlir.
// ============================================================================

// RUN: hip-mlir-opt --simplify-onnx %s | FileCheck %s
// RUN: hip-mlir-opt --simplify-onnx=demote-f64=false %s | FileCheck %s --check-prefix=KEEP

module {
  // -------------------------------------------------------------------------
  // Case 1: basic narrowing. %target is consumed only by onnx.CastLike, so
  // it should be dropped from the function signature.
  // -------------------------------------------------------------------------
  func.func @castlike_drops_type_donor(%input: tensor<3x4xf32>, %target: tensor<0xf16>) -> tensor<3x4xf16> {
    %result = "onnx.CastLike"(%input, %target) : (tensor<3x4xf32>, tensor<0xf16>) -> tensor<3x4xf16>
    return %result : tensor<3x4xf16>
  }

  // CHECK-LABEL: func.func @castlike_drops_type_donor
  // CHECK-SAME: (%[[IN:.*]]: tensor<3x4xf32>) -> tensor<3x4xf16>
  // CHECK-NOT: onnx.CastLike
  // CHECK: %[[CAST:.*]] = "onnx.Cast"(%[[IN]]) : (tensor<3x4xf32>) -> tensor<3x4xf16>
  // CHECK: return %[[CAST]] : tensor<3x4xf16>

  // -------------------------------------------------------------------------
  // Case 2: identity CastLike (input element type already matches result).
  // The op is replaced by direct forwarding, and the type-donor arg goes away.
  // -------------------------------------------------------------------------
  func.func @castlike_identity_short_circuit(%input: tensor<4xf32>, %target: tensor<0xf32>) -> tensor<4xf32> {
    %result = "onnx.CastLike"(%input, %target) : (tensor<4xf32>, tensor<0xf32>) -> tensor<4xf32>
    return %result : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @castlike_identity_short_circuit
  // CHECK-SAME: (%[[IN:.*]]: tensor<4xf32>) -> tensor<4xf32>
  // CHECK-NOT: onnx.CastLike
  // CHECK-NOT: onnx.Cast
  // CHECK: return %[[IN]] : tensor<4xf32>

  // -------------------------------------------------------------------------
  // Case 3: a function argument that was ALREADY dead in the input IR is
  // NOT dropped by simplify-onnx. convert-onnx-to-hip drops it later, when
  // the runtime input list is recorded.
  // -------------------------------------------------------------------------
  func.func @preserve_already_dead_arg(%a: tensor<4xf32>, %unused: tensor<8xi32>) -> tensor<4xf32> {
    return %a : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @preserve_already_dead_arg
  // CHECK-SAME: (%[[A:.*]]: tensor<4xf32>, %[[UNUSED:.*]]: tensor<8xi32>) -> tensor<4xf32>
  // CHECK: return %[[A]] : tensor<4xf32>

  // -------------------------------------------------------------------------
  // Case 5: a BOOL donor (`to = i1`, result stored as ui8) is not an identity
  // on a ui8 input: it keeps the marker so the cast computes `x != 0`.
  // -------------------------------------------------------------------------
  func.func @castlike_bool_donor(%input: tensor<4xui8>, %target: tensor<0xui8>) -> tensor<4xui8> {
    %result = "onnx.CastLike"(%input, %target) {to = i1} : (tensor<4xui8>, tensor<0xui8>) -> tensor<4xui8>
    return %result : tensor<4xui8>
  }

  // CHECK-LABEL: func.func @castlike_bool_donor
  // CHECK-SAME: (%[[IN:.*]]: tensor<4xui8>) -> tensor<4xui8>
  // CHECK-NOT: onnx.CastLike
  // CHECK: "onnx.Cast"(%[[IN]]) {to = i1}

  // -------------------------------------------------------------------------
  // Case 4: no CastLike in the body. The pass must be a complete no-op on the
  // function.
  // -------------------------------------------------------------------------
  func.func @no_castlike(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    return %x : tensor<2x2xf32>
  }

  // CHECK-LABEL: func.func @no_castlike
  // CHECK-SAME: (%[[X:.*]]: tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK: return %[[X]] : tensor<2x2xf32>

  // -------------------------------------------------------------------------
  // Case 5: f64 demotion. A mixed-precision normalization casts f16 to f64,
  // computes in f64, and casts back. With f64 only in the body, every f64
  // value (op results, the dense payloads, the Cast `to` attribute) becomes
  // f32. The f16 -> f64 cast keeps its source type as f16 -> f32.
  // -------------------------------------------------------------------------
  func.func @demote_f64_body(%x: tensor<2x8xf16>) -> tensor<2x8xf16> {
    %two = "onnx.Constant"() {value = dense<2.000000e+00> : tensor<f64>} : () -> tensor<f64>
    %eps = "onnx.Constant"() {value = dense<[1.000000e-05]> : tensor<1xf64>} : () -> tensor<1xf64>
    %xd = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<2x8xf16>) -> tensor<2x8xf64>
    %sq = "onnx.Pow"(%xd, %two) : (tensor<2x8xf64>, tensor<f64>) -> tensor<2x8xf64>
    %var = "onnx.ReduceMean"(%sq) {axes = [1], keepdims = 1 : si64} : (tensor<2x8xf64>) -> tensor<2x1xf64>
    %ve = "onnx.Add"(%var, %eps) : (tensor<2x1xf64>, tensor<1xf64>) -> tensor<2x1xf64>
    %sd = "onnx.Sqrt"(%ve) : (tensor<2x1xf64>) -> tensor<2x1xf64>
    %dv = "onnx.Div"(%xd, %sd) : (tensor<2x8xf64>, tensor<2x1xf64>) -> tensor<2x8xf64>
    %y = "onnx.Cast"(%dv) {to = 10 : si64} : (tensor<2x8xf64>) -> tensor<2x8xf16>
    return %y : tensor<2x8xf16>
  }

  // CHECK-LABEL: func.func @demote_f64_body
  // CHECK: "onnx.Constant"() {value = dense<2.000000e+00> : tensor<f32>} : () -> tensor<f32>
  // CHECK: "onnx.Constant"() {value = dense<9.99999974E-6> : tensor<1xf32>} : () -> tensor<1xf32>
  // CHECK: "onnx.Cast"(%{{.*}}) {to = 1 : si64} : (tensor<2x8xf16>) -> tensor<2x8xf32>
  // CHECK: "onnx.Pow"({{.*}}) : (tensor<2x8xf32>, tensor<f32>) -> tensor<2x8xf32>
  // CHECK: "onnx.ReduceMean"({{.*}}) {{{.*}}} : (tensor<2x8xf32>) -> tensor<2x1xf32>
  // CHECK: "onnx.Add"({{.*}}) : (tensor<2x1xf32>, tensor<1xf32>) -> tensor<2x1xf32>
  // CHECK: "onnx.Sqrt"({{.*}}) : (tensor<2x1xf32>) -> tensor<2x1xf32>
  // CHECK: "onnx.Div"({{.*}}) : (tensor<2x8xf32>, tensor<2x1xf32>) -> tensor<2x8xf32>
  // CHECK: "onnx.Cast"(%{{.*}}) {to = 10 : si64} : (tensor<2x8xf32>) -> tensor<2x8xf16>

  // KEEP-LABEL: func.func @demote_f64_body
  // KEEP: "onnx.Constant"() {value = dense<2.000000e+00> : tensor<f64>} : () -> tensor<f64>
  // KEEP: "onnx.Cast"(%{{.*}}) {to = 11 : si64} : (tensor<2x8xf16>) -> tensor<2x8xf64>
  // KEEP: "onnx.Div"({{.*}}) : (tensor<2x8xf64>, tensor<2x1xf64>) -> tensor<2x8xf64>

  // -------------------------------------------------------------------------
  // Case 6: an f32 -> f64 -> f32 round trip collapses: both casts become
  // f32 -> f32 identities and are forwarded.
  // -------------------------------------------------------------------------
  func.func @demote_f64_identity_casts(%x: tensor<4xf32>) -> tensor<4xf32> {
    %d = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %n = "onnx.Neg"(%d) : (tensor<4xf64>) -> tensor<4xf64>
    %f = "onnx.Cast"(%n) {to = 1 : si64} : (tensor<4xf64>) -> tensor<4xf32>
    return %f : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @demote_f64_identity_casts
  // CHECK-SAME: (%[[X:.*]]: tensor<4xf32>) -> tensor<4xf32>
  // CHECK-NOT: onnx.Cast
  // CHECK: %[[N:.*]] = "onnx.Neg"(%[[X]]) : (tensor<4xf32>) -> tensor<4xf32>
  // CHECK: return %[[N]] : tensor<4xf32>

  // -------------------------------------------------------------------------
  // Case 7: f64 in the function signature is a boundary the pass does not
  // own, so the function keeps its double precision untouched.
  // -------------------------------------------------------------------------
  func.func @keep_f64_boundary(%x: tensor<4xf64>) -> tensor<4xf64> {
    %n = "onnx.Neg"(%x) : (tensor<4xf64>) -> tensor<4xf64>
    return %n : tensor<4xf64>
  }

  // CHECK-LABEL: func.func @keep_f64_boundary
  // CHECK-SAME: (%{{.*}}: tensor<4xf64>) -> tensor<4xf64>
  // CHECK: "onnx.Neg"(%{{.*}}) : (tensor<4xf64>) -> tensor<4xf64>

  // -------------------------------------------------------------------------
  // Case 8: an f64 constant whose payload is not inline cannot be rewritten
  // here, so the whole function keeps f64 rather than mixing widths.
  // -------------------------------------------------------------------------
  func.func @keep_f64_external_constant(%x: tensor<4xf32>) -> tensor<4xf32> {
    %w = "onnx.Constant"() {location = "w.bin", offset = 0 : i64, size = 32 : i64} : () -> tensor<4xf64>
    %d = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %m = "onnx.Mul"(%d, %w) : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    %f = "onnx.Cast"(%m) {to = 1 : si64} : (tensor<4xf64>) -> tensor<4xf32>
    return %f : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_external_constant
  // CHECK: "onnx.Mul"(%{{.*}}, %{{.*}}) : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>

  // -------------------------------------------------------------------------
  // Case 9: an f64 block argument in a non-entry block blocks demotion of the
  // whole function, even though the block is unreachable. Demoting the
  // onnx.Neg result without its operand would leave an f64 operand behind.
  // -------------------------------------------------------------------------
  func.func @keep_f64_nonentry_block_arg(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  ^bb1(%a: tensor<4xf64>):
    %n = "onnx.Neg"(%a) : (tensor<4xf64>) -> tensor<4xf64>
    return %x : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_nonentry_block_arg
  // CHECK-SAME: (%[[X:.*]]: tensor<4xf32>) -> tensor<4xf32>
  // CHECK: ^bb1(%{{.*}}: tensor<4xf64>):
  // CHECK: "onnx.Neg"(%{{.*}}) : (tensor<4xf64>) -> tensor<4xf64>

  // -------------------------------------------------------------------------
  // Case 10: a called helper keeps its signature even when its argument is
  // only used by a dead op that the pass removes. func.call still passes the
  // original operands, so erasing the argument would invalidate the call.
  // Covers the CastLike type-donor path and the demoted dead-cast path.
  // -------------------------------------------------------------------------
  func.func @helper_castlike_donor_called(%x: tensor<4xf32>, %t: tensor<0xf16>) -> tensor<4xf32> {
    %dead = "onnx.CastLike"(%x, %t) : (tensor<4xf32>, tensor<0xf16>) -> tensor<4xf16>
    return %x : tensor<4xf32>
  }

  func.func @helper_dead_f64_cast_called(%x: tensor<4xf32>) -> tensor<4xf32> {
    %d = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %z = "onnx.Constant"() {value = dense<1.000000e+00> : tensor<4xf32>} : () -> tensor<4xf32>
    return %z : tensor<4xf32>
  }

  func.func @main_calls_helpers(%x: tensor<4xf32>, %t: tensor<0xf16>) -> tensor<4xf32> {
    %a = func.call @helper_castlike_donor_called(%x, %t) : (tensor<4xf32>, tensor<0xf16>) -> tensor<4xf32>
    %b = func.call @helper_dead_f64_cast_called(%a) : (tensor<4xf32>) -> tensor<4xf32>
    return %b : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @helper_castlike_donor_called
  // CHECK-SAME: (%{{.*}}: tensor<4xf32>, %{{.*}}: tensor<0xf16>) -> tensor<4xf32>
  // CHECK-LABEL: func.func @helper_dead_f64_cast_called
  // CHECK-SAME: (%{{.*}}: tensor<4xf32>) -> tensor<4xf32>
  // CHECK-LABEL: func.func @main_calls_helpers
  // CHECK: call @helper_castlike_donor_called(%{{.*}}, %{{.*}}) : (tensor<4xf32>, tensor<0xf16>) -> tensor<4xf32>
  // CHECK: call @helper_dead_f64_cast_called(%{{.*}}) : (tensor<4xf32>) -> tensor<4xf32>

  // -------------------------------------------------------------------------
  // Case 11: f64-to-BOOL casts block demotion of the whole function so an
  // internal nonzero f64 constant (e.g. 1e-300) is not rounded to 0.0f before
  // the BOOL conversion. Covers all three BOOL spellings: integer `to = 9`,
  // TypeAttr `to = i1` with a ui8 result, and an i1 tensor result.
  // -------------------------------------------------------------------------
  func.func @keep_f64_bool_cast_int_attr(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %c = "onnx.Constant"() {value = dense<1.000000e-300> : tensor<4xf64>} : () -> tensor<4xf64>
    %b = "onnx.Cast"(%c) {to = 9 : si64} : (tensor<4xf64>) -> tensor<4xui8>
    %w = "onnx.Where"(%b, %x, %y) : (tensor<4xui8>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %w : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_bool_cast_int_attr
  // CHECK: "onnx.Constant"() {value = dense<1.000000e-300> : tensor<4xf64>} : () -> tensor<4xf64>
  // CHECK: "onnx.Cast"(%{{.*}}) {to = 9 : si64} : (tensor<4xf64>) -> tensor<4xui8>

  func.func @keep_f64_bool_cast_type_attr(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %c = "onnx.Constant"() {value = dense<1.000000e-300> : tensor<4xf64>} : () -> tensor<4xf64>
    %b = "onnx.Cast"(%c) {to = i1} : (tensor<4xf64>) -> tensor<4xui8>
    %w = "onnx.Where"(%b, %x, %y) : (tensor<4xui8>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %w : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_bool_cast_type_attr
  // CHECK: "onnx.Constant"() {value = dense<1.000000e-300> : tensor<4xf64>} : () -> tensor<4xf64>
  // CHECK: "onnx.Cast"(%{{.*}}) {to = i1} : (tensor<4xf64>) -> tensor<4xui8>

  func.func @keep_f64_bool_cast_i1_result(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %c = "onnx.Constant"() {value = dense<1.000000e-300> : tensor<4xf64>} : () -> tensor<4xf64>
    %b = "onnx.Cast"(%c) : (tensor<4xf64>) -> tensor<4xi1>
    %w = "onnx.Where"(%b, %x, %y) : (tensor<4xi1>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %w : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_bool_cast_i1_result
  // CHECK: "onnx.Constant"() {value = dense<1.000000e-300> : tensor<4xf64>} : () -> tensor<4xf64>
  // CHECK: "onnx.Cast"(%{{.*}}) : (tensor<4xf64>) -> tensor<4xi1>

  // -------------------------------------------------------------------------
  // Case 12: an f64 onnx.Range keeps its function at f64. Rounding the bounds
  // to f32 maps 16777217 -> 16777216 and 16777219 -> 16777220, so the demoted
  // range would produce different values (and a different length for dynamic
  // outputs) than the f64 original.
  // -------------------------------------------------------------------------
  func.func @keep_f64_range(%x: tensor<2xf32>) -> tensor<2xf32> {
    %s = "onnx.Constant"() {value = dense<1.6777217e+07> : tensor<f64>} : () -> tensor<f64>
    %l = "onnx.Constant"() {value = dense<1.6777219e+07> : tensor<f64>} : () -> tensor<f64>
    %d = "onnx.Constant"() {value = dense<1.000000e+00> : tensor<f64>} : () -> tensor<f64>
    %r = "onnx.Range"(%s, %l, %d) : (tensor<f64>, tensor<f64>, tensor<f64>) -> tensor<2xf64>
    %f = "onnx.Cast"(%r) {to = 1 : si64} : (tensor<2xf64>) -> tensor<2xf32>
    return %f : tensor<2xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_range
  // CHECK: "onnx.Range"(%{{.*}}, %{{.*}}, %{{.*}}) : (tensor<f64>, tensor<f64>, tensor<f64>) -> tensor<2xf64>
  // CHECK: "onnx.Cast"(%{{.*}}) {to = 1 : si64} : (tensor<2xf64>) -> tensor<2xf32>

  // -------------------------------------------------------------------------
  // Case 13: an f64 -> integer cast keeps its function at f64, even when the
  // integer only reaches a Range through integer operands. Rounding 1.99999999
  // to f32 gives 2.0, so the cast would produce limit 2 instead of 1.
  // -------------------------------------------------------------------------
  func.func @keep_f64_int_cast_range() -> tensor<?xi64> {
    %c = "onnx.Constant"() {value = dense<1.99999999> : tensor<f64>} : () -> tensor<f64>
    %l = "onnx.Cast"(%c) {to = 7 : si64} : (tensor<f64>) -> tensor<i64>
    %s = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
    %d = "onnx.Constant"() {value = dense<1> : tensor<i64>} : () -> tensor<i64>
    %r = "onnx.Range"(%s, %l, %d) : (tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<?xi64>
    return %r : tensor<?xi64>
  }

  // CHECK-LABEL: func.func @keep_f64_int_cast_range
  // CHECK: "onnx.Constant"() {value = dense<{{.*}}> : tensor<f64>} : () -> tensor<f64>
  // CHECK: "onnx.Cast"(%{{.*}}) {to = 7 : si64} : (tensor<f64>) -> tensor<i64>

  // -------------------------------------------------------------------------
  // Case 14: a NonZero consumer of an f64 constant keeps f64. A tiny nonzero
  // value rounds to 0 in f32, which would empty the returned indices.
  // -------------------------------------------------------------------------
  func.func @keep_f64_nonzero_input() -> tensor<1x?xi64> {
    %c = "onnx.Constant"() {value = dense<1.000000e-300> : tensor<1xf64>} : () -> tensor<1xf64>
    %n = "onnx.NonZero"(%c) : (tensor<1xf64>) -> tensor<1x?xi64>
    return %n : tensor<1x?xi64>
  }

  // CHECK-LABEL: func.func @keep_f64_nonzero_input
  // CHECK: "onnx.Constant"() {value = dense<1.000000e-300> : tensor<1xf64>} : () -> tensor<1xf64>
  // CHECK: "onnx.NonZero"(%{{.*}}) : (tensor<1xf64>) -> tensor<1x?xi64>

  // -------------------------------------------------------------------------
  // Case 15: a comparison of distinct f64 constants keeps f64. 16777216 and
  // 16777217 round to the same f32 value, so Less would become false.
  // -------------------------------------------------------------------------
  func.func @keep_f64_comparison_mask() -> tensor<1x?xi64> {
    %a = "onnx.Constant"() {value = dense<1.6777216e+07> : tensor<1xf64>} : () -> tensor<1xf64>
    %b = "onnx.Constant"() {value = dense<1.6777217e+07> : tensor<1xf64>} : () -> tensor<1xf64>
    %m = "onnx.Less"(%a, %b) : (tensor<1xf64>, tensor<1xf64>) -> tensor<1xi1>
    %n = "onnx.NonZero"(%m) : (tensor<1xi1>) -> tensor<1x?xi64>
    return %n : tensor<1x?xi64>
  }

  // CHECK-LABEL: func.func @keep_f64_comparison_mask
  // CHECK: "onnx.Less"(%{{.*}}, %{{.*}}) : (tensor<1xf64>, tensor<1xf64>) -> tensor<1xi1>

  // -------------------------------------------------------------------------
  // Case 16: Shape and Size depend only on dimensions, which demotion does not
  // change, so an f64 input to Shape does not block demotion of the function.
  // -------------------------------------------------------------------------
  func.func @demote_shape_of_f64(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %d = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<2x3xf32>) -> tensor<2x3xf64>
    %s = "onnx.Shape"(%d) : (tensor<2x3xf64>) -> tensor<2xi64>
    %n = "onnx.Neg"(%d) : (tensor<2x3xf64>) -> tensor<2x3xf64>
    %f = "onnx.Cast"(%n) {to = 1 : si64} : (tensor<2x3xf64>) -> tensor<2x3xf32>
    return %f : tensor<2x3xf32>
  }

  // CHECK-LABEL: func.func @demote_shape_of_f64
  // CHECK: "onnx.Shape"(%{{.*}}) : (tensor<2x3xf32>) -> tensor<2xi64>
  // CHECK: "onnx.Neg"(%{{.*}}) : (tensor<2x3xf32>) -> tensor<2x3xf32>

  // -------------------------------------------------------------------------
  // Case 17: an f64 constant outside the f32 range keeps f64. The f64 lowest
  // value would become -inf, and a 1e-300 epsilon would become 0 so that
  // Log(x + eps) turns into -inf at x = 0.
  // -------------------------------------------------------------------------
  func.func @keep_f64_constant_overflow(%x: tensor<4xf32>) -> tensor<4xf32> {
    %lo = "onnx.Constant"() {value = dense<-1.7976931348623157e+308> : tensor<f64>} : () -> tensor<f64>
    %d = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %m = "onnx.Max"(%d, %lo) : (tensor<4xf64>, tensor<f64>) -> tensor<4xf64>
    %f = "onnx.Cast"(%m) {to = 1 : si64} : (tensor<4xf64>) -> tensor<4xf32>
    return %f : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_constant_overflow
  // CHECK: "onnx.Max"(%{{.*}}, %{{.*}}) : (tensor<4xf64>, tensor<f64>) -> tensor<4xf64>

  func.func @keep_f64_constant_underflow(%x: tensor<4xf32>) -> tensor<4xf32> {
    %eps = "onnx.Constant"() {value = dense<1.000000e-300> : tensor<f64>} : () -> tensor<f64>
    %d = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %a = "onnx.Add"(%d, %eps) : (tensor<4xf64>, tensor<f64>) -> tensor<4xf64>
    %l = "onnx.Log"(%a) : (tensor<4xf64>) -> tensor<4xf64>
    %f = "onnx.Cast"(%l) {to = 1 : si64} : (tensor<4xf64>) -> tensor<4xf32>
    return %f : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_constant_underflow
  // CHECK: "onnx.Log"(%{{.*}}) : (tensor<4xf64>) -> tensor<4xf64>

  // -------------------------------------------------------------------------
  // Case 18: a cast from an integer wider than 24 bits keeps f64, since f32
  // cannot represent every such integer (16777217 would become 16777216).
  // Narrower integers, including BOOL stored as ui8, are exact in f32.
  // -------------------------------------------------------------------------
  func.func @keep_f64_i64_cast(%x: tensor<4xi64>) -> tensor<4xf32> {
    %d = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xi64>) -> tensor<4xf64>
    %n = "onnx.Neg"(%d) : (tensor<4xf64>) -> tensor<4xf64>
    %f = "onnx.Cast"(%n) {to = 1 : si64} : (tensor<4xf64>) -> tensor<4xf32>
    return %f : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_i64_cast
  // CHECK: "onnx.Cast"(%{{.*}}) {to = 11 : si64} : (tensor<4xi64>) -> tensor<4xf64>

  func.func @demote_f64_ui8_cast(%x: tensor<4xui8>) -> tensor<4xf32> {
    %d = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xui8>) -> tensor<4xf64>
    %n = "onnx.Neg"(%d) : (tensor<4xf64>) -> tensor<4xf64>
    %f = "onnx.Cast"(%n) {to = 1 : si64} : (tensor<4xf64>) -> tensor<4xf32>
    return %f : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @demote_f64_ui8_cast
  // CHECK: "onnx.Cast"(%{{.*}}) {to = 1 : si64} : (tensor<4xui8>) -> tensor<4xf32>
  // CHECK: "onnx.Neg"(%{{.*}}) : (tensor<4xf32>) -> tensor<4xf32>

  // -------------------------------------------------------------------------
  // Case 19: Floor, Ceil, Round, Sign, and Mod jump at integer or zero
  // boundaries, so f32 rounding before them can flip the result. Keep f64.
  // -------------------------------------------------------------------------
  func.func @keep_f64_floor(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %dx = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %dy = "onnx.Cast"(%y) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %q = "onnx.Div"(%dx, %dy) : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    %fl = "onnx.Floor"(%q) : (tensor<4xf64>) -> tensor<4xf64>
    %f = "onnx.Cast"(%fl) {to = 1 : si64} : (tensor<4xf64>) -> tensor<4xf32>
    return %f : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_floor
  // CHECK: "onnx.Floor"(%{{.*}}) : (tensor<4xf64>) -> tensor<4xf64>

  func.func @keep_f64_sign(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %dx = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %dy = "onnx.Cast"(%y) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %s0 = "onnx.Sub"(%dx, %dy) : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    %s = "onnx.Sign"(%s0) : (tensor<4xf64>) -> tensor<4xf64>
    %f = "onnx.Cast"(%s) {to = 1 : si64} : (tensor<4xf64>) -> tensor<4xf32>
    return %f : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_sign
  // CHECK: "onnx.Sign"(%{{.*}}) : (tensor<4xf64>) -> tensor<4xf64>

  func.func @keep_f64_mod(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %dx = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %dy = "onnx.Cast"(%y) {to = 11 : si64} : (tensor<4xf32>) -> tensor<4xf64>
    %m = "onnx.Mod"(%dx, %dy) : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    %f = "onnx.Cast"(%m) {to = 1 : si64} : (tensor<4xf64>) -> tensor<4xf32>
    return %f : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_mod
  // CHECK: "onnx.Mod"(%{{.*}}, %{{.*}}) : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>

  // -------------------------------------------------------------------------
  // Case 20: ArgMax over fp16 widened to f64 plus an exact-in-f32 constant
  // offset (e.g. mask [-500, -0, -0, -0]) is exact in f32 and demotes.
  // Computed f64 feeding ArgMax still keeps f64.
  // -------------------------------------------------------------------------
  func.func @demote_f64_argmax_f16_offset(%x: tensor<1x4xf16>) -> tensor<1xi64> {
    %c = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<1x4xf16>) -> tensor<1x4xf64>
    %k = "onnx.Constant"() {value = dense<[[-5.000000e+02, -0.000000e+00, -0.000000e+00, -0.000000e+00]]> : tensor<1x4xf64>} : () -> tensor<1x4xf64>
    %a = "onnx.Add"(%c, %k) : (tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<1x4xf64>
    %i = "onnx.ArgMax"(%a) {axis = 1 : si64, keepdims = 0 : si64} : (tensor<1x4xf64>) -> tensor<1xi64>
    return %i : tensor<1xi64>
  }

  // CHECK-LABEL: func.func @demote_f64_argmax_f16_offset
  // CHECK: "onnx.Cast"(%{{.*}}) {to = 1 : si64} : (tensor<1x4xf16>) -> tensor<1x4xf32>
  // CHECK: "onnx.Add"({{.*}}) : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xf32>
  // CHECK: "onnx.ArgMax"({{.*}}) {{{.*}}} : (tensor<1x4xf32>) -> tensor<1xi64>

  func.func @keep_f64_argmax_computed(%x: tensor<1x4xf32>, %y: tensor<1x4xf32>) -> tensor<1xi64> {
    %dx = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<1x4xf32>) -> tensor<1x4xf64>
    %dy = "onnx.Cast"(%y) {to = 11 : si64} : (tensor<1x4xf32>) -> tensor<1x4xf64>
    %q = "onnx.Div"(%dx, %dy) : (tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<1x4xf64>
    %i = "onnx.ArgMax"(%q) {axis = 1 : si64, keepdims = 0 : si64} : (tensor<1x4xf64>) -> tensor<1xi64>
    return %i : tensor<1xi64>
  }

  // CHECK-LABEL: func.func @keep_f64_argmax_computed
  // CHECK: "onnx.ArgMax"({{.*}}) {{{.*}}} : (tensor<1x4xf64>) -> tensor<1xi64>

  // -------------------------------------------------------------------------
  // Case 21: Ceil fed by Add(Cast_f16, exact_f32_const) can still cross an
  // integer boundary in f32 (e.g. 1.0 + 2^-24 rounds to 1.0 -> Ceil = 1 vs 2).
  // Keep f64 for boundary-sensitive ops unless operands are proven f32-exact.
  // -------------------------------------------------------------------------
  func.func @keep_f64_ceil_f16_add(%x: tensor<4xf16>) -> tensor<4xf32> {
    %c = "onnx.Cast"(%x) {to = 11 : si64} : (tensor<4xf16>) -> tensor<4xf64>
    %k = "onnx.Constant"() {value = dense<5.9604644775390625e-08> : tensor<4xf64>} : () -> tensor<4xf64>
    %a = "onnx.Add"(%c, %k) : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    %ce = "onnx.Ceil"(%a) : (tensor<4xf64>) -> tensor<4xf64>
    %f = "onnx.Cast"(%ce) {to = 1 : si64} : (tensor<4xf64>) -> tensor<4xf32>
    return %f : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_ceil_f16_add
  // CHECK: "onnx.Ceil"(%{{.*}}) : (tensor<4xf64>) -> tensor<4xf64>

  // -------------------------------------------------------------------------
  // Case 22: onnx.Resize with f64 scales computes floor(dim * scale), so f32
  // narrowing can change the output extent. Keep f64.
  // -------------------------------------------------------------------------
  func.func @keep_f64_resize_scales(%x: tensor<1x1x4x4xf32>) -> tensor<1x1x7x7xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %scales = "onnx.Constant"() {value = dense<[1.0, 1.0, 1.9999999, 1.9999999]> : tensor<4xf64>} : () -> tensor<4xf64>
    %r = "onnx.Resize"(%x, %none, %scales, %none) {mode = "nearest"} : (tensor<1x1x4x4xf32>, none, tensor<4xf64>, none) -> tensor<1x1x7x7xf32>
    return %r : tensor<1x1x7x7xf32>
  }

  // CHECK-LABEL: func.func @keep_f64_resize_scales
  // CHECK: "onnx.Resize"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) {{{.*}}} : (tensor<1x1x4x4xf32>, none, tensor<4xf64>, none) -> tensor<1x1x7x7xf32>
}
