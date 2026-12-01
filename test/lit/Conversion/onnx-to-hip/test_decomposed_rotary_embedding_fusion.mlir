// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify that an interleaved RoPE spelled as primitives (FLUX.1's export of
// diffusers' apply_rotary_emb: Reshape / Split / Squeeze / Neg / Unsqueeze /
// Concat / Reshape, then x * cos + rot * sin) on a [B, N, S, D] tensor is
// rewritten to RotaryEmbedding and so lowered to hip.rope with interleaved =
// 1, when the tables repeat each angle at 2i and 2i + 1 by construction, and
// that tables it cannot prove that for keep the primitive form.
// ============================================================================

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<1x1xf16>) -> tensor<1x1xf16> {
    return %arg0 : tensor<1x1xf16>
  }

  // Tables as FLUX builds them: cos and sin of the angles, each repeated
  // twice with Unsqueeze / Tile / Flatten, cast to f16 and broadcast over the
  // heads. B=1, N=2, S=8, D=16.
  // CHECK-LABEL: func.func @flux_interleaved_rope
  // CHECK-NOT: hip.neg
  // CHECK: hip.rope
  // CHECK-SAME: interleaved = 1
  // CHECK-NOT: hip.neg
  // CHECK: return
  func.func @flux_interleaved_rope(%x: tensor<1x2x8x16xf16>,
                                   %ang: tensor<8x8xf32>)
      -> tensor<1x2x8x16xf16> {
    %m1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
    %ax01 = "onnx.Constant"() {value = dense<[0, 1]> : tensor<2xi64>} : () -> tensor<2xi64>
    %rep = "onnx.Constant"() {value = dense<[1, 1, 2]> : tensor<3xi64>} : () -> tensor<3xi64>
    %ones = "onnx.Constant"() {value = dense<1> : tensor<2xi64>} : () -> tensor<2xi64>
    %pairs = "onnx.Constant"() {value = dense<[1, 2, 8, 8, 2]> : tensor<5xi64>} : () -> tensor<5xi64>
    %merge = "onnx.Constant"() {value = dense<[1, 2, 8, 16]> : tensor<4xi64>} : () -> tensor<4xi64>
    %c = "onnx.Cos"(%ang) : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %cu = "onnx.Unsqueeze"(%c, %m1) : (tensor<8x8xf32>, tensor<1xi64>) -> tensor<8x8x1xf32>
    %ct = "onnx.Tile"(%cu, %rep) : (tensor<8x8x1xf32>, tensor<3xi64>) -> tensor<8x8x2xf32>
    %cf = "onnx.Flatten"(%ct) {axis = 1 : si64} : (tensor<8x8x2xf32>) -> tensor<8x16xf32>
    %ch = "onnx.Cast"(%cf) {saturate = 1 : si64, to = f16} : (tensor<8x16xf32>) -> tensor<8x16xf16>
    %cos = "onnx.Unsqueeze"(%ch, %ax01) : (tensor<8x16xf16>, tensor<2xi64>) -> tensor<1x1x8x16xf16>
    %s = "onnx.Sin"(%ang) : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %su = "onnx.Unsqueeze"(%s, %m1) : (tensor<8x8xf32>, tensor<1xi64>) -> tensor<8x8x1xf32>
    %st = "onnx.Tile"(%su, %rep) : (tensor<8x8x1xf32>, tensor<3xi64>) -> tensor<8x8x2xf32>
    %sf = "onnx.Flatten"(%st) {axis = 1 : si64} : (tensor<8x8x2xf32>) -> tensor<8x16xf32>
    %sh = "onnx.Cast"(%sf) {saturate = 1 : si64, to = f16} : (tensor<8x16xf32>) -> tensor<8x16xf16>
    %sin = "onnx.Unsqueeze"(%sh, %ax01) : (tensor<8x16xf16>, tensor<2xi64>) -> tensor<1x1x8x16xf16>
    %r = "onnx.Reshape"(%x, %pairs) {allowzero = 0 : si64} : (tensor<1x2x8x16xf16>, tensor<5xi64>) -> tensor<1x2x8x8x2xf16>
    %a, %b = "onnx.Split"(%r, %ones) {axis = -1 : si64} : (tensor<1x2x8x8x2xf16>, tensor<2xi64>) -> (tensor<1x2x8x8x1xf16>, tensor<1x2x8x8x1xf16>)
    %re = "onnx.Squeeze"(%a, %m1) : (tensor<1x2x8x8x1xf16>, tensor<1xi64>) -> tensor<1x2x8x8xf16>
    %im = "onnx.Squeeze"(%b, %m1) : (tensor<1x2x8x8x1xf16>, tensor<1xi64>) -> tensor<1x2x8x8xf16>
    %nim = "onnx.Neg"(%im) : (tensor<1x2x8x8xf16>) -> tensor<1x2x8x8xf16>
    %u1 = "onnx.Unsqueeze"(%nim, %m1) : (tensor<1x2x8x8xf16>, tensor<1xi64>) -> tensor<1x2x8x8x1xf16>
    %u2 = "onnx.Unsqueeze"(%re, %m1) : (tensor<1x2x8x8xf16>, tensor<1xi64>) -> tensor<1x2x8x8x1xf16>
    %cat = "onnx.Concat"(%u1, %u2) {axis = -1 : si64} : (tensor<1x2x8x8x1xf16>, tensor<1x2x8x8x1xf16>) -> tensor<1x2x8x8x2xf16>
    %rot = "onnx.Reshape"(%cat, %merge) {allowzero = 0 : si64} : (tensor<1x2x8x8x2xf16>, tensor<4xi64>) -> tensor<1x2x8x16xf16>
    %xc = "onnx.Mul"(%x, %cos) : (tensor<1x2x8x16xf16>, tensor<1x1x8x16xf16>) -> tensor<1x2x8x16xf16>
    %rs = "onnx.Mul"(%rot, %sin) : (tensor<1x2x8x16xf16>, tensor<1x1x8x16xf16>) -> tensor<1x2x8x16xf16>
    %y = "onnx.Add"(%xc, %rs) : (tensor<1x2x8x16xf16>, tensor<1x2x8x16xf16>) -> tensor<1x2x8x16xf16>
    return %y : tensor<1x2x8x16xf16>
  }

  // Tables handed in as they are: nothing shows that their pairs are equal,
  // and with unequal pairs the primitive form is not a rotation that
  // RotaryEmbedding expresses. It stays primitive.
  // CHECK-LABEL: func.func @tables_not_provably_paired
  // CHECK-NOT: hip.rope
  // CHECK: hip.neg
  // CHECK: return
  func.func @tables_not_provably_paired(%x: tensor<1x2x8x16xf16>,
                                        %cos: tensor<1x1x8x16xf16>,
                                        %sin: tensor<1x1x8x16xf16>)
      -> tensor<1x2x8x16xf16> {
    %m1 = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
    %ones = "onnx.Constant"() {value = dense<1> : tensor<2xi64>} : () -> tensor<2xi64>
    %pairs = "onnx.Constant"() {value = dense<[1, 2, 8, 8, 2]> : tensor<5xi64>} : () -> tensor<5xi64>
    %merge = "onnx.Constant"() {value = dense<[1, 2, 8, 16]> : tensor<4xi64>} : () -> tensor<4xi64>
    %r = "onnx.Reshape"(%x, %pairs) {allowzero = 0 : si64} : (tensor<1x2x8x16xf16>, tensor<5xi64>) -> tensor<1x2x8x8x2xf16>
    %a, %b = "onnx.Split"(%r, %ones) {axis = -1 : si64} : (tensor<1x2x8x8x2xf16>, tensor<2xi64>) -> (tensor<1x2x8x8x1xf16>, tensor<1x2x8x8x1xf16>)
    %re = "onnx.Squeeze"(%a, %m1) : (tensor<1x2x8x8x1xf16>, tensor<1xi64>) -> tensor<1x2x8x8xf16>
    %im = "onnx.Squeeze"(%b, %m1) : (tensor<1x2x8x8x1xf16>, tensor<1xi64>) -> tensor<1x2x8x8xf16>
    %nim = "onnx.Neg"(%im) : (tensor<1x2x8x8xf16>) -> tensor<1x2x8x8xf16>
    %u1 = "onnx.Unsqueeze"(%nim, %m1) : (tensor<1x2x8x8xf16>, tensor<1xi64>) -> tensor<1x2x8x8x1xf16>
    %u2 = "onnx.Unsqueeze"(%re, %m1) : (tensor<1x2x8x8xf16>, tensor<1xi64>) -> tensor<1x2x8x8x1xf16>
    %cat = "onnx.Concat"(%u1, %u2) {axis = -1 : si64} : (tensor<1x2x8x8x1xf16>, tensor<1x2x8x8x1xf16>) -> tensor<1x2x8x8x2xf16>
    %rot = "onnx.Reshape"(%cat, %merge) {allowzero = 0 : si64} : (tensor<1x2x8x8x2xf16>, tensor<4xi64>) -> tensor<1x2x8x16xf16>
    %xc = "onnx.Mul"(%x, %cos) : (tensor<1x2x8x16xf16>, tensor<1x1x8x16xf16>) -> tensor<1x2x8x16xf16>
    %rs = "onnx.Mul"(%rot, %sin) : (tensor<1x2x8x16xf16>, tensor<1x1x8x16xf16>) -> tensor<1x2x8x16xf16>
    %y = "onnx.Add"(%xc, %rs) : (tensor<1x2x8x16xf16>, tensor<1x2x8x16xf16>) -> tensor<1x2x8x16xf16>
    return %y : tensor<1x2x8x16xf16>
  }
}
