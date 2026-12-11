// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// The optional id mask round-trips through the custom assembly format.
// CHECK-LABEL: func.func @ids_roundtrip
// CHECK: hip.multi_head_attention(%arg0) ins(%arg1, %arg2, %arg3 :
// CHECK-SAME: ids(%arg4, %arg5 : tensor<?xi64>, tensor<1xi64>) outs(%arg6 :
func.func @ids_roundtrip(%ctx: !hip.context, %q: tensor<1x?x1152xf16>,
                         %k: tensor<1x?x1152xf16>, %v: tensor<1x?x1152xf16>,
                         %rid: tensor<?xi64>, %cid: tensor<1xi64>,
                         %o: tensor<1x?x1152xf16>) -> tensor<1x?x1152xf16> {
  %r = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<1x?x1152xf16>, tensor<1x?x1152xf16>,
                       tensor<1x?x1152xf16>)
      ids(%rid, %cid : tensor<?xi64>, tensor<1xi64>)
      outs(%o : tensor<1x?x1152xf16>)
      {num_heads = 16 : i64, mask_filter_value = -1.000000e+04 : f32,
       scale = 0.117851131 : f32, unidirectional = 0 : i64}
      : tensor<1x?x1152xf16>
  return %r : tensor<1x?x1152xf16>
}

// -----

func.func @ids_only_row(%ctx: !hip.context, %q: tensor<1x8x64xf16>,
                        %rid: tensor<8xi64>, %o: tensor<1x8x64xf16>)
    -> tensor<1x8x64xf16> {
  // expected-error @+1 {{row_ids and col_ids must be given together}}
  %r = "hip.multi_head_attention"(%ctx, %q, %rid, %o) {
      operandSegmentSizes = array<i32: 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0>,
      num_heads = 4 : i64, mask_filter_value = -1.000000e+04 : f32,
      scale = 0.25 : f32, unidirectional = 0 : i64}
      : (!hip.context, tensor<1x8x64xf16>, tensor<8xi64>, tensor<1x8x64xf16>)
      -> tensor<1x8x64xf16>
  return %r : tensor<1x8x64xf16>
}

// -----

func.func @ids_bad_type(%ctx: !hip.context, %q: tensor<1x8x64xf16>,
                        %rid: tensor<8xi32>, %cid: tensor<8xi32>,
                        %o: tensor<1x8x64xf16>) -> tensor<1x8x64xf16> {
  // expected-error @+1 {{id mask vectors must be rank-1 i64, got 'tensor<8xi32>'}}
  %r = hip.multi_head_attention(%ctx)
      ins(%q : tensor<1x8x64xf16>)
      ids(%rid, %cid : tensor<8xi32>, tensor<8xi32>)
      outs(%o : tensor<1x8x64xf16>)
      {num_heads = 4 : i64, mask_filter_value = -1.000000e+04 : f32,
       scale = 0.25 : f32, unidirectional = 0 : i64}
      : tensor<1x8x64xf16>
  return %r : tensor<1x8x64xf16>
}
