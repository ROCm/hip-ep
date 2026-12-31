// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-unpack-attention-inputs --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-unpack-attention-inputs --verify-each -o %t.again
// RUN: diff %t %t.again

// hip-unpack-attention-inputs gives the runtime attention kernel the separate
// [B, S, N * H] operands it reads. The pack axis moves to the front, so each
// part is one contiguous slice. An attention whose operands are not packed as
// the operation defines stays as it is.

// K and V packed in the key; the query is untouched.
// CHECK-LABEL: func.func @packed_kv
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[Q:[^:, ]+]]: tensor<2x8x64xf16>, %[[KV:[^:, ]+]]: tensor<2x6x4x2x16xf16>)
// CHECK: %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[KV]] : tensor<2x6x4x2x16xf16>)
// CHECK-SAME: perm = [3, 0, 1, 2, 4]
// CHECK: %[[C:.*]] = tensor.collapse_shape %[[T]] {{\[\[}}0], [1], [2], [3, 4]] : tensor<2x2x6x4x16xf16> into tensor<2x2x6x64xf16>
// CHECK-DAG: %[[K:.*]] = tensor.extract_slice %[[C]][0, 0, 0, 0] [1, 2, 6, 64] [1, 1, 1, 1] : tensor<2x2x6x64xf16> to tensor<2x6x64xf16>
// CHECK-DAG: %[[V:.*]] = tensor.extract_slice %[[C]][1, 0, 0, 0] [1, 2, 6, 64] [1, 1, 1, 1] : tensor<2x2x6x64xf16> to tensor<2x6x64xf16>
// CHECK: hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[V]] : tensor<2x8x64xf16>, tensor<2x6x64xf16>, tensor<2x6x64xf16>)
// CHECK-SAME: num_heads = 4 : i64
// CHECK-SAME: scale = 3.000000e-01 : f32
func.func @packed_kv(%ctx: !hip.context, %q: tensor<2x8x64xf16>,
                     %kv: tensor<2x6x4x2x16xf16>) -> tensor<2x8x64xf16> {
  %init = tensor.empty() : tensor<2x8x64xf16>
  %y = hip.multi_head_attention(%ctx)
      ins(%q, %kv : tensor<2x8x64xf16>, tensor<2x6x4x2x16xf16>)
      outs(%init : tensor<2x8x64xf16>)
      {num_heads = 4 : i64, mask_filter_value = -1.000000e+04 : f32,
       scale = 3.000000e-01 : f32, unidirectional = 0 : i64}
      : tensor<2x8x64xf16>
  return %y : tensor<2x8x64xf16>
}

// Dynamic batch and sequence lengths.
// CHECK-LABEL: func.func @packed_kv_dynamic
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[Q:[^:, ]+]]: tensor<?x?x320xf16>, %[[KV:[^:, ]+]]: tensor<?x?x8x2x40xf16>
// CHECK: %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[KV]] : tensor<?x?x8x2x40xf16>)
// CHECK: %[[C:.*]] = tensor.collapse_shape %[[T]] {{.*}} : tensor<2x?x?x8x40xf16> into tensor<2x?x?x320xf16>
// CHECK-DAG: %[[K:.*]] = tensor.extract_slice %[[C]][0, 0, 0, 0] {{.*}} : tensor<2x?x?x320xf16> to tensor<?x?x320xf16>
// CHECK-DAG: %[[V:.*]] = tensor.extract_slice %[[C]][1, 0, 0, 0] {{.*}} : tensor<2x?x?x320xf16> to tensor<?x?x320xf16>
// CHECK: hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[V]] :
func.func @packed_kv_dynamic(%ctx: !hip.context, %q: tensor<?x?x320xf16>,
                             %kv: tensor<?x?x8x2x40xf16>,
                             %init: tensor<?x?x320xf16>) -> tensor<?x?x320xf16> {
  %y = hip.multi_head_attention(%ctx)
      ins(%q, %kv : tensor<?x?x320xf16>, tensor<?x?x8x2x40xf16>)
      outs(%init : tensor<?x?x320xf16>)
      {num_heads = 8 : i64, mask_filter_value = -1.000000e+04 : f32,
       scale = 0.000000e+00 : f32, unidirectional = 0 : i64}
      : tensor<?x?x320xf16>
  return %y : tensor<?x?x320xf16>
}

// Q, K and V packed in the query, in that order.
// CHECK-LABEL: func.func @packed_qkv_dynamic
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[QKV:[^:, ]+]]: tensor<?x?x8x3x40xf16>
// CHECK: %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[QKV]] : tensor<?x?x8x3x40xf16>)
// CHECK-SAME: perm = [3, 0, 1, 2, 4]
// CHECK: %[[C:.*]] = tensor.collapse_shape %[[T]] {{.*}} : tensor<3x?x?x8x40xf16> into tensor<3x?x?x320xf16>
// CHECK-DAG: %[[Q:.*]] = tensor.extract_slice %[[C]][0, 0, 0, 0]
// CHECK-DAG: %[[K:.*]] = tensor.extract_slice %[[C]][1, 0, 0, 0]
// CHECK-DAG: %[[V:.*]] = tensor.extract_slice %[[C]][2, 0, 0, 0]
// CHECK: hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[V]] :
// CHECK-SAME: unidirectional = 1 : i64
func.func @packed_qkv_dynamic(%ctx: !hip.context, %qkv: tensor<?x?x8x3x40xf16>,
                              %init: tensor<?x?x320xf16>) -> tensor<?x?x320xf16> {
  %y = hip.multi_head_attention(%ctx)
      ins(%qkv : tensor<?x?x8x3x40xf16>)
      outs(%init : tensor<?x?x320xf16>)
      {num_heads = 8 : i64, mask_filter_value = -1.000000e+04 : f32,
       scale = 0.000000e+00 : f32, unidirectional = 1 : i64}
      : tensor<?x?x320xf16>
  return %y : tensor<?x?x320xf16>
}

// KEEP: separate operands.
// CHECK-LABEL: func.func @keep_separate
// CHECK-NOT: hip.transpose
// CHECK: hip.multi_head_attention
// CHECK-SAME: tensor<2x8x64xf16>, tensor<2x6x64xf16>, tensor<2x6x64xf16>)
func.func @keep_separate(%ctx: !hip.context, %q: tensor<2x8x64xf16>,
                         %k: tensor<2x6x64xf16>, %v: tensor<2x6x64xf16>)
    -> tensor<2x8x64xf16> {
  %init = tensor.empty() : tensor<2x8x64xf16>
  %y = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x64xf16>, tensor<2x6x64xf16>, tensor<2x6x64xf16>)
      outs(%init : tensor<2x8x64xf16>)
      {num_heads = 4 : i64, mask_filter_value = -1.000000e+04 : f32,
       scale = 0.000000e+00 : f32, unidirectional = 0 : i64}
      : tensor<2x8x64xf16>
  return %y : tensor<2x8x64xf16>
}

// KEEP: dim 2 of the key is not the head count.
// CHECK-LABEL: func.func @keep_other_head_count
// CHECK-NOT: hip.transpose
// CHECK: hip.multi_head_attention
// CHECK-SAME: tensor<2x6x8x2x8xf16>)
func.func @keep_other_head_count(%ctx: !hip.context, %q: tensor<2x8x64xf16>,
                                 %kv: tensor<2x6x8x2x8xf16>)
    -> tensor<2x8x64xf16> {
  %init = tensor.empty() : tensor<2x8x64xf16>
  %y = hip.multi_head_attention(%ctx)
      ins(%q, %kv : tensor<2x8x64xf16>, tensor<2x6x8x2x8xf16>)
      outs(%init : tensor<2x8x64xf16>)
      {num_heads = 4 : i64, mask_filter_value = -1.000000e+04 : f32,
       scale = 0.000000e+00 : f32, unidirectional = 0 : i64}
      : tensor<2x8x64xf16>
  return %y : tensor<2x8x64xf16>
}
