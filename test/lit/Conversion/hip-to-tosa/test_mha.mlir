// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// convert-hip-to-tosa on hip.multi_head_attention inside a rocMLIR kernel:
// the operation becomes one tosa.custom attention op
// (include/hip/Conversion/HipToTosa/TosaAttention.h) on groups of
// G = batch * heads, with TOSA ops around it for the views to and from the
// groups, the projection bias, the flag masks and the key lengths. Each case
// checks the inputs of the op in their order and its implementation_attrs.
// An operation that describeRockAttention refuses fails the conversion; each
// has its own --split-input-file chunk.

// RUN: hip-mlir-opt --convert-hip-to-tosa --split-input-file \
// RUN:   --verify-diagnostics %s | FileCheck %s

// Separate Q, K and V [B, S, D] become [G, S, H] by a reshape, a transpose
// and a reshape each, the result goes back the same way, and the scale
// attribute is the scale of the op.

// CHECK-LABEL: func.func @mha_self(
// CHECK: tosa.reshape %[[Q:[a-z0-9]+]], %{{.*}} -> tensor<1x4x2x8xf16>
// CHECK: tosa.transpose %{{.*}} perms([0, 2, 1, 3]) : (tensor<1x4x2x8xf16>) -> tensor<1x2x4x8xf16>
// CHECK: %[[QG:.*]] = tosa.reshape %{{.*}} -> tensor<2x4x8xf16>
// CHECK: %[[KG:.*]] = tosa.reshape %{{.*}} -> tensor<2x4x8xf16>
// CHECK: %[[VG:.*]] = tosa.reshape %{{.*}} -> tensor<2x4x8xf16>
// CHECK: %[[R:.*]] = tosa.custom %[[QG]], %[[KG]], %[[VG]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<2x4x8xf16>, tensor<2x4x8xf16>, tensor<2x4x8xf16>) -> tensor<2x4x8xf16>
// CHECK: tosa.reshape %[[R]], %{{.*}} -> tensor<1x2x4x8xf16>
// CHECK: tosa.transpose %{{.*}} perms([0, 2, 1, 3]) : (tensor<1x2x4x8xf16>) -> tensor<1x4x2x8xf16>
// CHECK: %[[O:.*]] = tosa.reshape %{{.*}} -> tensor<1x4x16xf16>
// CHECK: return %[[O]]
// CHECK-NOT: hip.multi_head_attention
func.func @mha_self(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                    %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
                    %o: tensor<1x4x16xf16>) -> tensor<1x4x16xf16>
    attributes {rock.kernel} {
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>)
      outs(%o : tensor<1x4x16xf16>)
      {num_heads = 2 : i64, scale = 3.53553391e-01 : f32}
      : tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}


// Without a scale attribute the scale is 1 / sqrt(H). One tensor as Q, K and V
// is three inputs of the op.

// CHECK-LABEL: func.func @mha_default_scale(
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.25;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<8x4x16xf32>, tensor<8x4x16xf32>, tensor<8x4x16xf32>) -> tensor<8x4x16xf32>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_default_scale(%ctx: !hip.context, %x: tensor<2x4x64xf32>,
                             %o: tensor<2x4x64xf32>) -> tensor<2x4x64xf32>
    attributes {rock.kernel} {
  %r = hip.multi_head_attention(%ctx) ins(%x, %x, %x : tensor<2x4x64xf32>, tensor<2x4x64xf32>, tensor<2x4x64xf32>)
      outs(%o : tensor<2x4x64xf32>)
      {num_heads = 4 : i64}
      : tensor<2x4x64xf32>
  return %r : tensor<2x4x64xf32>
}


// More keys than queries, and a value head size of its own.

// CHECK-LABEL: func.func @mha_cross(
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<2x2x8xf16>, tensor<2x4x8xf16>, tensor<2x4x16xf16>) -> tensor<2x2x16xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_cross(%ctx: !hip.context, %q: tensor<1x2x16xf16>,
                     %k: tensor<1x4x16xf16>, %v: tensor<1x4x32xf16>,
                     %o: tensor<1x2x32xf16>) -> tensor<1x2x32xf16>
    attributes {rock.kernel} {
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x2x16xf16>, tensor<1x4x16xf16>, tensor<1x4x32xf16>)
      outs(%o : tensor<1x2x32xf16>)
      {num_heads = 2 : i64}
      : tensor<1x2x32xf16>
  return %r : tensor<1x2x32xf16>
}


// Packed Q, K and V [B, S, N, 3, H]: one slice for each part.

// CHECK-LABEL: func.func @mha_packed_qkv(
// CHECK: tosa.slice %[[QKV:[a-z0-9]+]], %{{.*}} -> tensor<1x4x2x1x8xf16>
// CHECK: tosa.slice %[[QKV]], %{{.*}} -> tensor<1x4x2x1x8xf16>
// CHECK: tosa.slice %[[QKV]], %{{.*}} -> tensor<1x4x2x1x8xf16>
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<2x4x8xf16>, tensor<2x4x8xf16>, tensor<2x4x8xf16>) -> tensor<2x4x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_packed_qkv(%ctx: !hip.context, %qkv: tensor<1x4x2x3x8xf16>,
                          %o: tensor<1x4x16xf16>) -> tensor<1x4x16xf16>
    attributes {rock.kernel} {
  %r = hip.multi_head_attention(%ctx) ins(%qkv : tensor<1x4x2x3x8xf16>)
      outs(%o : tensor<1x4x16xf16>)
      {num_heads = 2 : i64}
      : tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}


// Packed K and V [B, T, N, 2, H] next to a separate Q.

// CHECK-LABEL: func.func @mha_packed_kv(
// CHECK: tosa.slice %[[KV:[a-z0-9]+]], %{{.*}} -> tensor<1x4x2x1x8xf16>
// CHECK: tosa.slice %[[KV]], %{{.*}} -> tensor<1x4x2x1x8xf16>
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<2x4x8xf16>, tensor<2x4x8xf16>, tensor<2x4x8xf16>) -> tensor<2x4x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_packed_kv(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                         %kv: tensor<1x4x2x2x8xf16>,
                         %o: tensor<1x4x16xf16>) -> tensor<1x4x16xf16>
    attributes {rock.kernel} {
  %r = hip.multi_head_attention(%ctx) ins(%q, %kv : tensor<1x4x16xf16>, tensor<1x4x2x2x8xf16>)
      outs(%o : tensor<1x4x16xf16>)
      {num_heads = 2 : i64}
      : tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}


// The projection bias is a slice and a tosa.add on each of Q, K and V, in front
// of the op.

// CHECK-LABEL: func.func @mha_qkv_bias(
// CHECK: tosa.slice %[[BIAS:[a-z0-9]+]], %{{.*}} -> tensor<16xf16>
// CHECK: tosa.add %{{.*}} : (tensor<1x4x2x8xf16>, tensor<1x1x2x8xf16>) -> tensor<1x4x2x8xf16>
// CHECK: tosa.slice %[[BIAS]], %{{.*}} -> tensor<16xf16>
// CHECK: tosa.add %{{.*}} : (tensor<1x4x2x8xf16>, tensor<1x1x2x8xf16>) -> tensor<1x4x2x8xf16>
// CHECK: tosa.slice %[[BIAS]], %{{.*}} -> tensor<16xf16>
// CHECK: tosa.add %{{.*}} : (tensor<1x4x2x8xf16>, tensor<1x1x2x8xf16>) -> tensor<1x4x2x8xf16>
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<2x4x8xf16>, tensor<2x4x8xf16>, tensor<2x4x8xf16>) -> tensor<2x4x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_qkv_bias(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                        %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
                        %bias: tensor<48xf16>, %o: tensor<1x4x16xf16>)
    -> tensor<1x4x16xf16>
    attributes {rock.kernel} {
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v, %bias : tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<48xf16>)
      outs(%o : tensor<1x4x16xf16>)
      {num_heads = 2 : i64}
      : tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}


// An attention_bias that has every element is a term in the shape of the
// scores, [G, S, T].

// CHECK-LABEL: func.func @mha_attn_bias(
// CHECK: %[[AB:.*]] = tosa.reshape %{{.*}} : (tensor<1x2x4x4xf16>, !tosa.shape<3>) -> tensor<2x4x4xf16>
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[AB]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=2x4x4;last_valid_key=0") : (tensor<2x4x8xf16>, tensor<2x4x8xf16>, tensor<2x4x8xf16>, tensor<2x4x4xf16>) -> tensor<2x4x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_attn_bias(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                         %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
                         %ab: tensor<1x2x4x4xf16>, %o: tensor<1x4x16xf16>)
    -> tensor<1x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %ab, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64
    } : (!hip.context, tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x2x4x4xf16>, tensor<1x4x16xf16>) -> tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}


// An attention_bias shared by the batch entries stays [1, N, S, T]; the op
// broadcasts it to the scores [B, N, S, T].

// CHECK-LABEL: func.func @mha_attn_bias_broadcast_batch(
// CHECK-SAME: %[[AB:[a-z0-9]+]]: tensor<1x2x4x4xf16>
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[AB]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=2x2x4x4;last_valid_key=0") : (tensor<4x4x8xf16>, tensor<4x4x8xf16>, tensor<4x4x8xf16>, tensor<1x2x4x4xf16>) -> tensor<4x4x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_attn_bias_broadcast_batch(%ctx: !hip.context,
    %q: tensor<2x4x16xf16>, %k: tensor<2x4x16xf16>, %v: tensor<2x4x16xf16>,
    %ab: tensor<1x2x4x4xf16>, %o: tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %ab, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64
    } : (!hip.context, tensor<2x4x16xf16>, tensor<2x4x16xf16>, tensor<2x4x16xf16>, tensor<1x2x4x4xf16>, tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
  return %r : tensor<2x4x16xf16>
}


// Key lengths [B] with a filter value that masks, here the default -10000, are
// the index of the last valid key of each group: length - 1, once per head,
// and 0 for an entry without a valid key (the kernel reads the index as an
// unsigned number). The length is raised to 1 before the subtraction, so the
// lowest i32 does not wrap to the highest index. The kernel ends its loop
// over the keys at the index.

// CHECK-LABEL: func.func @mha_lengths(
// CHECK-SAME: %[[LEN:[a-z0-9]+]]: tensor<2xi32>
// CHECK-DAG: %[[L:.*]] = tosa.reshape %[[LEN]], %{{.*}} -> tensor<2x1xi32>
// CHECK-DAG: %[[FIRST:.*]] = tosa.const values(dense<1> : tensor<2x1xi32>)
// CHECK: %[[VALID:.*]] = tosa.maximum %[[L]], %[[FIRST]] : (tensor<2x1xi32>, tensor<2x1xi32>) -> tensor<2x1xi32>
// CHECK: %[[ONE:.*]] = tosa.const values(dense<-1> : tensor<2x2xi32>)
// CHECK: %[[LAST:.*]] = tosa.add %[[VALID]], %[[ONE]] : (tensor<2x1xi32>, tensor<2x2xi32>) -> tensor<2x2xi32>
// CHECK: %[[LG:.*]] = tosa.reshape %[[LAST]], %{{.*}} -> tensor<4xi32>
// CHECK-NOT: tosa.select
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[LG]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=none;last_valid_key=1") : (tensor<4x4x8xf16>, tensor<4x6x8xf16>, tensor<4x6x8xf16>, tensor<4xi32>) -> tensor<4x4x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_lengths(%ctx: !hip.context, %q: tensor<2x4x16xf16>,
    %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
    %lengths: tensor<2xi32>, %o: tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %lengths, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64
    } : (!hip.context, tensor<2x4x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2xi32>, tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
  return %r : tensor<2x4x16xf16>
}


// The same for -inf and for the lowest float as the filter value.

// CHECK-LABEL: func.func @mha_lengths_neg_inf_filter(
// CHECK: tosa.custom {{.*}}terms=none;last_valid_key=1")
// CHECK-NOT: hip.multi_head_attention
func.func @mha_lengths_neg_inf_filter(%ctx: !hip.context, %q: tensor<2x4x16xf16>,
    %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
    %lengths: tensor<2xi32>, %o: tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %lengths, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, mask_filter_value = 0xFF800000 : f32
    } : (!hip.context, tensor<2x4x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2xi32>, tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
  return %r : tensor<2x4x16xf16>
}


// CHECK-LABEL: func.func @mha_lengths_lowest_filter(
// CHECK: tosa.custom {{.*}}terms=none;last_valid_key=1")
// CHECK-NOT: hip.multi_head_attention
func.func @mha_lengths_lowest_filter(%ctx: !hip.context, %q: tensor<2x4x16xf16>,
    %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
    %lengths: tensor<2xi32>, %o: tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %lengths, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, mask_filter_value = 0xFF7FFFFF : f32
    } : (!hip.context, tensor<2x4x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2xi32>, tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
  return %r : tensor<2x4x16xf16>
}


// Key lengths with a filter value above -10000 are an f32 term: 0 for a key
// in front of the length, the filter value behind it. Such a value is
// arithmetic on the scores, not a dropped key: a masked key still counts.

// CHECK-LABEL: func.func @mha_lengths_small_filter(
// CHECK-DAG: %[[ZERO:.*]] = tosa.const values(dense<0.000000e+00> : tensor<2x1x1x6xf32>)
// CHECK-DAG: %[[FILTER:.*]] = tosa.const values(dense<-1.000000e+02> : tensor<2x1x1x6xf32>)
// CHECK-DAG: %[[KEYS:.*]] = tosa.const values(dense<{{\[\[\[\[}}0, 1, 2, 3, 4, 5]]]]> : tensor<1x1x1x6xi32>)
// CHECK: %[[KEEP:.*]] = tosa.greater %{{.*}}, %[[KEYS]] : (tensor<2x1x1x1xi32>, tensor<1x1x1x6xi32>) -> tensor<2x1x1x6xi1>
// CHECK: %[[MASK:.*]] = tosa.select %[[KEEP]], %[[ZERO]], %[[FILTER]]
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[MASK]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=2x2x4x6;last_valid_key=0") : (tensor<4x4x8xf16>, tensor<4x6x8xf16>, tensor<4x6x8xf16>, tensor<2x1x1x6xf32>) -> tensor<4x4x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_lengths_small_filter(%ctx: !hip.context, %q: tensor<2x4x16xf16>,
    %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
    %lengths: tensor<2xi32>, %o: tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %lengths, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, mask_filter_value = -100.0 : f32
    } : (!hip.context, tensor<2x4x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2xi32>, tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
  return %r : tensor<2x4x16xf16>
}


// Flags [B, T] are an f32 term [B, 1, 1, T]: 0 for a flag above 0, the filter
// value otherwise.

// CHECK-LABEL: func.func @mha_key_flags(
// CHECK-DAG: %[[ZERO:.*]] = tosa.const values(dense<0.000000e+00> : tensor<2x1x1x6xf32>)
// CHECK-DAG: %[[FILTER:.*]] = tosa.const values(dense<-1.000000e+04> : tensor<2x1x1x6xf32>)
// CHECK: %[[KEEP:.*]] = tosa.greater %{{.*}} : (tensor<2x1x1x6xi32>, tensor<2x1x1x6xi32>) -> tensor<2x1x1x6xi1>
// CHECK: %[[MASK:.*]] = tosa.select %[[KEEP]], %[[ZERO]], %[[FILTER]]
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[MASK]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=2x2x4x6;last_valid_key=0") : (tensor<4x4x8xf16>, tensor<4x6x8xf16>, tensor<4x6x8xf16>, tensor<2x1x1x6xf32>) -> tensor<4x4x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_key_flags(%ctx: !hip.context, %q: tensor<2x4x16xf16>,
                         %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
                         %mask: tensor<2x6xi32>, %o: tensor<2x4x16xf16>)
    -> tensor<2x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %mask, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64
    } : (!hip.context, tensor<2x4x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2x6xi32>, tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
  return %r : tensor<2x4x16xf16>
}


// Flags [B, S, T] are a term [B, 1, S, T].

// CHECK-LABEL: func.func @mha_query_key_flags(
// CHECK: %[[KEEP:.*]] = tosa.greater %{{.*}} : (tensor<2x1x4x6xi32>, tensor<2x1x4x6xi32>) -> tensor<2x1x4x6xi1>
// CHECK: %[[MASK:.*]] = tosa.select %[[KEEP]],
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[MASK]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=2x2x4x6;last_valid_key=0") : (tensor<4x4x8xf16>, tensor<4x6x8xf16>, tensor<4x6x8xf16>, tensor<2x1x4x6xf32>) -> tensor<4x4x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_query_key_flags(%ctx: !hip.context, %q: tensor<2x4x16xf16>,
                               %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
                               %mask: tensor<2x4x6xi32>, %o: tensor<2x4x16xf16>)
    -> tensor<2x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %mask, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64
    } : (!hip.context, tensor<2x4x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2x4x6xi32>, tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
  return %r : tensor<2x4x16xf16>
}


// unidirectional is the causal setting of the op: no mask tensor.

// CHECK-LABEL: func.func @mha_unidirectional(
// CHECK-NOT: tosa.select
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=1;factor=none;terms=none;last_valid_key=0") : (tensor<2x4x8xf16>, tensor<2x4x8xf16>, tensor<2x4x8xf16>) -> tensor<2x4x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_unidirectional(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                              %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
                              %o: tensor<1x4x16xf16>) -> tensor<1x4x16xf16>
    attributes {rock.kernel} {
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>)
      outs(%o : tensor<1x4x16xf16>)
      {num_heads = 2 : i64, unidirectional = 1 : i64}
      : tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}


// A finite filter value beyond 2^127, here the lowest float, is given to the
// op as -2^127. The kernel scales the scores by log2(e), which would turn the
// lowest float into -inf and a row without a valid key into a fully masked
// row. Every score below 2^102 is absorbed in both values alike, so the
// softmax is the one of the operation.

// CHECK-LABEL: func.func @mha_flags_lowest_filter(
// CHECK-DAG: %[[ZERO:.*]] = tosa.const values(dense<0.000000e+00> : tensor<2x1x1x6xf32>)
// CHECK-DAG: %[[FILTER:.*]] = tosa.const values(dense<-1.70141183E+38> : tensor<2x1x1x6xf32>)
// CHECK: %[[MASK:.*]] = tosa.select %{{.*}}, %[[ZERO]], %[[FILTER]]
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[MASK]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=2x2x4x6;last_valid_key=0")
// CHECK-NOT: hip.multi_head_attention
func.func @mha_flags_lowest_filter(%ctx: !hip.context,
    %q: tensor<2x4x16xf16>, %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
    %mask: tensor<2x6xi32>, %o: tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %mask, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, mask_filter_value = 0xFF7FFFFF : f32
    } : (!hip.context, tensor<2x4x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2x6xi32>, tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
  return %r : tensor<2x4x16xf16>
}


// The same for a positive filter value: the limit keeps the sign.

// CHECK-LABEL: func.func @mha_flags_largest_filter(
// CHECK-DAG: %[[FILTER:.*]] = tosa.const values(dense<1.70141183E+38> : tensor<2x1x1x6xf32>)
// CHECK: %[[MASK:.*]] = tosa.select %{{.*}}, %{{.*}}, %[[FILTER]]
// CHECK: tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[MASK]] operator_name("attention")
func.func @mha_flags_largest_filter(%ctx: !hip.context,
    %q: tensor<2x4x16xf16>, %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
    %mask: tensor<2x6xi32>, %o: tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %mask, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, mask_filter_value = 0x7F7FFFFF : f32
    } : (!hip.context, tensor<2x4x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2x6xi32>, tensor<2x4x16xf16>) -> tensor<2x4x16xf16>
  return %r : tensor<2x4x16xf16>
}


// unidirectional is the causal mask of the op next to every mask and score
// term: the kernel drops the keys behind the query and skips their tiles. No
// mask tensor states it, also where the arithmetic of the operation (the
// lowest float for a key behind the query) differs in a row whose visible
// keys are all masked. Key lengths stay the index of the last valid key.

// CHECK-LABEL: func.func @mha_unidirectional_lengths(
// CHECK-NOT: tosa.select
// CHECK: tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=1;factor=none;terms=none;last_valid_key=1") : (tensor<4x6x8xf16>, tensor<4x6x8xf16>, tensor<4x6x8xf16>, tensor<4xi32>) -> tensor<4x6x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_unidirectional_lengths(%ctx: !hip.context,
    %q: tensor<2x6x16xf16>, %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
    %lengths: tensor<2xi32>, %o: tensor<2x6x16xf16>) -> tensor<2x6x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %lengths, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, unidirectional = 1 : i64
    } : (!hip.context, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2xi32>, tensor<2x6x16xf16>) -> tensor<2x6x16xf16>
  return %r : tensor<2x6x16xf16>
}


// Flags with the lowest float as the filter value: the term is the padding
// alone, [B, 1, 1, T], with -2^127 for a padded key.

// CHECK-LABEL: func.func @mha_unidirectional_flags_lowest_filter(
// CHECK-DAG: %[[FILTER:.*]] = tosa.const values(dense<-1.70141183E+38> : tensor<2x1x1x6xf32>)
// CHECK: %[[MASK:.*]] = tosa.select %{{.*}}, %{{.*}}, %[[FILTER]] : (tensor<2x1x1x6xi1>
// CHECK-NOT: tosa.select
// CHECK: tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[MASK]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=1;factor=none;terms=2x2x6x6;last_valid_key=0")
// CHECK-NOT: hip.multi_head_attention
func.func @mha_unidirectional_flags_lowest_filter(%ctx: !hip.context,
    %q: tensor<2x6x16xf16>, %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
    %mask: tensor<2x6xi32>, %o: tensor<2x6x16xf16>) -> tensor<2x6x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %mask, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, unidirectional = 1 : i64,
      mask_filter_value = 0xFF7FFFFF : f32
    } : (!hip.context, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2x6xi32>, tensor<2x6x16xf16>) -> tensor<2x6x16xf16>
  return %r : tensor<2x6x16xf16>
}


// Flags with -inf as the filter value.

// CHECK-LABEL: func.func @mha_unidirectional_flags_neg_inf(
// CHECK-DAG: %[[FILTER:.*]] = tosa.const values(dense<0xFF800000> : tensor<2x1x1x6xf32>)
// CHECK: %[[MASK:.*]] = tosa.select %{{.*}}, %{{.*}}, %[[FILTER]] : (tensor<2x1x1x6xi1>
// CHECK-NOT: tosa.select
// CHECK: tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[MASK]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=1;factor=none;terms=2x2x6x6;last_valid_key=0")
// CHECK-NOT: hip.multi_head_attention
func.func @mha_unidirectional_flags_neg_inf(%ctx: !hip.context,
    %q: tensor<2x6x16xf16>, %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>,
    %mask: tensor<2x6xi32>, %o: tensor<2x6x16xf16>) -> tensor<2x6x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %mask, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, unidirectional = 1 : i64,
      mask_filter_value = 0xFF800000 : f32
    } : (!hip.context, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2x6xi32>, tensor<2x6x16xf16>) -> tensor<2x6x16xf16>
  return %r : tensor<2x6x16xf16>
}


// An attention_bias is a run-time term that may hold -inf for every key a
// query sees. The causal mask stays the one of the op.

// CHECK-LABEL: func.func @mha_unidirectional_attn_bias(
// CHECK-NOT: tosa.select
// CHECK: %[[AB:.*]] = tosa.reshape %{{.*}} : (tensor<1x2x4x4xf16>, !tosa.shape<3>) -> tensor<2x4x4xf16>
// CHECK: tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[AB]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=1;factor=none;terms=2x4x4;last_valid_key=0")
// CHECK-NOT: hip.multi_head_attention
func.func @mha_unidirectional_attn_bias(%ctx: !hip.context,
    %q: tensor<1x4x16xf16>, %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
    %ab: tensor<1x2x4x4xf16>, %o: tensor<1x4x16xf16>) -> tensor<1x4x16xf16>
    attributes {rock.kernel} {
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %ab, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, unidirectional = 1 : i64
    } : (!hip.context, tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x2x4x4xf16>, tensor<1x4x16xf16>) -> tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}

// The operation never masks its last query, so one query is not causal.

// CHECK-LABEL: func.func @mha_unidirectional_one_query(
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<2x1x8xf16>, tensor<2x4x8xf16>, tensor<2x4x8xf16>) -> tensor<2x1x8xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_unidirectional_one_query(%ctx: !hip.context,
    %q: tensor<1x1x16xf16>, %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
    %o: tensor<1x1x16xf16>) -> tensor<1x1x16xf16>
    attributes {rock.kernel} {
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x1x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>)
      outs(%o : tensor<1x1x16xf16>)
      {num_heads = 2 : i64, unidirectional = 1 : i64}
      : tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}


// K and V split into heads [B, N, T, H] are one reshape each, and only Q takes
// its part of the projection bias.

// CHECK-LABEL: func.func @mha_split_heads(
// CHECK-SAME: %[[K:[a-z0-9]+]]: tensor<2x2x6x8xf16>, %[[V:[a-z0-9]+]]: tensor<2x2x6x12xf16>
// CHECK: tosa.add %{{.*}} : (tensor<2x4x2x8xf16>, tensor<1x1x2x8xf16>) -> tensor<2x4x2x8xf16>
// CHECK-NOT: tosa.add
// CHECK: %[[KG:.*]] = tosa.reshape %[[K]], %{{.*}} -> tensor<4x6x8xf16>
// CHECK: %[[VG:.*]] = tosa.reshape %[[V]], %{{.*}} -> tensor<4x6x12xf16>
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %[[KG]], %[[VG]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35355338;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<4x4x8xf16>, tensor<4x6x8xf16>, tensor<4x6x12xf16>) -> tensor<4x4x12xf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_split_heads(%ctx: !hip.context, %q: tensor<2x4x16xf16>,
                           %k: tensor<2x2x6x8xf16>, %v: tensor<2x2x6x12xf16>,
                           %bias: tensor<56xf16>, %o: tensor<2x4x24xf16>)
    -> tensor<2x4x24xf16>
    attributes {rock.kernel} {
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v, %bias : tensor<2x4x16xf16>, tensor<2x2x6x8xf16>, tensor<2x2x6x12xf16>, tensor<56xf16>)
      outs(%o : tensor<2x4x24xf16>)
      {num_heads = 2 : i64}
      : tensor<2x4x24xf16>
  return %r : tensor<2x4x24xf16>
}


// Every feature at once, in bf16: the causal mask and the key lengths are
// those of the op. The inputs are Q, K, V, the term and the last valid keys,
// in this order.

// CHECK-LABEL: func.func @mha_all(
// CHECK-SAME: %[[AB:[a-z0-9]+]]: tensor<1x4x8x8xbf16>
// CHECK-NOT: tosa.select
// CHECK: %[[LG:.*]] = tosa.reshape %{{.*}} -> tensor<8xi32>
// CHECK: %[[R:.*]] = tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[AB]], %[[LG]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.25;keys=rows;causal=1;factor=none;terms=2x4x8x8;last_valid_key=1") : (tensor<8x8x8xbf16>, tensor<8x8x8xbf16>, tensor<8x8x16xbf16>, tensor<1x4x8x8xbf16>, tensor<8xi32>) -> tensor<8x8x16xbf16>
// CHECK-NOT: hip.multi_head_attention
func.func @mha_all(%ctx: !hip.context, %q: tensor<2x8x32xbf16>,
                   %k: tensor<2x8x32xbf16>, %v: tensor<2x8x64xbf16>,
                   %bias: tensor<128xbf16>, %lengths: tensor<2xi32>,
                   %ab: tensor<1x4x8x8xbf16>, %o: tensor<2x8x64xbf16>)
    -> tensor<2x8x64xbf16>
    attributes {rock.kernel} {
  %r = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v, %bias, %lengths, %ab : tensor<2x8x32xbf16>,
          tensor<2x8x32xbf16>, tensor<2x8x64xbf16>, tensor<128xbf16>,
          tensor<2xi32>, tensor<1x4x8x8xbf16>)
      outs(%o : tensor<2x8x64xbf16>)
      {num_heads = 4 : i64, scale = 0.25 : f32, unidirectional = 1 : i64,
       mask_filter_value = 0xFF800000 : f32}
      : tensor<2x8x64xbf16>
  return %r : tensor<2x8x64xbf16>
}


// The context of an outlined kernel is a ub.poison.

// CHECK-LABEL: func.func @mha_poison_ctx(
// CHECK: tosa.custom {{.*}} operator_name("attention") domain_name("hip")
// CHECK-NOT: hip.
func.func @mha_poison_ctx(%q: tensor<1x4x16xf16>, %k: tensor<1x4x16xf16>,
                          %v: tensor<1x4x16xf16>, %o: tensor<1x4x16xf16>)
    -> tensor<1x4x16xf16>
    attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>)
      outs(%o : tensor<1x4x16xf16>)
      {num_heads = 2 : i64}
      : tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}


// A function that is no rocMLIR kernel is left alone.

// CHECK-LABEL: func.func @no_rock_kernel(
// CHECK: hip.multi_head_attention
// CHECK-NOT: tosa.
func.func @no_rock_kernel(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                          %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
                          %o: tensor<1x4x16xf16>) -> tensor<1x4x16xf16> {
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>)
      outs(%o : tensor<1x4x16xf16>)
      {num_heads = 2 : i64}
      : tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}

// -----

// A key/value cache with present results.
func.func @past_rejected(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                         %k: tensor<1x1x16xf16>, %v: tensor<1x1x16xf16>,
                         %past_k: tensor<1x2x3x8xf16>, %past_v: tensor<1x2x3x8xf16>,
                         %o: tensor<1x1x16xf16>, %pk: tensor<1x2x4x8xf16>,
                         %pv: tensor<1x2x4x8xf16>)
    -> (tensor<1x1x16xf16>, tensor<1x2x4x8xf16>, tensor<1x2x4x8xf16>)
    attributes {rock.kernel} {
  // expected-error@+1 {{failed to legalize operation 'hip.multi_head_attention'}}
  %r:3 = "hip.multi_head_attention"(%ctx, %q, %k, %v, %past_k, %past_v, %o, %pk, %pv) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0>,
      num_heads = 2 : i64
    } : (!hip.context, tensor<1x1x16xf16>, tensor<1x1x16xf16>, tensor<1x1x16xf16>, tensor<1x2x3x8xf16>, tensor<1x2x3x8xf16>, tensor<1x1x16xf16>, tensor<1x2x4x8xf16>, tensor<1x2x4x8xf16>) -> (tensor<1x1x16xf16>, tensor<1x2x4x8xf16>, tensor<1x2x4x8xf16>)
  return %r#0, %r#1, %r#2 : tensor<1x1x16xf16>, tensor<1x2x4x8xf16>, tensor<1x2x4x8xf16>
}

// -----

// A cache in a shared buffer.
func.func @share_buffer_rejected(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                                 %k: tensor<1x1x16xf16>, %v: tensor<1x1x16xf16>,
                                 %past_k: tensor<1x2x4x8xf16>,
                                 %past_v: tensor<1x2x4x8xf16>,
                                 %len: tensor<1xi32>,
                                 %o: tensor<1x1x16xf16>, %pk: tensor<1x2x4x8xf16>,
                                 %pv: tensor<1x2x4x8xf16>)
    -> (tensor<1x1x16xf16>, tensor<1x2x4x8xf16>, tensor<1x2x4x8xf16>)
    attributes {rock.kernel} {
  // expected-error@+1 {{failed to legalize operation 'hip.multi_head_attention'}}
  %r:3 = "hip.multi_head_attention"(%ctx, %q, %k, %v, %past_k, %past_v, %len, %o, %pk, %pv) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0>,
      num_heads = 2 : i64
    } : (!hip.context, tensor<1x1x16xf16>, tensor<1x1x16xf16>, tensor<1x1x16xf16>, tensor<1x2x4x8xf16>, tensor<1x2x4x8xf16>, tensor<1xi32>, tensor<1x1x16xf16>, tensor<1x2x4x8xf16>, tensor<1x2x4x8xf16>) -> (tensor<1x1x16xf16>, tensor<1x2x4x8xf16>, tensor<1x2x4x8xf16>)
  return %r#0, %r#1, %r#2 : tensor<1x1x16xf16>, tensor<1x2x4x8xf16>, tensor<1x2x4x8xf16>
}

// -----

func.func @cache_indirection_rejected(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                                      %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
                                      %ind: tensor<1x1x4xi32>,
                                      %o: tensor<1x4x16xf16>) -> tensor<1x4x16xf16>
    attributes {rock.kernel} {
  // expected-error@+1 {{failed to legalize operation 'hip.multi_head_attention'}}
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %ind, %o) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64
    } : (!hip.context, tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x1x4xi32>, tensor<1x4x16xf16>) -> tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}

// -----

// The qk result.
func.func @qk_rejected(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                       %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
                       %o: tensor<1x4x16xf16>, %qk: tensor<1x2x4x4xf16>)
    -> (tensor<1x4x16xf16>, tensor<1x2x4x4xf16>)
    attributes {rock.kernel} {
  // expected-error@+1 {{failed to legalize operation 'hip.multi_head_attention'}}
  %r:2 = "hip.multi_head_attention"(%ctx, %q, %k, %v, %o, %qk) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1>,
      num_heads = 2 : i64, qk_output = 1 : i64
    } : (!hip.context, tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x2x4x4xf16>) -> (tensor<1x4x16xf16>, tensor<1x2x4x4xf16>)
  return %r#0, %r#1 : tensor<1x4x16xf16>, tensor<1x2x4x4xf16>
}

// -----

// unidirectional with more keys than queries: the mask of the operation is
// not the causal mask of the op.
func.func @causal_cross_rejected(%ctx: !hip.context, %q: tensor<1x2x16xf16>,
                                 %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
                                 %o: tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
    attributes {rock.kernel} {
  // expected-error@+1 {{failed to legalize operation 'hip.multi_head_attention'}}
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x2x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>)
      outs(%o : tensor<1x2x16xf16>)
      {num_heads = 2 : i64, unidirectional = 1 : i64}
      : tensor<1x2x16xf16>
  return %r : tensor<1x2x16xf16>
}

// -----

// A dynamic shape.
func.func @dynamic_rejected(%ctx: !hip.context, %q: tensor<?x4x16xf16>,
                            %k: tensor<?x4x16xf16>, %v: tensor<?x4x16xf16>,
                            %o: tensor<?x4x16xf16>) -> tensor<?x4x16xf16>
    attributes {rock.kernel} {
  // expected-error@+1 {{failed to legalize operation 'hip.multi_head_attention'}}
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<?x4x16xf16>, tensor<?x4x16xf16>, tensor<?x4x16xf16>)
      outs(%o : tensor<?x4x16xf16>)
      {num_heads = 2 : i64}
      : tensor<?x4x16xf16>
  return %r : tensor<?x4x16xf16>
}
