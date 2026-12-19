// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// tosa-attention-to-rock: the tosa.custom attention op that
// convert-hip-to-tosa writes (include/hip/Conversion/HipToTosa/TosaAttention.h)
// becomes the rock.attention it describes. Each setting of the
// implementation_attrs has a case, and each kind of op that breaks the
// contract is refused with a diagnostic, in its own --split-input-file chunk.

// REQUIRES: hip_rocmlir
// RUN: hip-mlir-opt --tosa-attention-to-rock --split-input-file \
// RUN:   --verify-diagnostics %s | FileCheck %s

// Keys in rows [G, T, H] are the transposed form of the kernel's keys. f32
// scores need no cast and a scale of 1 no multiplication: the body yields the
// product.

// CHECK-LABEL: func.func @plain(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<4x8x16xf32>, %[[K:[a-z0-9]+]]: tensor<4x6x16xf32>, %[[V:[a-z0-9]+]]: tensor<4x6x32xf32>)
// CHECK-NEXT: %[[R:.*]] = rock.attention{
// CHECK-NEXT: qk = %[[Q]] * tr %[[K]] : tensor<4x8x16xf32>, tensor<4x6x16xf32>
// CHECK-NEXT: qk = elementwise {
// CHECK-NEXT: ^bb0(%[[QK:.*]]: tensor<4x8x6xf32>):
// CHECK-NEXT: rock.yield %[[QK]] : tensor<4x8x6xf32>
// CHECK-NEXT: }
// CHECK-NEXT: softmax(qk) * %[[V]] : tensor<4x6x32xf32>
// CHECK-NEXT: } {numHeadsKV = 1 : i32, numHeadsQ = 1 : i32, softmaxType = f32, splitKV = 1 : i32} -> tensor<4x8x32xf32>
// CHECK-NEXT: return %[[R]]
func.func @plain(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  %r = tosa.custom %q, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// Keys in columns [G, H, T] are the kernel's own layout. The half-precision
// product widens to f32 before the scale, a constant in front of the op, and
// causal is the attribute.

// CHECK-LABEL: func.func @scale_columns_causal(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<4x8x16xf16>, %[[K:[a-z0-9]+]]: tensor<4x16x8xf16>, %[[V:[a-z0-9]+]]: tensor<4x8x16xf16>)
// CHECK-NEXT: %[[SCALE:.*]] = tosa.const values(dense<2.500000e-01> : tensor<4x8x8xf32>)
// CHECK-NEXT: %[[R:.*]] = rock.attention{
// CHECK-NEXT: qk = %[[Q]] * %[[K]] : tensor<4x8x16xf16>, tensor<4x16x8xf16>
// CHECK-NEXT: causal
// CHECK-NEXT: qk = elementwise {
// CHECK-NEXT: ^bb0(%[[QK:.*]]: tensor<4x8x8xf16>):
// CHECK-NEXT: %[[WIDE:.*]] = arith.extf %[[QK]] : tensor<4x8x8xf16> to tensor<4x8x8xf32>
// CHECK-NEXT: %[[SCALED:.*]] = arith.mulf %[[WIDE]], %[[SCALE]] : tensor<4x8x8xf32>
// CHECK-NEXT: rock.yield %[[SCALED]] : tensor<4x8x8xf32>
// CHECK-NEXT: }
// CHECK-NEXT: softmax(qk) * %[[V]] : tensor<4x8x16xf16>
// CHECK-NEXT: } {numHeadsKV = 1 : i32, numHeadsQ = 1 : i32, softmaxType = f32, splitKV = 1 : i32} -> tensor<4x8x16xf16>
// CHECK-NEXT: return %[[R]]
func.func @scale_columns_causal(%q: tensor<4x8x16xf16>, %k: tensor<4x16x8xf16>, %v: tensor<4x8x16xf16>) -> tensor<4x8x16xf16> attributes {rock.kernel} {
  %r = tosa.custom %q, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.25;keys=columns;causal=1;factor=none;terms=none;last_valid_key=0") : (tensor<4x8x16xf16>, tensor<4x16x8xf16>, tensor<4x8x16xf16>) -> tensor<4x8x16xf16>
  return %r : tensor<4x8x16xf16>
}

// Three terms. A term shared by the batch and one shared by the heads and
// the queries are broadcast to the scores [B, N, S, T] by a rock.transform
// and viewed as [G, S, T]; a term in the shape of the scores is read as it
// is. Each is an input of the body of its own, added in order after the
// scale, and a half-precision term widens to f32.

// CHECK-LABEL: func.func @terms(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<4x8x16xf16>, %[[K:[a-z0-9]+]]: tensor<4x8x16xf16>, %[[V:[a-z0-9]+]]: tensor<4x8x16xf16>, %[[BIAS:[a-z0-9]+]]: tensor<1x2x8x8xf16>, %[[MASK:[a-z0-9]+]]: tensor<2x1x1x8xf32>, %[[FULL:[a-z0-9]+]]: tensor<4x8x8xf32>)
// CHECK-NEXT: %[[B4:.*]] = rock.transform %[[BIAS]] by {{.*}} : tensor<1x2x8x8xf16> to tensor<2x2x8x8xf16>
// CHECK-NEXT: tosa.const_shape
// CHECK-NEXT: %[[B:.*]] = tosa.reshape %[[B4]], %{{.*}} -> tensor<4x8x8xf16>
// CHECK-NEXT: %[[M4:.*]] = rock.transform %[[MASK]] by {{.*}} : tensor<2x1x1x8xf32> to tensor<2x2x8x8xf32>
// CHECK-NEXT: tosa.const_shape
// CHECK-NEXT: %[[M:.*]] = tosa.reshape %[[M4]], %{{.*}} -> tensor<4x8x8xf32>
// CHECK-NEXT: %[[SCALE:.*]] = tosa.const values(dense<2.500000e-01> : tensor<4x8x8xf32>)
// CHECK-NEXT: %[[R:.*]] = rock.attention{
// CHECK-NEXT: qk = %[[Q]] * tr %[[K]] : tensor<4x8x16xf16>, tensor<4x8x16xf16>
// CHECK-NEXT: qk = elementwise otherIns(%[[B]], %[[M]], %[[FULL]] : tensor<4x8x8xf16>, tensor<4x8x8xf32>, tensor<4x8x8xf32>) {
// CHECK-NEXT: ^bb0(%[[QK:.*]]: tensor<4x8x8xf16>, %[[BB:.*]]: tensor<4x8x8xf16>, %[[MB:.*]]: tensor<4x8x8xf32>, %[[FB:.*]]: tensor<4x8x8xf32>):
// CHECK-NEXT: %[[WIDE:.*]] = arith.extf %[[QK]] : tensor<4x8x8xf16> to tensor<4x8x8xf32>
// CHECK-NEXT: %[[SCALED:.*]] = arith.mulf %[[WIDE]], %[[SCALE]] : tensor<4x8x8xf32>
// CHECK-NEXT: %[[BW:.*]] = arith.extf %[[BB]] : tensor<4x8x8xf16> to tensor<4x8x8xf32>
// CHECK-NEXT: %[[S1:.*]] = arith.addf %[[SCALED]], %[[BW]] : tensor<4x8x8xf32>
// CHECK-NEXT: %[[S2:.*]] = arith.addf %[[S1]], %[[MB]] : tensor<4x8x8xf32>
// CHECK-NEXT: %[[S3:.*]] = arith.addf %[[S2]], %[[FB]] : tensor<4x8x8xf32>
// CHECK-NEXT: rock.yield %[[S3]] : tensor<4x8x8xf32>
// CHECK-NEXT: }
// CHECK-NEXT: softmax(qk) * %[[V]] : tensor<4x8x16xf16>
// CHECK-NEXT: } {numHeadsKV = 1 : i32, numHeadsQ = 1 : i32, softmaxType = f32, splitKV = 1 : i32} -> tensor<4x8x16xf16>
// CHECK-NEXT: return %[[R]]
func.func @terms(%q: tensor<4x8x16xf16>, %k: tensor<4x8x16xf16>, %v: tensor<4x8x16xf16>, %bias: tensor<1x2x8x8xf16>, %mask: tensor<2x1x1x8xf32>, %full: tensor<4x8x8xf32>) -> tensor<4x8x16xf16> attributes {rock.kernel} {
  %r = tosa.custom %q, %k, %v, %bias, %mask, %full operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.25;keys=rows;causal=0;factor=none;terms=2x2x8x8,2x2x8x8,4x8x8;last_valid_key=0") : (tensor<4x8x16xf16>, tensor<4x8x16xf16>, tensor<4x8x16xf16>, tensor<1x2x8x8xf16>, tensor<2x1x1x8xf32>, tensor<4x8x8xf32>) -> tensor<4x8x16xf16>
  return %r : tensor<4x8x16xf16>
}

// A factor multiplies the scores in front of the terms, a term on a window
// view of the scores [B/W, W, N, S, T] is broadcast in that view, and the
// last input is lastValidKVIndex.

// CHECK-LABEL: func.func @factor_window_last(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<4x8x16xf32>, %[[K:[a-z0-9]+]]: tensor<4x8x16xf32>, %[[V:[a-z0-9]+]]: tensor<4x8x16xf32>, %[[FACTOR:[a-z0-9]+]]: tensor<1x2x1x1xf32>, %[[WINDOW:[a-z0-9]+]]: tensor<1x2x1x8x8xf32>, %[[LAST:[a-z0-9]+]]: tensor<4xi32>)
// CHECK-NEXT: %[[F4:.*]] = rock.transform %[[FACTOR]] by {{.*}} : tensor<1x2x1x1xf32> to tensor<2x2x8x8xf32>
// CHECK-NEXT: tosa.const_shape
// CHECK-NEXT: %[[F:.*]] = tosa.reshape %[[F4]], %{{.*}} -> tensor<4x8x8xf32>
// CHECK-NEXT: %[[W5:.*]] = rock.transform %[[WINDOW]] by {{.*}} : tensor<1x2x1x8x8xf32> to tensor<1x2x2x8x8xf32>
// CHECK-NEXT: tosa.const_shape
// CHECK-NEXT: %[[W:.*]] = tosa.reshape %[[W5]], %{{.*}} -> tensor<4x8x8xf32>
// CHECK-NEXT: %[[R:.*]] = rock.attention{
// CHECK-NEXT: qk = %[[Q]] * tr %[[K]] : tensor<4x8x16xf32>, tensor<4x8x16xf32>
// CHECK-NEXT: lastValidKVIndex = (%[[LAST]] : tensor<4xi32>)
// CHECK-NEXT: qk = elementwise otherIns(%[[F]], %[[W]] : tensor<4x8x8xf32>, tensor<4x8x8xf32>) {
// CHECK-NEXT: ^bb0(%[[QK:.*]]: tensor<4x8x8xf32>, %[[FB:.*]]: tensor<4x8x8xf32>, %[[WB:.*]]: tensor<4x8x8xf32>):
// CHECK-NEXT: %[[S1:.*]] = arith.mulf %[[QK]], %[[FB]] : tensor<4x8x8xf32>
// CHECK-NEXT: %[[S2:.*]] = arith.addf %[[S1]], %[[WB]] : tensor<4x8x8xf32>
// CHECK-NEXT: rock.yield %[[S2]] : tensor<4x8x8xf32>
// CHECK-NEXT: }
// CHECK-NEXT: softmax(qk) * %[[V]] : tensor<4x8x16xf32>
// CHECK-NEXT: } {numHeadsKV = 1 : i32, numHeadsQ = 1 : i32, softmaxType = f32, splitKV = 1 : i32} -> tensor<4x8x16xf32>
// CHECK-NEXT: return %[[R]]
func.func @factor_window_last(%q: tensor<4x8x16xf32>, %k: tensor<4x8x16xf32>, %v: tensor<4x8x16xf32>, %factor: tensor<1x2x1x1xf32>, %window: tensor<1x2x1x8x8xf32>, %last: tensor<4xi32>) -> tensor<4x8x16xf32> attributes {rock.kernel} {
  %r = tosa.custom %q, %k, %v, %factor, %window, %last operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=2x2x8x8;terms=1x2x2x8x8;last_valid_key=1") : (tensor<4x8x16xf32>, tensor<4x8x16xf32>, tensor<4x8x16xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x8x8xf32>, tensor<4xi32>) -> tensor<4x8x16xf32>
  return %r : tensor<4x8x16xf32>
}

// A scalar behind the factor is multiplied in after it, as the graph does:
// scale, factor, factor scale. Each scalar is a constant in front of the op.

// CHECK-LABEL: func.func @factor_then_scalar(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<4x8x16xf32>, %[[K:[a-z0-9]+]]: tensor<4x8x16xf32>, %[[V:[a-z0-9]+]]: tensor<4x8x16xf32>, %[[FACTOR:[a-z0-9]+]]: tensor<4x8x8xf32>)
// CHECK-NEXT: %[[SCALE:.*]] = tosa.const values(dense<5.000000e-01> : tensor<4x8x8xf32>)
// CHECK-NEXT: %[[AFTER:.*]] = tosa.const values(dense<2.000000e+00> : tensor<4x8x8xf32>)
// CHECK-NEXT: %[[R:.*]] = rock.attention{
// CHECK-NEXT: qk = %[[Q]] * tr %[[K]] : tensor<4x8x16xf32>, tensor<4x8x16xf32>
// CHECK-NEXT: qk = elementwise otherIns(%[[FACTOR]] : tensor<4x8x8xf32>) {
// CHECK-NEXT: ^bb0(%[[QK:.*]]: tensor<4x8x8xf32>, %[[FB:.*]]: tensor<4x8x8xf32>):
// CHECK-NEXT: %[[S1:.*]] = arith.mulf %[[QK]], %[[SCALE]] : tensor<4x8x8xf32>
// CHECK-NEXT: %[[S2:.*]] = arith.mulf %[[S1]], %[[FB]] : tensor<4x8x8xf32>
// CHECK-NEXT: %[[S3:.*]] = arith.mulf %[[S2]], %[[AFTER]] : tensor<4x8x8xf32>
// CHECK-NEXT: rock.yield %[[S3]] : tensor<4x8x8xf32>
// CHECK-NEXT: }
// CHECK-NEXT: softmax(qk) * %[[V]] : tensor<4x8x16xf32>
// CHECK-NEXT: } {numHeadsKV = 1 : i32, numHeadsQ = 1 : i32, softmaxType = f32, splitKV = 1 : i32} -> tensor<4x8x16xf32>
// CHECK-NEXT: return %[[R]]
func.func @factor_then_scalar(%q: tensor<4x8x16xf32>, %k: tensor<4x8x16xf32>, %v: tensor<4x8x16xf32>, %factor: tensor<4x8x8xf32>) -> tensor<4x8x16xf32> attributes {rock.kernel} {
  %r = tosa.custom %q, %k, %v, %factor operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.5;keys=rows;causal=0;factor=4x8x8*2;terms=none;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x8x16xf32>, tensor<4x8x16xf32>, tensor<4x8x8xf32>) -> tensor<4x8x16xf32>
  return %r : tensor<4x8x16xf32>
}

// A term with a fill value is byte flags, not an addend: the body compares
// them with 0 and selects between the scores and the fill value, at the place
// of the term among the others. keep takes the fill value where the flag is
// clear, drop where it is set. The zero and the fill value are constants in
// front of the op, as the scale is. The selection replaces a score that is
// infinite or NaN too, which an addition of the fill value would not.

// CHECK-LABEL: func.func @fills(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<4x8x16xf16>, %[[K:[a-z0-9]+]]: tensor<4x8x16xf16>, %[[V:[a-z0-9]+]]: tensor<4x8x16xf16>, %[[PAD:[a-z0-9]+]]: tensor<2x1x1x8xi8>, %[[BIAS:[a-z0-9]+]]: tensor<4x8x8xf32>, %[[KEEP:[a-z0-9]+]]: tensor<4x8x8xi8>)
// CHECK-NEXT: %[[P4:.*]] = rock.transform %[[PAD]] by {{.*}} : tensor<2x1x1x8xi8> to tensor<2x2x8x8xi8>
// CHECK-NEXT: tosa.const_shape
// CHECK-NEXT: %[[P:.*]] = tosa.reshape %[[P4]], %{{.*}} -> tensor<4x8x8xi8>
// CHECK-NEXT: %[[ZERO0:.*]] = tosa.const values(dense<0> : tensor<4x8x8xi8>)
// CHECK-NEXT: %[[FILL0:.*]] = tosa.const values(dense<0xFF800000> : tensor<4x8x8xf32>)
// CHECK-NEXT: %[[ZERO1:.*]] = tosa.const values(dense<0> : tensor<4x8x8xi8>)
// CHECK-NEXT: %[[FILL1:.*]] = tosa.const values(dense<-1.000000e+04> : tensor<4x8x8xf32>)
// CHECK-NEXT: %[[R:.*]] = rock.attention{
// CHECK-NEXT: qk = %[[Q]] * tr %[[K]] : tensor<4x8x16xf16>, tensor<4x8x16xf16>
// CHECK-NEXT: qk = elementwise otherIns(%[[P]], %[[BIAS]], %[[KEEP]] : tensor<4x8x8xi8>, tensor<4x8x8xf32>, tensor<4x8x8xi8>) {
// CHECK-NEXT: ^bb0(%[[QK:.*]]: tensor<4x8x8xf16>, %[[PB:.*]]: tensor<4x8x8xi8>, %[[BB:.*]]: tensor<4x8x8xf32>, %[[KB:.*]]: tensor<4x8x8xi8>):
// CHECK-NEXT: %[[WIDE:.*]] = arith.extf %[[QK]] : tensor<4x8x8xf16> to tensor<4x8x8xf32>
// CHECK-NEXT: %[[SET0:.*]] = arith.cmpi ne, %[[PB]], %[[ZERO0]] : tensor<4x8x8xi8>
// CHECK-NEXT: %[[S1:.*]] = arith.select %[[SET0]], %[[FILL0]], %[[WIDE]] : tensor<4x8x8xi1>, tensor<4x8x8xf32>
// CHECK-NEXT: %[[S2:.*]] = arith.addf %[[S1]], %[[BB]] : tensor<4x8x8xf32>
// CHECK-NEXT: %[[SET1:.*]] = arith.cmpi ne, %[[KB]], %[[ZERO1]] : tensor<4x8x8xi8>
// CHECK-NEXT: %[[S3:.*]] = arith.select %[[SET1]], %[[S2]], %[[FILL1]] : tensor<4x8x8xi1>, tensor<4x8x8xf32>
// CHECK-NEXT: rock.yield %[[S3]] : tensor<4x8x8xf32>
// CHECK-NEXT: }
// CHECK-NEXT: softmax(qk) * %[[V]] : tensor<4x8x16xf16>
// CHECK-NEXT: } {numHeadsKV = 1 : i32, numHeadsQ = 1 : i32, softmaxType = f32, splitKV = 1 : i32} -> tensor<4x8x16xf16>
// CHECK-NEXT: return %[[R]]
func.func @fills(%q: tensor<4x8x16xf16>, %k: tensor<4x8x16xf16>, %v: tensor<4x8x16xf16>, %pad: tensor<2x1x1x8xi8>, %bias: tensor<4x8x8xf32>, %keep: tensor<4x8x8xi8>) -> tensor<4x8x16xf16> attributes {rock.kernel} {
  %r = tosa.custom %q, %k, %v, %pad, %bias, %keep operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=drop:-inf:2x2x8x8,4x8x8,keep:-1e+04:4x8x8;last_valid_key=0") : (tensor<4x8x16xf16>, tensor<4x8x16xf16>, tensor<4x8x16xf16>, tensor<2x1x1x8xi8>, tensor<4x8x8xf32>, tensor<4x8x8xi8>) -> tensor<4x8x16xf16>
  return %r : tensor<4x8x16xf16>
}

// Two attention ops in a chain: the second reads the first one's result as
// its queries. The second op is read after the first is lowered, so it reads
// the first rock.attention, not the erased custom op.

// CHECK-LABEL: func.func @chained(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<4x8x16xf32>, %[[K:[a-z0-9]+]]: tensor<4x6x16xf32>, %[[V:[a-z0-9]+]]: tensor<4x6x16xf32>)
// CHECK-NEXT: %[[FIRST:.*]] = rock.attention{
// CHECK-NEXT: qk = %[[Q]] * tr %[[K]]
// CHECK: } {{.*}} -> tensor<4x8x16xf32>
// CHECK-NEXT: %[[SECOND:.*]] = rock.attention{
// CHECK-NEXT: qk = %[[FIRST]] * tr %[[K]]
// CHECK: } {{.*}} -> tensor<4x8x16xf32>
// CHECK-NEXT: return %[[SECOND]]
func.func @chained(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x16xf32>) -> tensor<4x8x16xf32> attributes {rock.kernel} {
  %a = tosa.custom %q, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x16xf32>) -> tensor<4x8x16xf32>
  %b = tosa.custom %a, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x16xf32>) -> tensor<4x8x16xf32>
  return %b : tensor<4x8x16xf32>
}

// A custom op of another domain or name is not an attention.

// CHECK-LABEL: func.func @other_custom_ops(
// CHECK: tosa.custom %{{.*}} operator_name("unsigned_cast") domain_name("rocmlir")
// CHECK: tosa.custom %{{.*}} operator_name("attention") domain_name("other")
// CHECK-NOT: rock.attention
func.func @other_custom_ops(%x: tensor<4xi8>) -> (tensor<4xi32>, tensor<4xi8>) attributes {rock.kernel} {
  %a = tosa.custom %x operator_name("unsigned_cast") domain_name("rocmlir") implementation_attrs("") : (tensor<4xi8>) -> tensor<4xi32>
  %b = tosa.custom %x operator_name("attention") domain_name("other") implementation_attrs("") : (tensor<4xi8>) -> tensor<4xi8>
  return %a, %b : tensor<4xi32>, tensor<4xi8>
}

// -----

func.func @attrs_of_another_version(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: implementation_attrs: not version v1 of the attention attributes}}
  %r = tosa.custom %q, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v2;scale=1;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

func.func @attrs_with_a_bad_field(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: implementation_attrs: field 4 is not causal=0 or causal=1}}
  %r = tosa.custom %q, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=yes;factor=none;terms=none;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

// One term in the attributes, none among the inputs.
func.func @missing_input(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: the attributes describe 4 inputs and one result}}
  %r = tosa.custom %q, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=4x8x6;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

// Keys in rows given where the attributes say columns.
func.func @keys_in_the_other_layout(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: the keys and values do not fit the queries: expected keys [G, H, T] and values [G, T, Hv]}}
  %r = tosa.custom %q, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

func.func @mixed_element_types(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf16>, %v: tensor<4x6x32xf32>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: the queries, keys and values are static rank-3 tensors of one float type of at most 32 bits}}
  %r = tosa.custom %q, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf16>, tensor<4x6x32xf32>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

func.func @wrong_result(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>) -> tensor<4x8x16xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: the result is not [G, S, Hv] of the type of the queries}}
  %r = tosa.custom %q, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>) -> tensor<4x8x16xf32>
  return %r : tensor<4x8x16xf32>
}

// -----

// A term [4, 1, 8, 6] does not broadcast to [2, 2, 8, 6].
func.func @term_that_does_not_broadcast(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>, %t: tensor<4x1x8x6xf32>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: input 3, a term, is not a float tensor of at most 32 bits that broadcasts to its shape, a view of the scores}}
  %r = tosa.custom %q, %k, %v, %t operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=2x2x8x6;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>, tensor<4x1x8x6xf32>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

// A shape [2, 4, 8, 6] holds twice the scores of four groups.
func.func @shape_that_is_no_view_of_the_scores(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>, %f: tensor<1x4x1x1xf32>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: the factor is not a float tensor of at most 32 bits that broadcasts to its shape, a view of the scores}}
  %r = tosa.custom %q, %k, %v, %f operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=2x4x8x6;terms=none;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>, tensor<1x4x1x1xf32>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

// The scores are f32, and the body only widens an input. An f64 term would
// need a narrowing cast.
func.func @term_wider_than_the_scores(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>, %t: tensor<4x8x6xf64>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: input 3, a term, is not a float tensor of at most 32 bits that broadcasts to its shape, a view of the scores}}
  %r = tosa.custom %q, %k, %v, %t operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=4x8x6;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>, tensor<4x8x6xf64>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

func.func @factor_wider_than_the_scores(%q: tensor<4x8x16xf16>, %k: tensor<4x6x16xf16>, %v: tensor<4x6x32xf16>, %f: tensor<4x8x6xf64>) -> tensor<4x8x32xf16> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: the factor is not a float tensor of at most 32 bits that broadcasts to its shape, a view of the scores}}
  %r = tosa.custom %q, %k, %v, %f operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=4x8x6;terms=none;last_valid_key=0") : (tensor<4x8x16xf16>, tensor<4x6x16xf16>, tensor<4x6x32xf16>, tensor<4x8x6xf64>) -> tensor<4x8x32xf16>
  return %r : tensor<4x8x32xf16>
}

// -----

func.func @f64_attention(%q: tensor<4x8x16xf64>, %k: tensor<4x6x16xf64>, %v: tensor<4x6x32xf64>) -> tensor<4x8x32xf64> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: the queries, keys and values are static rank-3 tensors of one float type of at most 32 bits}}
  %r = tosa.custom %q, %k, %v operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<4x8x16xf64>, tensor<4x6x16xf64>, tensor<4x6x32xf64>) -> tensor<4x8x32xf64>
  return %r : tensor<4x8x32xf64>
}

// -----

// One index for each batch entry in place of one for each group.
func.func @last_valid_key_per_batch(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>, %last: tensor<2xi32>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: the last valid key is not an i32 for each group}}
  %r = tosa.custom %q, %k, %v, %last operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=none;last_valid_key=1") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>, tensor<2xi32>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

// The flags of a term with a fill value are bytes.
func.func @flags_that_are_floats(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>, %t: tensor<4x8x6xf32>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: input 3, the flags of a term with a fill value, is not an i8 tensor that broadcasts to its shape, a view of the scores}}
  %r = tosa.custom %q, %k, %v, %t operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=keep:-inf:4x8x6;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>, tensor<4x8x6xf32>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

// A fill value is finite or -inf.
func.func @fill_that_is_positive_infinity(%q: tensor<4x8x16xf32>, %k: tensor<4x6x16xf32>, %v: tensor<4x6x32xf32>, %t: tensor<4x8x6xi8>) -> tensor<4x8x32xf32> attributes {rock.kernel} {
  // expected-error@+1 {{malformed attention op: implementation_attrs: field 6 is not terms=none or terms=<term>,...}}
  %r = tosa.custom %q, %k, %v, %t operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=keep:inf:4x8x6;last_valid_key=0") : (tensor<4x8x16xf32>, tensor<4x6x16xf32>, tensor<4x6x32xf32>, tensor<4x8x6xi8>) -> tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}
