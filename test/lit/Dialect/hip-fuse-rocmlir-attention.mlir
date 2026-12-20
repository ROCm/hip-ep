// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.multi_head_attention as an anchor of the rocMLIR fusion. An operation
// that describeRockAttention accepts is outlined into a kernel (here it
// holds the operation alone; hip-fuse-rocmlir-attention-neighbours.mlir has
// the views and pointwise ops it takes); any other operation stays in
// main_graph as it is, and so does every operation with attention=false.
// rocmlir-pipeline converts the kernel to TOSA, where the operation is one
// attention op (Conversion/hip-to-tosa/test_mha.mlir has each form). The
// second hip-mlir-opt re-verifies the outlined kernels.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-rocmlir-fusion="attention=false" %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s --check-prefix=OFF
// RUN: hip-mlir-opt --split-input-file --rocmlir-pipeline %s \
// RUN:   | FileCheck %s --check-prefix=TOSA

// Separate Q, K and V with a projection bias, key lengths under a -inf filter
// and an attention bias. The i32 lengths are a kernel argument, and the kernel
// arguments keep the operand order.

// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<2x8x32xf16>, %[[K:[a-z0-9]+]]: tensor<2x6x32xf16>, %[[V:[a-z0-9]+]]: tensor<2x6x64xf16>, %[[B:[a-z0-9]+]]: tensor<128xf16>, %[[M:[a-z0-9]+]]: tensor<2xi32>, %[[AB:[a-z0-9]+]]: tensor<1x4x8x6xf16>) -> tensor<2x8x64xf16>
// CHECK-SAME: attributes {rock.kernel}
// CHECK-NEXT: %[[CTX:.*]] = ub.poison : !hip.context
// CHECK-NEXT: %[[E:.*]] = tensor.empty() : tensor<2x8x64xf16>
// CHECK-NEXT: %[[R:.*]] = hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[V]], %[[B]], %[[M]], %[[AB]] :
// CHECK-SAME: outs(%[[E]] : tensor<2x8x64xf16>) {mask_filter_value = 0xFF800000 : f32, num_heads = 4 : i64, scale = 2.500000e-01 : f32}
// CHECK-NEXT: return %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.multi_head_attention
// CHECK: %[[D:.*]] = hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0 ins(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : tensor<2x8x32xf16>, tensor<2x6x32xf16>, tensor<2x6x64xf16>, tensor<128xf16>, tensor<2xi32>, tensor<1x4x8x6xf16>)
// CHECK: return %[[D]]

// OFF-LABEL: func.func @main_graph
// OFF-NOT: hip.rocmlir
// OFF: hip.multi_head_attention

// TOSA-LABEL: func.func @mlir_multi_head_attention_0(
// TOSA-NOT: hip.
// TOSA: tosa.custom {{.*}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.25;keys=rows;causal=0;factor=none;terms=2x4x8x6;last_valid_key=1")
// TOSA-NOT: hip.
// TOSA-LABEL: func.func @main_graph
// TOSA: hip.rocmlir
// TOSA-NOT: hip.multi_head_attention
// TOSA: return

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x6x32xf16>, %v: tensor<2x6x64xf16>,
                      %bias: tensor<128xf16>, %lengths: tensor<2xi32>,
                      %ab: tensor<1x4x8x6xf16>) -> tensor<2x8x64xf16> {
  %e = tensor.empty() : tensor<2x8x64xf16>
  %r = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v, %bias, %lengths, %ab : tensor<2x8x32xf16>,
          tensor<2x6x32xf16>, tensor<2x6x64xf16>, tensor<128xf16>,
          tensor<2xi32>, tensor<1x4x8x6xf16>)
      outs(%e : tensor<2x8x64xf16>)
      {num_heads = 4 : i64, scale = 0.25 : f32,
       mask_filter_value = 0xFF800000 : f32} : tensor<2x8x64xf16>
  return %r : tensor<2x8x64xf16>
}

// -----

// Packed QKV, f32, unidirectional.

// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<2x8x4x3x8xf32>) -> tensor<2x8x32xf32>
// CHECK: hip.multi_head_attention(%{{.*}}) ins(%[[Q]] : tensor<2x8x4x3x8xf32>)
// CHECK-SAME: unidirectional = 1 : i64
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %qkv: tensor<2x8x4x3x8xf32>)
    -> tensor<2x8x32xf32> {
  %e = tensor.empty() : tensor<2x8x32xf32>
  %r = hip.multi_head_attention(%ctx) ins(%qkv : tensor<2x8x4x3x8xf32>)
      outs(%e : tensor<2x8x32xf32>)
      {num_heads = 4 : i64, unidirectional = 1 : i64} : tensor<2x8x32xf32>
  return %r : tensor<2x8x32xf32>
}

// -----

// Packed KV, bf16, one mask flag per key.

// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-SAME: tensor<2x8x32xbf16>, %{{.*}}: tensor<2x6x4x2x8xbf16>, %{{.*}}: tensor<2x6xi32>) -> tensor<2x8x32xbf16>
// CHECK: hip.multi_head_attention
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xbf16>,
                      %kv: tensor<2x6x4x2x8xbf16>, %mask: tensor<2x6xi32>)
    -> tensor<2x8x32xbf16> {
  %e = tensor.empty() : tensor<2x8x32xbf16>
  %r = "hip.multi_head_attention"(%ctx, %q, %kv, %mask, %e) {
      operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 4 : i64}
      : (!hip.context, tensor<2x8x32xbf16>, tensor<2x6x4x2x8xbf16>,
         tensor<2x6xi32>, tensor<2x8x32xbf16>) -> tensor<2x8x32xbf16>
  return %r : tensor<2x8x32xbf16>
}

// -----

// K and V split into heads, one mask flag per query and key.

// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-SAME: tensor<2x8x32xf16>, %{{.*}}: tensor<2x4x6x8xf16>, %{{.*}}: tensor<2x4x6x8xf16>, %{{.*}}: tensor<2x8x6xi32>) -> tensor<2x8x32xf16>
// CHECK: hip.multi_head_attention
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x4x6x8xf16>, %v: tensor<2x4x6x8xf16>,
                      %mask: tensor<2x8x6xi32>) -> tensor<2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %mask, %e) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 4 : i64}
      : (!hip.context, tensor<2x8x32xf16>, tensor<2x4x6x8xf16>,
         tensor<2x4x6x8xf16>, tensor<2x8x6xi32>, tensor<2x8x32xf16>)
      -> tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}

// -----

// One value as Q, K and V is one kernel argument.

// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
// CHECK: hip.multi_head_attention(%{{.*}}) ins(%[[X]], %[[X]], %[[X]] :
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0 ins(%{{.*}} : tensor<2x8x32xf16>)

func.func @main_graph(%ctx: !hip.context, %x: tensor<2x8x32xf16>)
    -> tensor<2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.multi_head_attention(%ctx)
      ins(%x, %x, %x : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
          tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}

// -----

// A dynamic shape keeps the operation in main_graph.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: hip.multi_head_attention

func.func @main_graph(%ctx: !hip.context, %q: tensor<?x8x32xf16>,
                      %k: tensor<?x6x32xf16>, %v: tensor<?x6x32xf16>,
                      %o: tensor<?x8x32xf16>) -> tensor<?x8x32xf16> {
  %r = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<?x8x32xf16>, tensor<?x6x32xf16>,
          tensor<?x6x32xf16>)
      outs(%o : tensor<?x8x32xf16>) {num_heads = 4 : i64} : tensor<?x8x32xf16>
  return %r : tensor<?x8x32xf16>
}

// -----

// A key/value cache keeps the operation in main_graph.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: hip.multi_head_attention

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>,
                      %pk: tensor<2x4x3x8xf16>, %pv: tensor<2x4x3x8xf16>)
    -> tensor<2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %pk, %pv, %e) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 4 : i64}
      : (!hip.context, tensor<2x8x32xf16>, tensor<2x8x32xf16>,
         tensor<2x8x32xf16>, tensor<2x4x3x8xf16>, tensor<2x4x3x8xf16>,
         tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}

// -----

// The qk result keeps the operation in main_graph.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: hip.multi_head_attention

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x6x32xf16>, %v: tensor<2x6x32xf16>)
    -> (tensor<2x8x32xf16>, tensor<2x4x8x6xf16>) {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %eqk = tensor.empty() : tensor<2x4x8x6xf16>
  %r, %qk = "hip.multi_head_attention"(%ctx, %q, %k, %v, %e, %eqk) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1>,
      num_heads = 4 : i64}
      : (!hip.context, tensor<2x8x32xf16>, tensor<2x6x32xf16>,
         tensor<2x6x32xf16>, tensor<2x8x32xf16>, tensor<2x4x8x6xf16>)
      -> (tensor<2x8x32xf16>, tensor<2x4x8x6xf16>)
  return %r, %qk : tensor<2x8x32xf16>, tensor<2x4x8x6xf16>
}

// -----

// The present results keep the operation in main_graph.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: hip.multi_head_attention

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x6x32xf16>, %v: tensor<2x6x32xf16>)
    -> (tensor<2x8x32xf16>, tensor<2x4x6x8xf16>, tensor<2x4x6x8xf16>) {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %ek = tensor.empty() : tensor<2x4x6x8xf16>
  %ev = tensor.empty() : tensor<2x4x6x8xf16>
  %r, %pk, %pv = "hip.multi_head_attention"(%ctx, %q, %k, %v, %e, %ek, %ev) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0>,
      num_heads = 4 : i64}
      : (!hip.context, tensor<2x8x32xf16>, tensor<2x6x32xf16>,
         tensor<2x6x32xf16>, tensor<2x8x32xf16>, tensor<2x4x6x8xf16>,
         tensor<2x4x6x8xf16>)
      -> (tensor<2x8x32xf16>, tensor<2x4x6x8xf16>, tensor<2x4x6x8xf16>)
  return %r, %pk, %pv
      : tensor<2x8x32xf16>, tensor<2x4x6x8xf16>, tensor<2x4x6x8xf16>
}

// -----

// An id mask keeps the operation in main_graph.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: hip.multi_head_attention

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x6x32xf16>, %v: tensor<2x6x32xf16>,
                      %rid: tensor<8xi64>, %cid: tensor<6xi64>)
    -> tensor<2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x6x32xf16>,
          tensor<2x6x32xf16>)
      ids(%rid, %cid : tensor<8xi64>, tensor<6xi64>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}

// -----

// A unidirectional mask over more keys than queries keeps the operation in
// main_graph: the operation leaves its last query unmasked.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: hip.multi_head_attention

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x6x32xf16>,
                      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>)
    -> tensor<2x6x32xf16> {
  %e = tensor.empty() : tensor<2x6x32xf16>
  %r = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x6x32xf16>, tensor<2x8x32xf16>,
          tensor<2x8x32xf16>)
      outs(%e : tensor<2x6x32xf16>)
      {num_heads = 4 : i64, unidirectional = 1 : i64} : tensor<2x6x32xf16>
  return %r : tensor<2x6x32xf16>
}

// -----

// A result buffer that is not a tensor.empty keeps the operation in
// main_graph: the kernel could not own it.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: hip.multi_head_attention

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
                      %k: tensor<2x6x32xf16>, %v: tensor<2x6x32xf16>,
                      %o: tensor<2x8x32xf16>) -> tensor<2x8x32xf16> {
  %r = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x6x32xf16>,
          tensor<2x6x32xf16>)
      outs(%o : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}
