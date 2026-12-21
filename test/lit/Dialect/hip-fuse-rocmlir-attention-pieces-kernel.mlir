// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// An attention that arrives as separate ops, through the whole rocMLIR
// fusion: hip-fuse-rocmlir-attention wraps the ops in one
// hip.rocmlir_attention and the anchor fusion outlines it like a
// hip.multi_head_attention, with the views and pointwise ops around it. No
// hip.rocmlir_attention is ever left in main_graph: with attention=false the
// pass does not run (OFF), and a region that is no anchor goes back to its
// ops before the planning, so its products are matmul anchors again
// (DECLINED). hip-inline-rocmlir-attention undoes the wrapping (ROUND).
// The second hip-mlir-opt re-verifies the outlined kernels.
// hip-fuse-rocmlir-attention-pieces.mlir has the recognition rules.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-rocmlir-fusion="attention=false" %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s --check-prefix=OFF
// RUN: hip-mlir-opt --split-input-file --hip-fuse-rocmlir-attention \
// RUN:   --hip-fuse-rocmlir-anchor="attention=false" %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s --check-prefix=DECLINED
// RUN: hip-mlir-opt --split-input-file --hip-fuse-rocmlir-attention \
// RUN:   --hip-inline-rocmlir-attention %s \
// RUN:   | FileCheck %s --check-prefix=ROUND
// RUN: hip-mlir-opt --split-input-file --rocmlir-pipeline %s \
// RUN:   | FileCheck %s --check-prefix=TOSA

// A scale, a position bias and a mask. The kernel holds the region with the
// ops unchanged and the scale constant; its arguments are the inputs of the
// region in their order.

// CHECK-LABEL: func.func @mlir_attention_0(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<2x4x16x8xf16>, %[[K:[a-z0-9]+]]: tensor<2x4x8x16xf16>, %[[BIAS:[a-z0-9]+]]: tensor<1x4x16x16xf16>, %[[MASK:[a-z0-9]+]]: tensor<2x1x1x16xf16>, %[[V:[a-z0-9]+]]: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16>
// CHECK-SAME: attributes {rock.kernel}
// CHECK-NEXT: %[[CTX:.*]] = ub.poison : !hip.context
// CHECK-NEXT: %[[R:.*]] = hip.rocmlir_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[BIAS]], %[[MASK]], %[[V]] :
// CHECK: hip.matmul
// CHECK: hip.constant {value = dense<3.535160e-01> : tensor<f16>}
// CHECK: hip.mul
// CHECK: hip.add
// CHECK: hip.add
// CHECK: hip.miopen.softmax
// CHECK: hip.matmul
// CHECK: hip.yield
// CHECK: return %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.{{matmul|mul|add|miopen|rocmlir_attention|constant}}
// CHECK: %[[D:.*]] = hip.rocmlir(%{{.*}}) @mlir_attention_0 ins(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<1x4x16x16xf16>, tensor<2x1x1x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.{{matmul|mul|add|miopen|rocmlir_attention}}
// CHECK: return %[[D]]

// Without the pass: two matmul kernels, the first with the scale and the
// additions, and the softmax between them in main_graph.

// OFF-LABEL: func.func @main_graph
// OFF-NOT: hip.rocmlir_attention
// OFF: hip.rocmlir(%{{.*}}) @mlir_matmul_mul_add_add_
// OFF-NEXT: tensor.empty
// OFF-NEXT: hip.miopen.softmax
// OFF: hip.rocmlir(%{{.*}}) @mlir_matmul_
// OFF-NOT: hip.rocmlir_attention

// DECLINED-LABEL: func.func @main_graph
// DECLINED-NOT: hip.rocmlir_attention
// DECLINED: hip.rocmlir(%{{.*}}) @mlir_matmul_
// DECLINED: hip.miopen.softmax
// DECLINED: hip.rocmlir(%{{.*}}) @mlir_matmul_
// DECLINED-NOT: hip.rocmlir_attention

// ROUND-LABEL: func.func @main_graph
// ROUND-NOT: hip.rocmlir_attention
// ROUND: %[[S:.*]] = hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
// ROUND: %[[C:.*]] = hip.constant {value = dense<3.535160e-01> : tensor<f16>}
// ROUND: %[[M:.*]] = hip.mul(%{{.*}}) ins(%[[S]], %[[C]] :
// ROUND: %[[A:.*]] = hip.add(%{{.*}}) ins(%[[M]], %{{.*}} : tensor<2x4x16x16xf16>, tensor<1x4x16x16xf16>)
// ROUND: %[[B:.*]] = hip.add(%{{.*}}) ins(%[[A]], %{{.*}} : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
// ROUND: %[[P:.*]] = hip.miopen.softmax(%{{.*}}) ins(%[[B]] :
// ROUND: %[[Y:.*]] = hip.matmul(%{{.*}}) ins(%[[P]], %{{.*}} : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
// ROUND-NOT: hip.rocmlir_attention
// ROUND: return %[[Y]]

// rocmlir-pipeline converts the kernel to TOSA, where the region is one
// attention op (Conversion/hip-to-tosa/test_attention_pieces.mlir has each
// form).

// TOSA-LABEL: func.func @mlir_attention_0(
// TOSA-NOT: hip.
// TOSA: tosa.custom {{.*}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35351562;keys=columns;causal=0;factor=none;terms=2x4x16x16,2x4x16x16;last_valid_key=0")
// TOSA-NOT: hip.
// TOSA-LABEL: func.func @main_graph
// TOSA-NOT: hip.matmul
// TOSA: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %bias: tensor<1x4x16x16xf16>, %mask: tensor<2x1x1x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %a7 = hip.add(%ctx) ins(%m5, %bias : tensor<2x4x16x16xf16>, tensor<1x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %a9 = hip.add(%ctx) ins(%a7, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x16xf16>
  %p11 = hip.miopen.softmax(%ctx) ins(%a9 : tensor<2x4x16x16xf16>)
      outs(%e10 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e12 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm13 = hip.matmul(%ctx) ins(%p11, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e12 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm13 : tensor<2x4x16x8xf16>
}

// -----

// A projection in front of Q, the views that split the heads on Q, K and V,
// the views back and a residual add. The attention kernel reads the views
// of its inputs and takes the views and the add after it, by the planning
// of every anchor; the projection is a kernel of its own.

// CHECK-LABEL: func.func @mlir_matmul_1(
// CHECK: hip.matmul
// CHECK-LABEL: func.func @mlir_transpose_transpose_transpose_attention_transpose_add_0(
// CHECK: tensor.expand_shape
// CHECK: %[[Q:.*]] = hip.transpose
// CHECK: %[[K:.*]] = hip.transpose
// CHECK: %[[V:.*]] = hip.transpose
// CHECK: %[[A:.*]] = hip.rocmlir_attention(%{{.*}}) ins(%[[Q]], %[[K]], %{{.*}}, %[[V]] :
// CHECK: hip.yield
// CHECK: %[[T:.*]] = hip.transpose(%{{.*}}) ins(%[[A]] :
// CHECK: %[[C:.*]] = tensor.collapse_shape %[[T]]
// CHECK: %[[R:.*]] = hip.add(%{{.*}}) ins(%[[C]], %{{.*}} :
// CHECK: return %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.{{matmul|transpose|add|mul|miopen|rocmlir_attention}}
// CHECK: %[[P:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_1
// CHECK: hip.rocmlir(%{{.*}}) @mlir_transpose_transpose_transpose_attention_transpose_add_0 ins(%[[P]],
// CHECK-NOT: hip.{{matmul|transpose|add|mul|miopen|rocmlir_attention}}
// CHECK: return

// OFF-LABEL: func.func @main_graph
// OFF-NOT: hip.rocmlir_attention
// OFF: hip.miopen.softmax
// OFF-NOT: hip.rocmlir_attention
// DECLINED-LABEL: func.func @main_graph
// DECLINED: hip.miopen.softmax
// ROUND-LABEL: func.func @main_graph
// ROUND-NOT: hip.rocmlir_attention
// ROUND: hip.miopen.softmax
// ROUND-NOT: hip.rocmlir_attention
func.func @main_graph(%ctx: !hip.context, %x: tensor<2x16x32xf16>, %w: tensor<32x32xf16>, %k0: tensor<2x16x4x8xf16>, %v0: tensor<2x16x4x8xf16>, %res: tensor<2x16x32xf16>, %mask: tensor<2x1x1x16xf16>)
    -> tensor<2x16x32xf16> {
  %e1 = tensor.empty() : tensor<2x16x32xf16>
  %mm2 = hip.matmul(%ctx) ins(%x, %w : tensor<2x16x32xf16>, tensor<32x32xf16>)
      outs(%e1 : tensor<2x16x32xf16>) : tensor<2x16x32xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %rs4 = tensor.expand_shape %mm2 [[0], [1], [2, 3]] output_shape [2, 16, 4, 8]
      : tensor<2x16x32xf16> into tensor<2x16x4x8xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %tr6 = hip.transpose(%ctx) ins(%rs4 : tensor<2x16x4x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x4x16x8xf16>
  %e7 = tensor.empty() : tensor<2x4x8x16xf16>
  %tr8 = hip.transpose(%ctx) ins(%k0 : tensor<2x16x4x8xf16>)
      outs(%e7 : tensor<2x4x8x16xf16>) {perm = [0, 2, 3, 1]} : tensor<2x4x8x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %tr10 = hip.transpose(%ctx) ins(%v0 : tensor<2x16x4x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x4x16x8xf16>
  %e11 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm12 = hip.matmul(%ctx) ins(%tr6, %tr8 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e11 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e13 = tensor.empty() : tensor<2x4x16x16xf16>
  %m14 = hip.mul(%ctx) ins(%mm12, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e13 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e15 = tensor.empty() : tensor<2x4x16x16xf16>
  %a16 = hip.add(%ctx) ins(%m14, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e15 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e17 = tensor.empty() : tensor<2x4x16x16xf16>
  %p18 = hip.miopen.softmax(%ctx) ins(%a16 : tensor<2x4x16x16xf16>)
      outs(%e17 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e19 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm20 = hip.matmul(%ctx) ins(%p18, %tr10 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e19 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  %e21 = tensor.empty() : tensor<2x16x4x8xf16>
  %tr22 = hip.transpose(%ctx) ins(%mm20 : tensor<2x4x16x8xf16>)
      outs(%e21 : tensor<2x16x4x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x16x4x8xf16>
  %rs23 = tensor.collapse_shape %tr22 [[0], [1], [2, 3]]
      : tensor<2x16x4x8xf16> into tensor<2x16x32xf16>
  %e24 = tensor.empty() : tensor<2x16x32xf16>
  %a25 = hip.add(%ctx) ins(%rs23, %res : tensor<2x16x32xf16>, tensor<2x16x32xf16>)
      outs(%e24 : tensor<2x16x32xf16>) -> tensor<2x16x32xf16>
  return %a25 : tensor<2x16x32xf16>
}

// -----

// The scale on the projected Q, in front of the views that split the heads.
// It is not next to the product, so it is not part of the region: it runs in
// the epilogue of the projection, as it does in front of a matmul anchor, and
// the attention has no scale of its own.

// CHECK-LABEL: func.func @mlir_matmul_mul_transpose_1(
// CHECK: hip.matmul
// CHECK: hip.mul
// CHECK: hip.transpose
// CHECK-LABEL: func.func @mlir_transpose_transpose_attention_transpose_add_0(
// CHECK: hip.rocmlir_attention
// CHECK-NOT: hip.mul
// CHECK: hip.yield
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.{{matmul|mul|miopen|rocmlir_attention}}
// CHECK: return
// OFF-LABEL: func.func @main_graph
// DECLINED-LABEL: func.func @main_graph
// ROUND-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %x: tensor<2x16x32xf16>, %w: tensor<32x32xf16>, %k0: tensor<2x16x4x8xf16>, %v0: tensor<2x16x4x8xf16>, %res: tensor<2x16x32xf16>, %mask: tensor<2x1x1x16xf16>)
    -> tensor<2x16x32xf16> {
  %e1 = tensor.empty() : tensor<2x16x32xf16>
  %mm2 = hip.matmul(%ctx) ins(%x, %w : tensor<2x16x32xf16>, tensor<32x32xf16>)
      outs(%e1 : tensor<2x16x32xf16>) : tensor<2x16x32xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x16x32xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x16x32xf16>, tensor<f16>)
      outs(%e4 : tensor<2x16x32xf16>) -> tensor<2x16x32xf16>
  %rs6 = tensor.expand_shape %m5 [[0], [1], [2, 3]] output_shape [2, 16, 4, 8]
      : tensor<2x16x32xf16> into tensor<2x16x4x8xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %tr8 = hip.transpose(%ctx) ins(%rs6 : tensor<2x16x4x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x4x16x8xf16>
  %e9 = tensor.empty() : tensor<2x4x8x16xf16>
  %tr10 = hip.transpose(%ctx) ins(%k0 : tensor<2x16x4x8xf16>)
      outs(%e9 : tensor<2x4x8x16xf16>) {perm = [0, 2, 3, 1]} : tensor<2x4x8x16xf16>
  %e11 = tensor.empty() : tensor<2x4x16x8xf16>
  %tr12 = hip.transpose(%ctx) ins(%v0 : tensor<2x16x4x8xf16>)
      outs(%e11 : tensor<2x4x16x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x4x16x8xf16>
  %e13 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm14 = hip.matmul(%ctx) ins(%tr8, %tr10 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e13 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e15 = tensor.empty() : tensor<2x4x16x16xf16>
  %a16 = hip.add(%ctx) ins(%mm14, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e15 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e17 = tensor.empty() : tensor<2x4x16x16xf16>
  %p18 = hip.miopen.softmax(%ctx) ins(%a16 : tensor<2x4x16x16xf16>)
      outs(%e17 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e19 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm20 = hip.matmul(%ctx) ins(%p18, %tr12 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e19 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  %e21 = tensor.empty() : tensor<2x16x4x8xf16>
  %tr22 = hip.transpose(%ctx) ins(%mm20 : tensor<2x4x16x8xf16>)
      outs(%e21 : tensor<2x16x4x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x16x4x8xf16>
  %rs23 = tensor.collapse_shape %tr22 [[0], [1], [2, 3]]
      : tensor<2x16x4x8xf16> into tensor<2x16x32xf16>
  %e24 = tensor.empty() : tensor<2x16x32xf16>
  %a25 = hip.add(%ctx) ins(%rs23, %res : tensor<2x16x32xf16>, tensor<2x16x32xf16>)
      outs(%e24 : tensor<2x16x32xf16>) -> tensor<2x16x32xf16>
  return %a25 : tensor<2x16x32xf16>
}

// -----

// Key padding flags: the byte mask of the hip.where is a kernel argument,
// which the kernel reads as signless i8, like a hip.where in any kernel.

// CHECK-LABEL: func.func @mlir_attention_0(
// CHECK-SAME: %[[PAD:[a-z0-9]+]]: tensor<2x1x1x16xi8>
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[PAD]], %{{.*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xi8>, tensor<2x4x16x8xf16>)
// CHECK: hip.where(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<2x1x1x16xi8>,
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.where
// CHECK: hip.rocmlir(%{{.*}}) @mlir_attention_0 ins(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xui8>, tensor<2x4x16x8xf16>)
// CHECK: return
// OFF-LABEL: func.func @main_graph
// DECLINED-LABEL: func.func @main_graph
// ROUND-LABEL: func.func @main_graph
// ROUND: hip.where(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<2x1x1x16xui8>,
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// Two attentions in a row with the same ops: two dispatches of one kernel.

// CHECK-LABEL: func.func @mlir_attention_1(
// CHECK-NOT: func.func @mlir_attention_
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_attention_1
// CHECK: hip.rocmlir(%{{.*}}) @mlir_attention_1 ins(%[[A]],
// CHECK: return
// OFF-LABEL: func.func @main_graph
// DECLINED-LABEL: func.func @main_graph
// ROUND-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %k2: tensor<2x4x8x16xf16>, %v2: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm8 = hip.matmul(%ctx) ins(%mm6, %k2 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x16xf16>
  %p10 = hip.miopen.softmax(%ctx) ins(%mm8 : tensor<2x4x16x16xf16>)
      outs(%e9 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e11 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm12 = hip.matmul(%ctx) ins(%p10, %v2 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e11 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm12 : tensor<2x4x16x8xf16>
}
// -----

// A causal mask constant that another op also reads: the region holds a copy
// of it, the kernel has no argument for it, and the original stays for its
// other reader. Put back, the copy is the original again.

// CHECK-LABEL: func.func @mlir_attention_0(%{{[a-z0-9]+}}: tensor<1x1x4x8xf16>, %{{[a-z0-9]+}}: tensor<1x1x8x4xf16>, %{{[a-z0-9]+}}: tensor<1x1x4x8xf16>) -> tensor<1x1x4x8xf16>
// CHECK: hip.rocmlir_attention
// CHECK: hip.constant {value = dense<{{\[\[\[\[}}0.000000e+00, -1.000000e+04,
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[C:.*]] = hip.constant
// CHECK: %[[D:.*]] = hip.rocmlir(%{{.*}}) @mlir_attention_0
// CHECK: return %[[D]], %[[C]]
// OFF-LABEL: func.func @main_graph
// DECLINED-LABEL: func.func @main_graph
// ROUND-LABEL: func.func @main_graph
// ROUND: %[[C:.*]] = hip.constant
// ROUND-NOT: hip.constant
// ROUND: hip.add(%{{.*}}) ins(%{{.*}}, %[[C]] :
// ROUND: return %{{.*}}, %[[C]]
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x4x8xf16>,
                      %k: tensor<1x1x8x4xf16>, %v: tensor<1x1x4x8xf16>)
    -> (tensor<1x1x4x8xf16>, tensor<1x1x4x4xf16>) {
  %causal = hip.constant {value = dense<[[[[0.0, -1.0e4, -1.0e4, -1.0e4],
                                           [0.0, 0.0, -1.0e4, -1.0e4],
                                           [0.0, 0.0, 0.0, -1.0e4],
                                           [0.0, 0.0, 0.0, 0.0]]]]> : tensor<1x1x4x4xf16>} : tensor<1x1x4x4xf16>
  %e0 = tensor.empty() : tensor<1x1x4x4xf16>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<1x1x4x8xf16>, tensor<1x1x8x4xf16>)
      outs(%e0 : tensor<1x1x4x4xf16>) : tensor<1x1x4x4xf16>
  %e1 = tensor.empty() : tensor<1x1x4x4xf16>
  %l = hip.add(%ctx) ins(%s, %causal : tensor<1x1x4x4xf16>, tensor<1x1x4x4xf16>)
      outs(%e1 : tensor<1x1x4x4xf16>) -> tensor<1x1x4x4xf16>
  %e2 = tensor.empty() : tensor<1x1x4x4xf16>
  %p = hip.miopen.softmax(%ctx) ins(%l : tensor<1x1x4x4xf16>)
      outs(%e2 : tensor<1x1x4x4xf16>) -> tensor<1x1x4x4xf16>
  %e3 = tensor.empty() : tensor<1x1x4x8xf16>
  %y = hip.matmul(%ctx) ins(%p, %v : tensor<1x1x4x4xf16>, tensor<1x1x4x8xf16>)
      outs(%e3 : tensor<1x1x4x8xf16>) : tensor<1x1x4x8xf16>
  return %y, %causal : tensor<1x1x4x8xf16>, tensor<1x1x4x4xf16>
}

// -----

// Key flags behind a reshape of a [B, T] bool mask. The reshape is a view of
// the kernel, so the kernel argument is its source and stays ui8 in the
// outline. convert-hip-to-tosa relabels the kernel to signless: the
// attention op only compares its flags with zero, so it does not depend on
// their signedness, and rocMLIR gets i8 flags.

// CHECK-LABEL: func.func @mlir_attention_{{[0-9]+}}(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<2x16xui8>,
// CHECK: %[[PAD:.*]] = tensor.expand_shape %arg2
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[PAD]], %{{.*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xui8>, tensor<2x4x16x8xf16>)
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.where
// CHECK: return
// OFF-LABEL: func.func @main_graph
// DECLINED-LABEL: func.func @main_graph
// ROUND-LABEL: func.func @main_graph
// TOSA-LABEL: func.func @mlir_attention_{{[0-9]+}}(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<2x16xi8>,
// TOSA: %[[PAD:.*]] = tosa.reshape %arg2, %{{.*}} -> tensor<2x1x1x16xi8>
// TOSA: tosa.custom %{{.*}}, %{{.*}}, %{{.*}}, %[[PAD]] operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=none;terms=drop:-inf:2x4x16x16;last_valid_key=0")
// TOSA-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %mask: tensor<2x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %pad = tensor.expand_shape %mask [[0], [1, 2, 3]] output_shape [2, 1, 1, 16]
      : tensor<2x16xui8> into tensor<2x1x1x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}
