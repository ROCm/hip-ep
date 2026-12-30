// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// The default ONNX-to-HIP pipeline runs hip-merge-sibling-matmuls with
// require-kernel-readers=false and decode-gemv-only after hip-fusion-transform:
// single-row and dynamic-M fp16 hip.matmul projections with exclusive constant
// weights and GEMV-eligible shapes merge whatever reads them, while static
// multi-row graphs, shared weights, non-GEMV shapes, and other op kinds stay
// separate.
// ============================================================================

// RUN: hip-mlir-opt %s --hip-merge-sibling-matmuls="require-kernel-readers=false decode-gemv-only=true" | FileCheck %s
// RUN: hip-mlir-opt %s --hip-fusion-transform --hip-merge-sibling-matmuls="require-kernel-readers=false decode-gemv-only=true" | FileCheck %s --check-prefix=FUSED

module {
  // Two single-row fp16 projections read by a hip.add (not an anchor) merge.
  // CHECK-LABEL: func.func @merge_non_anchor_reader
  // CHECK:         hip.matmul(%arg0) ins(%arg1, %{{.*}} : tensor<1x1x4xf16>, tensor<4x16xf16>)
  // CHECK-NOT:     hip.matmul
  // CHECK-COUNT-2: tensor.extract_slice
  // CHECK:         hip.add
  func.func @merge_non_anchor_reader(%ctx: !hip.context, %x: tensor<1x1x4xf16>)
      -> tensor<1x1x8xf16> {
    %wa = hip.constant {value = dense<1.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %wb = hip.constant {value = dense<2.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %ea = tensor.empty() : tensor<1x1x8xf16>
    %eb = tensor.empty() : tensor<1x1x8xf16>
    %eo = tensor.empty() : tensor<1x1x8xf16>
    %a = hip.matmul(%ctx) ins(%x, %wa : tensor<1x1x4xf16>, tensor<4x8xf16>) outs(%ea : tensor<1x1x8xf16>) : tensor<1x1x8xf16>
    %b = hip.matmul(%ctx) ins(%x, %wb : tensor<1x1x4xf16>, tensor<4x8xf16>) outs(%eb : tensor<1x1x8xf16>) : tensor<1x1x8xf16>
    %s = hip.add(%ctx) ins(%a, %b : tensor<1x1x8xf16>, tensor<1x1x8xf16>) outs(%eo : tensor<1x1x8xf16>) -> tensor<1x1x8xf16>
    return %s : tensor<1x1x8xf16>
  }

  // The SiLU-gated pair: hip-fusion-transform folds the activation chain into
  // hip.swiglu first, and hip-merge-sibling-matmuls then merges the two
  // projections into one wide matmul feeding hip.swiglu via slices.
  // CHECK-LABEL: func.func @gate_up
  // CHECK:         hip.matmul(%arg0) ins(%arg1, %{{.*}} : tensor<?x?x4xf16>, tensor<4x16xf16>)
  // CHECK-NOT:     hip.matmul
  // FUSED-LABEL: func.func @gate_up
  // FUSED:         %[[M:.*]] = hip.matmul
  // FUSED-NOT:     hip.matmul
  // FUSED:         %[[GATE:.*]] = tensor.extract_slice %[[M]][0, 0, 0]
  // FUSED:         %[[UP:.*]] = tensor.extract_slice %[[M]][0, 0, 8]
  // FUSED-NOT:     hip.sigmoid
  // FUSED:         hip.swiglu(%arg0) ins(%[[GATE]], %[[UP]] : tensor<?x?x8xf16>, tensor<?x?x8xf16>)
  func.func @gate_up(%ctx: !hip.context, %x: tensor<?x?x4xf16>)
      -> tensor<?x?x8xf16> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %d0 = tensor.dim %x, %c0 : tensor<?x?x4xf16>
    %d1 = tensor.dim %x, %c1 : tensor<?x?x4xf16>
    %wg = hip.constant {value = dense<1.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %wu = hip.constant {value = dense<2.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %e = tensor.empty(%d0, %d1) : tensor<?x?x8xf16>
    %gate = hip.matmul(%ctx) ins(%x, %wg : tensor<?x?x4xf16>, tensor<4x8xf16>) outs(%e : tensor<?x?x8xf16>) : tensor<?x?x8xf16>
    %sig = hip.sigmoid(%ctx) ins(%gate : tensor<?x?x8xf16>) outs(%e : tensor<?x?x8xf16>) : tensor<?x?x8xf16>
    %act = hip.mul(%ctx) ins(%gate, %sig : tensor<?x?x8xf16>, tensor<?x?x8xf16>) outs(%e : tensor<?x?x8xf16>) -> tensor<?x?x8xf16>
    %up = hip.matmul(%ctx) ins(%x, %wu : tensor<?x?x4xf16>, tensor<4x8xf16>) outs(%e : tensor<?x?x8xf16>) : tensor<?x?x8xf16>
    %y = hip.mul(%ctx) ins(%act, %up : tensor<?x?x8xf16>, tensor<?x?x8xf16>) outs(%e : tensor<?x?x8xf16>) -> tensor<?x?x8xf16>
    return %y : tensor<?x?x8xf16>
  }

  // Static M > 1 never hits the single-row GEMV and would only add strided
  // copies, so decode-gemv-only leaves it untouched.
  // CHECK-LABEL: func.func @keep_static_multi_row
  // CHECK-COUNT-2: hip.matmul
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_static_multi_row(%ctx: !hip.context, %x: tensor<1x4x4xf16>)
      -> (tensor<1x4x8xf16>, tensor<1x4x8xf16>) {
    %wa = hip.constant {value = dense<1.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %wb = hip.constant {value = dense<2.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %ea = tensor.empty() : tensor<1x4x8xf16>
    %eb = tensor.empty() : tensor<1x4x8xf16>
    %a = hip.matmul(%ctx) ins(%x, %wa : tensor<1x4x4xf16>, tensor<4x8xf16>) outs(%ea : tensor<1x4x8xf16>) : tensor<1x4x8xf16>
    %b = hip.matmul(%ctx) ins(%x, %wb : tensor<1x4x4xf16>, tensor<4x8xf16>) outs(%eb : tensor<1x4x8xf16>) : tensor<1x4x8xf16>
    return %a, %b : tensor<1x4x8xf16>, tensor<1x4x8xf16>
  }

  // A static batch > 1 with a dynamic sequence also guarantees M > 1.
  // CHECK-LABEL: func.func @keep_fixed_batch_gt_one
  // CHECK-COUNT-2: hip.matmul
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_fixed_batch_gt_one(%ctx: !hip.context, %x: tensor<2x?x4xf16>)
      -> (tensor<2x?x8xf16>, tensor<2x?x8xf16>) {
    %c1 = arith.constant 1 : index
    %d1 = tensor.dim %x, %c1 : tensor<2x?x4xf16>
    %wa = hip.constant {value = dense<1.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %wb = hip.constant {value = dense<2.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %ea = tensor.empty(%d1) : tensor<2x?x8xf16>
    %eb = tensor.empty(%d1) : tensor<2x?x8xf16>
    %a = hip.matmul(%ctx) ins(%x, %wa : tensor<2x?x4xf16>, tensor<4x8xf16>) outs(%ea : tensor<2x?x8xf16>) : tensor<2x?x8xf16>
    %b = hip.matmul(%ctx) ins(%x, %wb : tensor<2x?x4xf16>, tensor<4x8xf16>) outs(%eb : tensor<2x?x8xf16>) : tensor<2x?x8xf16>
    return %a, %b : tensor<2x?x8xf16>, tensor<2x?x8xf16>
  }

  // A weight constant with another reader is not duplicated into a merged one.
  // CHECK-LABEL: func.func @keep_shared_weight
  // CHECK-COUNT-2: hip.matmul
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_shared_weight(%ctx: !hip.context, %x: tensor<1x1x4xf16>)
      -> (tensor<1x1x8xf16>, tensor<1x1x8xf16>, tensor<4x8xf16>) {
    %wa = hip.constant {value = dense<1.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %wb = hip.constant {value = dense<2.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %ea = tensor.empty() : tensor<1x1x8xf16>
    %eb = tensor.empty() : tensor<1x1x8xf16>
    %a = hip.matmul(%ctx) ins(%x, %wa : tensor<1x1x4xf16>, tensor<4x8xf16>) outs(%ea : tensor<1x1x8xf16>) : tensor<1x1x8xf16>
    %b = hip.matmul(%ctx) ins(%x, %wb : tensor<1x1x4xf16>, tensor<4x8xf16>) outs(%eb : tensor<1x1x8xf16>) : tensor<1x1x8xf16>
    return %a, %b, %wa : tensor<1x1x8xf16>, tensor<1x1x8xf16>, tensor<4x8xf16>
  }

  // Merging two N = 264 projections would exceed N = 512, above which the
  // runtime runs 2-4 rows as a GEMM instead of one GEMV per row, so they stay
  // separate.
  // CHECK-LABEL: func.func @keep_exceeds_max_merged_n
  // CHECK-COUNT-2: hip.matmul
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_exceeds_max_merged_n(%ctx: !hip.context, %x: tensor<1x1x4xf16>)
      -> (tensor<1x1x264xf16>, tensor<1x1x264xf16>) {
    %wa = hip.constant {value = dense<1.0> : tensor<4x264xf16>} : tensor<4x264xf16>
    %wb = hip.constant {value = dense<2.0> : tensor<4x264xf16>} : tensor<4x264xf16>
    %ea = tensor.empty() : tensor<1x1x264xf16>
    %eb = tensor.empty() : tensor<1x1x264xf16>
    %a = hip.matmul(%ctx) ins(%x, %wa : tensor<1x1x4xf16>, tensor<4x264xf16>) outs(%ea : tensor<1x1x264xf16>) : tensor<1x1x264xf16>
    %b = hip.matmul(%ctx) ins(%x, %wb : tensor<1x1x4xf16>, tensor<4x264xf16>) outs(%eb : tensor<1x1x264xf16>) : tensor<1x1x264xf16>
    return %a, %b : tensor<1x1x264xf16>, tensor<1x1x264xf16>
  }

  // N = 256 + 256 = 512 is the widest merge; a third sibling stays separate.
  // CHECK-LABEL: func.func @merge_up_to_max_n
  // CHECK:         hip.matmul(%arg0) ins(%arg1, %{{.*}} : tensor<1x1x4xf16>, tensor<4x512xf16>)
  // CHECK:         hip.matmul(%arg0) ins(%arg1, %{{.*}} : tensor<1x1x4xf16>, tensor<4x8xf16>)
  // CHECK-NOT:     hip.matmul
  // CHECK:         return
  func.func @merge_up_to_max_n(%ctx: !hip.context, %x: tensor<1x1x4xf16>)
      -> (tensor<1x1x256xf16>, tensor<1x1x256xf16>, tensor<1x1x8xf16>) {
    %wa = hip.constant {value = dense<1.0> : tensor<4x256xf16>} : tensor<4x256xf16>
    %wb = hip.constant {value = dense<2.0> : tensor<4x256xf16>} : tensor<4x256xf16>
    %wc = hip.constant {value = dense<3.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %ea = tensor.empty() : tensor<1x1x256xf16>
    %eb = tensor.empty() : tensor<1x1x256xf16>
    %ec = tensor.empty() : tensor<1x1x8xf16>
    %a = hip.matmul(%ctx) ins(%x, %wa : tensor<1x1x4xf16>, tensor<4x256xf16>) outs(%ea : tensor<1x1x256xf16>) : tensor<1x1x256xf16>
    %b = hip.matmul(%ctx) ins(%x, %wb : tensor<1x1x4xf16>, tensor<4x256xf16>) outs(%eb : tensor<1x1x256xf16>) : tensor<1x1x256xf16>
    %c = hip.matmul(%ctx) ins(%x, %wc : tensor<1x1x4xf16>, tensor<4x8xf16>) outs(%ec : tensor<1x1x8xf16>) : tensor<1x1x8xf16>
    return %a, %b, %c : tensor<1x1x256xf16>, tensor<1x1x256xf16>, tensor<1x1x8xf16>
  }

  // f32 and transposed-B matmuls do not take the fp16 GEMV kernel.
  // CHECK-LABEL: func.func @keep_non_gemv_type_and_trans_b
  // CHECK-COUNT-4: hip.matmul
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_non_gemv_type_and_trans_b(%ctx: !hip.context,
      %xf32: tensor<1x1x4xf32>, %xf16: tensor<1x1x4xf16>)
      -> (tensor<1x1x8xf32>, tensor<1x1x8xf32>, tensor<1x1x8xf16>, tensor<1x1x8xf16>) {
    %wfa = hip.constant {value = dense<1.0> : tensor<4x8xf32>} : tensor<4x8xf32>
    %wfb = hip.constant {value = dense<2.0> : tensor<4x8xf32>} : tensor<4x8xf32>
    %efa = tensor.empty() : tensor<1x1x8xf32>
    %efb = tensor.empty() : tensor<1x1x8xf32>
    %fa = hip.matmul(%ctx) ins(%xf32, %wfa : tensor<1x1x4xf32>, tensor<4x8xf32>) outs(%efa : tensor<1x1x8xf32>) : tensor<1x1x8xf32>
    %fb = hip.matmul(%ctx) ins(%xf32, %wfb : tensor<1x1x4xf32>, tensor<4x8xf32>) outs(%efb : tensor<1x1x8xf32>) : tensor<1x1x8xf32>
    %wta = hip.constant {value = dense<1.0> : tensor<8x4xf16>} : tensor<8x4xf16>
    %wtb = hip.constant {value = dense<2.0> : tensor<8x4xf16>} : tensor<8x4xf16>
    %eta = tensor.empty() : tensor<1x1x8xf16>
    %etb = tensor.empty() : tensor<1x1x8xf16>
    %ta = hip.matmul(%ctx) ins(%xf16, %wta : tensor<1x1x4xf16>, tensor<8x4xf16>) outs(%eta : tensor<1x1x8xf16>) {transB = 1 : i64} : tensor<1x1x8xf16>
    %tb = hip.matmul(%ctx) ins(%xf16, %wtb : tensor<1x1x4xf16>, tensor<8x4xf16>) outs(%etb : tensor<1x1x8xf16>) {transB = 1 : i64} : tensor<1x1x8xf16>
    return %fa, %fb, %ta, %tb : tensor<1x1x8xf32>, tensor<1x1x8xf32>, tensor<1x1x8xf16>, tensor<1x1x8xf16>
  }

  // A gemm pair keeps its own fusions: decode-gemv-only leaves it alone.
  // CHECK-LABEL: func.func @gemm_pair_untouched
  // CHECK-COUNT-2: hip.gemm
  // CHECK-NOT:     tensor.extract_slice
  func.func @gemm_pair_untouched(%ctx: !hip.context, %x: tensor<1x4xf16>)
      -> (tensor<1x8xf16>, tensor<1x8xf16>) {
    %wa = hip.constant {value = dense<1.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %wb = hip.constant {value = dense<2.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %ea = tensor.empty() : tensor<1x8xf16>
    %eb = tensor.empty() : tensor<1x8xf16>
    %a = hip.gemm(%ctx) ins(%x, %wa : tensor<1x4xf16>, tensor<4x8xf16>) outs(%ea : tensor<1x8xf16>) : tensor<1x8xf16>
    %b = hip.gemm(%ctx) ins(%x, %wb : tensor<1x4xf16>, tensor<4x8xf16>) outs(%eb : tensor<1x8xf16>) : tensor<1x8xf16>
    return %a, %b : tensor<1x8xf16>, tensor<1x8xf16>
  }
}
