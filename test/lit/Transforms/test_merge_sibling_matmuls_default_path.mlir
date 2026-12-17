// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// The default ONNX-to-HIP pipeline runs hip-merge-sibling-matmuls with
// require-kernel-readers=false and matmul-only ahead of hip-fusion-transform:
// sibling hip.matmul projections merge whatever reads them, other sibling op
// kinds are left to their own fusions, and the gate/up pair of a gated MLP
// still folds into hip.swiglu over the two slices of the merged result.
// ============================================================================

// RUN: hip-mlir-opt %s --hip-merge-sibling-matmuls="require-kernel-readers=false matmul-only=true" | FileCheck %s
// RUN: hip-mlir-opt %s --hip-merge-sibling-matmuls="require-kernel-readers=false matmul-only=true" --hip-fusion-transform | FileCheck %s --check-prefix=FUSED

module {
  // Two projections read by a hip.add (not an anchor) still merge.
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

  // The SiLU-gated pair: the projections merge, and hip-fusion-transform then
  // folds the activation chain into one hip.swiglu of the two slices.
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

  // A gemm pair keeps its own fusions: matmul-only leaves it alone.
  // CHECK-LABEL: func.func @gemm_pair_untouched
  // CHECK-COUNT-2: hip.gemm
  // CHECK-NOT:     tensor.extract_slice
  func.func @gemm_pair_untouched(%ctx: !hip.context, %x: tensor<4x4xf16>)
      -> (tensor<4x8xf16>, tensor<4x8xf16>) {
    %wa = hip.constant {value = dense<1.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %wb = hip.constant {value = dense<2.0> : tensor<4x8xf16>} : tensor<4x8xf16>
    %ea = tensor.empty() : tensor<4x8xf16>
    %eb = tensor.empty() : tensor<4x8xf16>
    %a = hip.gemm(%ctx) ins(%x, %wa : tensor<4x4xf16>, tensor<4x8xf16>) outs(%ea : tensor<4x8xf16>) : tensor<4x8xf16>
    %b = hip.gemm(%ctx) ins(%x, %wb : tensor<4x4xf16>, tensor<4x8xf16>) outs(%eb : tensor<4x8xf16>) : tensor<4x8xf16>
    return %a, %b : tensor<4x8xf16>, tensor<4x8xf16>
  }
}
