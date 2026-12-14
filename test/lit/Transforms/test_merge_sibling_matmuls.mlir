// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip.matmul ops that multiply one activation by constant weights become one
// matmul over the weights concatenated along N, and each result is a slice.
// The results are graph outputs here, so the reader gate is off; the gates
// are tested in test_merge_sibling_matmuls_gates.mlir.
// ============================================================================

// RUN: hip-mlir-opt %s --hip-merge-sibling-matmuls=require-kernel-readers=false | FileCheck %s
// RUN: hip-mlir-opt %s --hip-merge-sibling-matmuls="require-kernel-readers=false min-siblings=4" | FileCheck %s --check-prefix=MIN4

module {
  // Three projections of one activation. The merged weight holds the three
  // weights side by side along N, in program order.
  // CHECK-LABEL: func.func @merge_qkv
  // CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}1.000000e+00, 3.000000e+00, 4.000000e+00, 7.000000e+00, 8.000000e+00], [2.000000e+00, 5.000000e+00, 6.000000e+00, 9.000000e+00, 1.000000e+01]]> : tensor<2x5xf32>} : tensor<2x5xf32>
  // CHECK:         %[[INIT:.*]] = tensor.empty() : tensor<1x4x5xf32>
  // CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[W]] : tensor<1x4x2xf32>, tensor<2x5xf32>) outs(%[[INIT]] : tensor<1x4x5xf32>) : tensor<1x4x5xf32>
  // CHECK-NOT:     hip.matmul
  // CHECK:         %[[Q:.*]] = tensor.extract_slice %[[M]][0, 0, 0] [1, 4, 1] [1, 1, 1] : tensor<1x4x5xf32> to tensor<1x4x1xf32>
  // CHECK:         %[[K:.*]] = tensor.extract_slice %[[M]][0, 0, 1] [1, 4, 2] [1, 1, 1] : tensor<1x4x5xf32> to tensor<1x4x2xf32>
  // CHECK:         %[[V:.*]] = tensor.extract_slice %[[M]][0, 0, 3] [1, 4, 2] [1, 1, 1] : tensor<1x4x5xf32> to tensor<1x4x2xf32>
  // CHECK:         return %[[Q]], %[[K]], %[[V]]
  //
  // Three siblings are below the threshold of four, so nothing merges.
  // MIN4-LABEL: func.func @merge_qkv
  // MIN4-COUNT-3: hip.matmul
  func.func @merge_qkv(%ctx: !hip.context, %x: tensor<1x4x2xf32>)
      -> (tensor<1x4x1xf32>, tensor<1x4x2xf32>, tensor<1x4x2xf32>) {
    %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %wk = hip.constant {value = dense<[[3.0, 4.0], [5.0, 6.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
    %wv = hip.constant {value = dense<[[7.0, 8.0], [9.0, 10.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
    %eq = tensor.empty() : tensor<1x4x1xf32>
    %ek = tensor.empty() : tensor<1x4x2xf32>
    %ev = tensor.empty() : tensor<1x4x2xf32>
    %q = hip.matmul(%ctx) ins(%x, %wq : tensor<1x4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<1x4x1xf32>) : tensor<1x4x1xf32>
    %k = hip.matmul(%ctx) ins(%x, %wk : tensor<1x4x2xf32>, tensor<2x2xf32>) outs(%ek : tensor<1x4x2xf32>) : tensor<1x4x2xf32>
    %v = hip.matmul(%ctx) ins(%x, %wv : tensor<1x4x2xf32>, tensor<2x2xf32>) outs(%ev : tensor<1x4x2xf32>) : tensor<1x4x2xf32>
    return %q, %k, %v : tensor<1x4x1xf32>, tensor<1x4x2xf32>, tensor<1x4x2xf32>
  }

  // Dynamic batch and M dims are the activation's own: the merged init reuses
  // the first init's dynamic sizes, and the slices read the dims back from the
  // merged result.
  // CHECK-LABEL: func.func @merge_dynamic
  // CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %{{.*}} : tensor<?x?x2xf32>, tensor<2x3xf32>) outs(%{{.*}} : tensor<?x?x3xf32>) : tensor<?x?x3xf32>
  // CHECK-NOT:     hip.matmul
  // CHECK:         %[[D0:.*]] = tensor.dim %[[M]], %c0
  // CHECK:         %[[D1:.*]] = tensor.dim %[[M]], %c1
  // CHECK:         tensor.extract_slice %[[M]][0, 0, 0] [%[[D0]], %[[D1]], 1] [1, 1, 1] : tensor<?x?x3xf32> to tensor<?x?x1xf32>
  // CHECK:         tensor.extract_slice %[[M]][0, 0, 1] [%[[D0]], %[[D1]], 2] [1, 1, 1] : tensor<?x?x3xf32> to tensor<?x?x2xf32>
  func.func @merge_dynamic(%ctx: !hip.context, %x: tensor<?x?x2xf32>)
      -> (tensor<?x?x1xf32>, tensor<?x?x2xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %d0 = tensor.dim %x, %c0 : tensor<?x?x2xf32>
    %d1 = tensor.dim %x, %c1 : tensor<?x?x2xf32>
    %wa = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %wb = hip.constant {value = dense<[[3.0, 4.0], [5.0, 6.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
    %ea = tensor.empty(%d0, %d1) : tensor<?x?x1xf32>
    %eb = tensor.empty(%d0, %d1) : tensor<?x?x2xf32>
    %a = hip.matmul(%ctx) ins(%x, %wa : tensor<?x?x2xf32>, tensor<2x1xf32>) outs(%ea : tensor<?x?x1xf32>) : tensor<?x?x1xf32>
    %b = hip.matmul(%ctx) ins(%x, %wb : tensor<?x?x2xf32>, tensor<2x2xf32>) outs(%eb : tensor<?x?x2xf32>) : tensor<?x?x2xf32>
    return %a, %b : tensor<?x?x1xf32>, tensor<?x?x2xf32>
  }

  // Gemms: the biases are concatenated like the weights. The two activations
  // are separate but equivalent collapse_shape results of one tensor.
  // CHECK-LABEL: func.func @merge_gemm_bias
  // CHECK:         hip.constant {value = dense<{{\[\[}}1.000000e+00, 3.000000e+00, 4.000000e+00], [2.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf32>}
  // CHECK:         hip.constant {value = dense<[1.000000e+01, 2.000000e+01, 3.000000e+01]> : tensor<3xf32>}
  // CHECK:         %[[G:.*]] = hip.gemm(%arg0) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<4x2xf32>, tensor<2x3xf32>, tensor<3xf32>) outs(%{{.*}} : tensor<4x3xf32>) : tensor<4x3xf32>
  // CHECK-NOT:     hip.gemm
  // CHECK:         tensor.extract_slice %[[G]][0, 0] [4, 1] [1, 1] : tensor<4x3xf32> to tensor<4x1xf32>
  // CHECK:         tensor.extract_slice %[[G]][0, 1] [4, 2] [1, 1] : tensor<4x3xf32> to tensor<4x2xf32>
  func.func @merge_gemm_bias(%ctx: !hip.context, %x: tensor<1x4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x2xf32>) {
    %xa = tensor.collapse_shape %x [[0, 1], [2]] : tensor<1x4x2xf32> into tensor<4x2xf32>
    %xb = tensor.collapse_shape %x [[0, 1], [2]] : tensor<1x4x2xf32> into tensor<4x2xf32>
    %wa = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %wb = hip.constant {value = dense<[[3.0, 4.0], [5.0, 6.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
    %ba = hip.constant {value = dense<[10.0]> : tensor<1xf32>} : tensor<1xf32>
    %bb = hip.constant {value = dense<[20.0, 30.0]> : tensor<2xf32>} : tensor<2xf32>
    %ea = tensor.empty() : tensor<4x1xf32>
    %eb = tensor.empty() : tensor<4x2xf32>
    %a = hip.gemm(%ctx) ins(%xa, %wa, %ba : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%ea : tensor<4x1xf32>) : tensor<4x1xf32>
    %b = hip.gemm(%ctx) ins(%xb, %wb, %bb : tensor<4x2xf32>, tensor<2x2xf32>, tensor<2xf32>) outs(%eb : tensor<4x2xf32>) : tensor<4x2xf32>
    return %a, %b : tensor<4x1xf32>, tensor<4x2xf32>
  }

  // A bias that is a function argument cannot be concatenated at compile time.
  // CHECK-LABEL: func.func @keep_gemm_runtime_bias
  // CHECK-COUNT-2: hip.gemm
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_gemm_runtime_bias(%ctx: !hip.context, %x: tensor<4x2xf32>, %bias: tensor<1xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %wa = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %wb = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %bb = hip.constant {value = dense<[20.0]> : tensor<1xf32>} : tensor<1xf32>
    %ea = tensor.empty() : tensor<4x1xf32>
    %eb = tensor.empty() : tensor<4x1xf32>
    %a = hip.gemm(%ctx) ins(%x, %wa, %bias : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%ea : tensor<4x1xf32>) : tensor<4x1xf32>
    %b = hip.gemm(%ctx) ins(%x, %wb, %bb : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%eb : tensor<4x1xf32>) : tensor<4x1xf32>
    return %a, %b : tensor<4x1xf32>, tensor<4x1xf32>
  }

  // Gemms with and without a bias are not merged together.
  // CHECK-LABEL: func.func @keep_gemm_mixed_bias
  // CHECK-COUNT-2: hip.gemm
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_gemm_mixed_bias(%ctx: !hip.context, %x: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %wa = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %wb = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %bb = hip.constant {value = dense<[20.0]> : tensor<1xf32>} : tensor<1xf32>
    %ea = tensor.empty() : tensor<4x1xf32>
    %eb = tensor.empty() : tensor<4x1xf32>
    %a = hip.gemm(%ctx) ins(%x, %wa : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ea : tensor<4x1xf32>) : tensor<4x1xf32>
    %b = hip.gemm(%ctx) ins(%x, %wb, %bb : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%eb : tensor<4x1xf32>) : tensor<4x1xf32>
    return %a, %b : tensor<4x1xf32>, tensor<4x1xf32>
  }

  // Packed weights and scales put N outermost, so merging appends the bytes
  // and grows the N attribute.
  // CHECK-LABEL: func.func @merge_nbits
  // CHECK:         %[[B:.*]] = hip.constant {value = dense<{{\[\[\[}}1, 2]], {{\[\[}}3, 4]], {{\[\[}}5, 6]]]> : tensor<3x1x2xui8>} : tensor<3x1x2xui8>
  // CHECK:         %[[S:.*]] = hip.constant {value = dense<[1.000000e+00, 2.000000e+00, 3.000000e+00]> : tensor<3xf16>} : tensor<3xf16>
  // CHECK:         %[[M:.*]] = hip.matmul_nbits(%arg0) ins(%arg1, %[[B]], %[[S]] : tensor<4x4xf16>, tensor<3x1x2xui8>, tensor<3xf16>) outs(%{{.*}} : tensor<4x3xf16>) {{.*}}N = 3 : i64{{.*}} : tensor<4x3xf16>
  // CHECK-NOT:     hip.matmul_nbits
  // CHECK:         tensor.extract_slice %[[M]][0, 0] [4, 2] [1, 1] : tensor<4x3xf16> to tensor<4x2xf16>
  // CHECK:         tensor.extract_slice %[[M]][0, 2] [4, 1] [1, 1] : tensor<4x3xf16> to tensor<4x1xf16>
  func.func @merge_nbits(%ctx: !hip.context, %x: tensor<4x4xf16>)
      -> (tensor<4x2xf16>, tensor<4x1xf16>) {
    %ba = hip.constant {value = dense<[[[1, 2]], [[3, 4]]]> : tensor<2x1x2xui8>} : tensor<2x1x2xui8>
    %sa = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf16>} : tensor<2xf16>
    %bb = hip.constant {value = dense<[[[5, 6]]]> : tensor<1x1x2xui8>} : tensor<1x1x2xui8>
    %sb = hip.constant {value = dense<[3.0]> : tensor<1xf16>} : tensor<1xf16>
    %ea = tensor.empty() : tensor<4x2xf16>
    %eb = tensor.empty() : tensor<4x1xf16>
    %a = hip.matmul_nbits(%ctx) ins(%x, %ba, %sa : tensor<4x4xf16>, tensor<2x1x2xui8>, tensor<2xf16>) outs(%ea : tensor<4x2xf16>) {K = 4 : i64, N = 2 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 4 : i64, scale_elem_size = 2 : i64, zp_elem_size = 1 : i64} : tensor<4x2xf16>
    %b = hip.matmul_nbits(%ctx) ins(%x, %bb, %sb : tensor<4x4xf16>, tensor<1x1x2xui8>, tensor<1xf16>) outs(%eb : tensor<4x1xf16>) {K = 4 : i64, N = 1 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 4 : i64, scale_elem_size = 2 : i64, zp_elem_size = 1 : i64} : tensor<4x1xf16>
    return %a, %b : tensor<4x2xf16>, tensor<4x1xf16>
  }

  // Different quantization attributes cannot share one op.
  // CHECK-LABEL: func.func @keep_nbits_different_attrs
  // CHECK-COUNT-2: hip.matmul_nbits
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_nbits_different_attrs(%ctx: !hip.context, %x: tensor<4x4xf16>)
      -> (tensor<4x2xf16>, tensor<4x1xf16>) {
    %ba = hip.constant {value = dense<[[[1, 2]], [[3, 4]]]> : tensor<2x1x2xui8>} : tensor<2x1x2xui8>
    %sa = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf16>} : tensor<2xf16>
    %bb = hip.constant {value = dense<[[[5, 6]]]> : tensor<1x1x2xui8>} : tensor<1x1x2xui8>
    %sb = hip.constant {value = dense<[3.0]> : tensor<1xf16>} : tensor<1xf16>
    %ea = tensor.empty() : tensor<4x2xf16>
    %eb = tensor.empty() : tensor<4x1xf16>
    %a = hip.matmul_nbits(%ctx) ins(%x, %ba, %sa : tensor<4x4xf16>, tensor<2x1x2xui8>, tensor<2xf16>) outs(%ea : tensor<4x2xf16>) {K = 4 : i64, N = 2 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 4 : i64, scale_elem_size = 2 : i64, zp_elem_size = 1 : i64} : tensor<4x2xf16>
    %b = hip.matmul_nbits(%ctx) ins(%x, %bb, %sb : tensor<4x4xf16>, tensor<1x1x2xui8>, tensor<1xf16>) outs(%eb : tensor<4x1xf16>) {K = 4 : i64, N = 1 : i64, accuracy_level = 1 : i64, bits = 4 : i64, block_size = 4 : i64, scale_elem_size = 2 : i64, zp_elem_size = 1 : i64} : tensor<4x1xf16>
    return %a, %b : tensor<4x2xf16>, tensor<4x1xf16>
  }

  // Zero points have their own packed layout, which this pass does not merge.
  // CHECK-LABEL: func.func @keep_nbits_zero_points
  // CHECK-COUNT-2: hip.matmul_nbits
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_nbits_zero_points(%ctx: !hip.context, %x: tensor<4x4xf16>)
      -> (tensor<4x2xf16>, tensor<4x1xf16>) {
    %ba = hip.constant {value = dense<[[[1, 2]], [[3, 4]]]> : tensor<2x1x2xui8>} : tensor<2x1x2xui8>
    %sa = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf16>} : tensor<2xf16>
    %za = hip.constant {value = dense<[8, 8]> : tensor<2xui8>} : tensor<2xui8>
    %bb = hip.constant {value = dense<[[[5, 6]]]> : tensor<1x1x2xui8>} : tensor<1x1x2xui8>
    %sb = hip.constant {value = dense<[3.0]> : tensor<1xf16>} : tensor<1xf16>
    %zb = hip.constant {value = dense<[8]> : tensor<1xui8>} : tensor<1xui8>
    %ea = tensor.empty() : tensor<4x2xf16>
    %eb = tensor.empty() : tensor<4x1xf16>
    %a = hip.matmul_nbits(%ctx) ins(%x, %ba, %sa : tensor<4x4xf16>, tensor<2x1x2xui8>, tensor<2xf16>) zero_points(%za : tensor<2xui8>) outs(%ea : tensor<4x2xf16>) {K = 4 : i64, N = 2 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 4 : i64, scale_elem_size = 2 : i64, zp_elem_size = 1 : i64} : tensor<4x2xf16>
    %b = hip.matmul_nbits(%ctx) ins(%x, %bb, %sb : tensor<4x4xf16>, tensor<1x1x2xui8>, tensor<1xf16>) zero_points(%zb : tensor<1xui8>) outs(%eb : tensor<4x1xf16>) {K = 4 : i64, N = 1 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 4 : i64, scale_elem_size = 2 : i64, zp_elem_size = 1 : i64} : tensor<4x1xf16>
    return %a, %b : tensor<4x2xf16>, tensor<4x1xf16>
  }

  // Two activations with two siblings each give two merged matmuls.
  // CHECK-LABEL: func.func @two_groups
  // CHECK-COUNT-2: hip.matmul
  // CHECK-NOT:     hip.matmul
  func.func @two_groups(%ctx: !hip.context, %x: tensor<4x2xf32>, %y: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>) {
    %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %e2 = tensor.empty() : tensor<4x1xf32>
    %e3 = tensor.empty() : tensor<4x1xf32>
    %a = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %b = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    %c = hip.matmul(%ctx) ins(%y, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e2 : tensor<4x1xf32>) : tensor<4x1xf32>
    %d = hip.matmul(%ctx) ins(%y, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e3 : tensor<4x1xf32>) : tensor<4x1xf32>
    return %a, %b, %c, %d : tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>
  }

  // The second pair reads a result of the first. Merging the first pair
  // replaces that result with a slice, which the second merge then reads.
  // CHECK-LABEL: func.func @chained_groups
  // CHECK:         %[[M0:.*]] = hip.matmul(%arg0) ins(%arg1, %{{.*}} : tensor<4x2xf32>, tensor<2x2xf32>)
  // CHECK:         %[[S:.*]] = tensor.extract_slice %[[M0]][0, 1] [4, 1] [1, 1]
  // CHECK:         hip.matmul(%arg0) ins(%[[S]], %{{.*}} : tensor<4x1xf32>, tensor<1x2xf32>)
  func.func @chained_groups(%ctx: !hip.context, %x: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>) {
    %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w2 = hip.constant {value = dense<[[5.0]]> : tensor<1x1xf32>} : tensor<1x1xf32>
    %w3 = hip.constant {value = dense<[[6.0]]> : tensor<1x1xf32>} : tensor<1x1xf32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %e2 = tensor.empty() : tensor<4x1xf32>
    %e3 = tensor.empty() : tensor<4x1xf32>
    %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    %r0 = hip.matmul(%ctx) ins(%q, %w2 : tensor<4x1xf32>, tensor<1x1xf32>) outs(%e2 : tensor<4x1xf32>) : tensor<4x1xf32>
    %r1 = hip.matmul(%ctx) ins(%q, %w3 : tensor<4x1xf32>, tensor<1x1xf32>) outs(%e3 : tensor<4x1xf32>) : tensor<4x1xf32>
    return %p, %r0, %r1 : tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>
  }

  // Different activations are not siblings.
  // CHECK-LABEL: func.func @keep_different_activations
  // CHECK-COUNT-2: hip.matmul
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_different_activations(%ctx: !hip.context, %x: tensor<4x2xf32>, %y: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %a = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %b = hip.matmul(%ctx) ins(%y, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    return %a, %b : tensor<4x1xf32>, tensor<4x1xf32>
  }

  // A weight that is a function argument cannot be concatenated at compile
  // time.
  // CHECK-LABEL: func.func @keep_runtime_weight
  // CHECK-COUNT-2: hip.matmul
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_runtime_weight(%ctx: !hip.context, %x: tensor<4x2xf32>, %w: tensor<2x1xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %a = hip.matmul(%ctx) ins(%x, %w : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %b = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    return %a, %b : tensor<4x1xf32>, tensor<4x1xf32>
  }

  // Transposed weights are [N, K], so merging appends their rows and keeps
  // transB on the merged op.
  // CHECK-LABEL: func.func @merge_transposed_weight
  // CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}1.000000e+00, 2.000000e+00], [3.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>} : tensor<2x2xf32>
  // CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[W]] : tensor<4x2xf32>, tensor<2x2xf32>) outs(%{{.*}} : tensor<4x2xf32>) {transB = 1 : i64} : tensor<4x2xf32>
  // CHECK-NOT:     hip.matmul
  // CHECK:         tensor.extract_slice %[[M]][0, 0] [4, 1] [1, 1] : tensor<4x2xf32> to tensor<4x1xf32>
  // CHECK:         tensor.extract_slice %[[M]][0, 1] [4, 1] [1, 1] : tensor<4x2xf32> to tensor<4x1xf32>
  func.func @merge_transposed_weight(%ctx: !hip.context, %x: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %w0 = hip.constant {value = dense<[[1.0, 2.0]]> : tensor<1x2xf32>} : tensor<1x2xf32>
    %w1 = hip.constant {value = dense<[[3.0, 4.0]]> : tensor<1x2xf32>} : tensor<1x2xf32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %a = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<1x2xf32>) outs(%e0 : tensor<4x1xf32>) {transB = 1 : i64} : tensor<4x1xf32>
    %b = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<1x2xf32>) outs(%e1 : tensor<4x1xf32>) {transB = 1 : i64} : tensor<4x1xf32>
    return %a, %b : tensor<4x1xf32>, tensor<4x1xf32>
  }

  // Gemms with transposed weights of different N merge into one; the biases
  // concatenate in the same order.
  // CHECK-LABEL: func.func @merge_transposed_gemm_bias
  // CHECK:         hip.constant {value = dense<{{\[\[}}1.000000e+00, 2.000000e+00], [3.000000e+00, 4.000000e+00], [5.000000e+00, 6.000000e+00]]> : tensor<3x2xf32>}
  // CHECK:         hip.constant {value = dense<[1.000000e+01, 2.000000e+01, 3.000000e+01]> : tensor<3xf32>}
  // CHECK:         %[[G:.*]] = hip.gemm(%arg0) ins(%arg1, %{{.*}}, %{{.*}} : tensor<1x2xf32>, tensor<3x2xf32>, tensor<3xf32>) outs(%{{.*}} : tensor<1x3xf32>) {{.*}}transB = 1 : i64{{.*}} : tensor<1x3xf32>
  // CHECK-NOT:     hip.gemm
  // CHECK:         tensor.extract_slice %[[G]][0, 0] [1, 1] [1, 1] : tensor<1x3xf32> to tensor<1x1xf32>
  // CHECK:         tensor.extract_slice %[[G]][0, 1] [1, 2] [1, 1] : tensor<1x3xf32> to tensor<1x2xf32>
  func.func @merge_transposed_gemm_bias(%ctx: !hip.context, %x: tensor<1x2xf32>)
      -> (tensor<1x1xf32>, tensor<1x2xf32>) {
    %wa = hip.constant {value = dense<[[1.0, 2.0]]> : tensor<1x2xf32>} : tensor<1x2xf32>
    %wb = hip.constant {value = dense<[[3.0, 4.0], [5.0, 6.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
    %ba = hip.constant {value = dense<[10.0]> : tensor<1xf32>} : tensor<1xf32>
    %bb = hip.constant {value = dense<[20.0, 30.0]> : tensor<2xf32>} : tensor<2xf32>
    %ea = tensor.empty() : tensor<1x1xf32>
    %eb = tensor.empty() : tensor<1x2xf32>
    %a = hip.gemm(%ctx) ins(%x, %wa, %ba : tensor<1x2xf32>, tensor<1x2xf32>, tensor<1xf32>) outs(%ea : tensor<1x1xf32>) {transB = 1 : i64} : tensor<1x1xf32>
    %b = hip.gemm(%ctx) ins(%x, %wb, %bb : tensor<1x2xf32>, tensor<2x2xf32>, tensor<2xf32>) outs(%eb : tensor<1x2xf32>) {transB = 1 : i64} : tensor<1x2xf32>
    return %a, %b : tensor<1x1xf32>, tensor<1x2xf32>
  }

  // A transposed and a plain weight lay out their bytes differently, so they
  // are not merged together.
  // CHECK-LABEL: func.func @keep_mixed_transB
  // CHECK-COUNT-2: hip.matmul
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_mixed_transB(%ctx: !hip.context, %x: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %w0 = hip.constant {value = dense<[[1.0, 2.0]]> : tensor<1x2xf32>} : tensor<1x2xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %a = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<1x2xf32>) outs(%e0 : tensor<4x1xf32>) {transB = 1 : i64} : tensor<4x1xf32>
    %b = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    return %a, %b : tensor<4x1xf32>, tensor<4x1xf32>
  }

  // Parallel 1x1 convolutions of one activation: the filters [N, C, 1, 1]
  // and the biases append along N, and the results are channel slices.
  // CHECK-LABEL: func.func @merge_conv
  // CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[\[\[}}1.000000e+00]], {{\[\[}}2.000000e+00]]], {{\[\[\[}}3.000000e+00]], {{\[\[}}4.000000e+00]]], {{\[\[\[}}5.000000e+00]], {{\[\[}}6.000000e+00]]]]> : tensor<3x2x1x1xf32>} : tensor<3x2x1x1xf32>
  // CHECK:         %[[B:.*]] = hip.constant {value = dense<[1.000000e+01, 2.000000e+01, 3.000000e+01]> : tensor<3xf32>} : tensor<3xf32>
  // CHECK:         %[[C:.*]] = hip.conv(%arg0) ins(%arg1, %[[W]], %[[B]] : tensor<1x2x2x2xf32>, tensor<3x2x1x1xf32>, tensor<3xf32>) outs(%{{.*}} : tensor<1x3x2x2xf32>) {{.*}}kernel_shape = [1, 1]{{.*}} : tensor<1x3x2x2xf32>
  // CHECK-NOT:     hip.conv
  // CHECK:         %[[P:.*]] = tensor.extract_slice %[[C]][0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1] : tensor<1x3x2x2xf32> to tensor<1x1x2x2xf32>
  // CHECK:         %[[Q:.*]] = tensor.extract_slice %[[C]][0, 1, 0, 0] [1, 2, 2, 2] [1, 1, 1, 1] : tensor<1x3x2x2xf32> to tensor<1x2x2x2xf32>
  // CHECK:         return %[[P]], %[[Q]]
  func.func @merge_conv(%ctx: !hip.context, %x: tensor<1x2x2x2xf32>)
      -> (tensor<1x1x2x2xf32>, tensor<1x2x2x2xf32>) {
    %wa = hip.constant {value = dense<[[[[1.0]], [[2.0]]]]> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
    %wb = hip.constant {value = dense<[[[[3.0]], [[4.0]]], [[[5.0]], [[6.0]]]]> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
    %ba = hip.constant {value = dense<[10.0]> : tensor<1xf32>} : tensor<1xf32>
    %bb = hip.constant {value = dense<[20.0, 30.0]> : tensor<2xf32>} : tensor<2xf32>
    %ea = tensor.empty() : tensor<1x1x2x2xf32>
    %eb = tensor.empty() : tensor<1x2x2x2xf32>
    %a = hip.conv(%ctx) ins(%x, %wa, %ba : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>, tensor<1xf32>) outs(%ea : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
    %b = hip.conv(%ctx) ins(%x, %wb, %bb : tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>, tensor<2xf32>) outs(%eb : tensor<1x2x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x2x2xf32>
    return %a, %b : tensor<1x1x2x2xf32>, tensor<1x2x2x2xf32>
  }

  // Convolutions without a bias merge too, and spatial dims may be dynamic:
  // the merged init reuses the first init's dynamic sizes and the slices read
  // the dims back from the merged result.
  // CHECK-LABEL: func.func @merge_conv_dynamic
  // CHECK:         %[[C:.*]] = hip.conv(%arg0) ins(%arg1, %{{.*}} : tensor<1x2x?x?xf32>, tensor<3x2x3x3xf32>) outs(%{{.*}} : tensor<1x3x?x?xf32>) {{.*}}kernel_shape = [3, 3]{{.*}} : tensor<1x3x?x?xf32>
  // CHECK-NOT:     hip.conv
  // CHECK:         %[[H:.*]] = tensor.dim %[[C]], %c2
  // CHECK:         %[[W:.*]] = tensor.dim %[[C]], %c3
  // CHECK:         tensor.extract_slice %[[C]][0, 0, 0, 0] [1, 1, %[[H]], %[[W]]] [1, 1, 1, 1] : tensor<1x3x?x?xf32> to tensor<1x1x?x?xf32>
  // CHECK:         tensor.extract_slice %[[C]][0, 1, 0, 0] [1, 2, %[[H]], %[[W]]] [1, 1, 1, 1] : tensor<1x3x?x?xf32> to tensor<1x2x?x?xf32>
  func.func @merge_conv_dynamic(%ctx: !hip.context, %x: tensor<1x2x?x?xf32>)
      -> (tensor<1x1x?x?xf32>, tensor<1x2x?x?xf32>) {
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %h = tensor.dim %x, %c2 : tensor<1x2x?x?xf32>
    %w = tensor.dim %x, %c3 : tensor<1x2x?x?xf32>
    %wa = hip.constant {value = dense<1.0> : tensor<1x2x3x3xf32>} : tensor<1x2x3x3xf32>
    %wb = hip.constant {value = dense<2.0> : tensor<2x2x3x3xf32>} : tensor<2x2x3x3xf32>
    %ea = tensor.empty(%h, %w) : tensor<1x1x?x?xf32>
    %eb = tensor.empty(%h, %w) : tensor<1x2x?x?xf32>
    %a = hip.conv(%ctx) ins(%x, %wa : tensor<1x2x?x?xf32>, tensor<1x2x3x3xf32>) outs(%ea : tensor<1x1x?x?xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x1x?x?xf32>
    %b = hip.conv(%ctx) ins(%x, %wb : tensor<1x2x?x?xf32>, tensor<2x2x3x3xf32>) outs(%eb : tensor<1x2x?x?xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x2x?x?xf32>
    return %a, %b : tensor<1x1x?x?xf32>, tensor<1x2x?x?xf32>
  }

  // Convolutions with different strides compute different output grids.
  // CHECK-LABEL: func.func @keep_conv_different_strides
  // CHECK-COUNT-2: hip.conv
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_conv_different_strides(%ctx: !hip.context, %x: tensor<1x2x4x4xf32>)
      -> (tensor<1x1x4x4xf32>, tensor<1x1x2x2xf32>) {
    %wa = hip.constant {value = dense<1.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
    %wb = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
    %ea = tensor.empty() : tensor<1x1x4x4xf32>
    %eb = tensor.empty() : tensor<1x1x2x2xf32>
    %a = hip.conv(%ctx) ins(%x, %wa : tensor<1x2x4x4xf32>, tensor<1x2x1x1xf32>) outs(%ea : tensor<1x1x4x4xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x4x4xf32>
    %b = hip.conv(%ctx) ins(%x, %wb : tensor<1x2x4x4xf32>, tensor<1x2x1x1xf32>) outs(%eb : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [2, 2]} : tensor<1x1x2x2xf32>
    return %a, %b : tensor<1x1x4x4xf32>, tensor<1x1x2x2xf32>
  }

  // Grouped convolutions slice their filters per group, so they stay apart.
  // CHECK-LABEL: func.func @keep_conv_grouped
  // CHECK-COUNT-2: hip.conv
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_conv_grouped(%ctx: !hip.context, %x: tensor<1x2x4x4xf32>)
      -> (tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>) {
    %wa = hip.constant {value = dense<1.0> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %wb = hip.constant {value = dense<2.0> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %ea = tensor.empty() : tensor<1x2x4x4xf32>
    %eb = tensor.empty() : tensor<1x2x4x4xf32>
    %a = hip.conv(%ctx) ins(%x, %wa : tensor<1x2x4x4xf32>, tensor<2x1x1x1xf32>) outs(%ea : tensor<1x2x4x4xf32>) {dilations = [1, 1], group = 2 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xf32>
    %b = hip.conv(%ctx) ins(%x, %wb : tensor<1x2x4x4xf32>, tensor<2x1x1x1xf32>) outs(%eb : tensor<1x2x4x4xf32>) {dilations = [1, 1], group = 2 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x4x4xf32>
    return %a, %b : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>
  }

  // A sibling in a loop body is in another block: the merged matmul would run
  // once per iteration, so the pair is not merged.
  // CHECK-LABEL: func.func @keep_loop_sibling
  // CHECK-COUNT-2: hip.matmul
  // CHECK-NOT:     tensor.extract_slice
  func.func @keep_loop_sibling(%ctx: !hip.context, %x: tensor<4x2xf32>)
      -> tensor<4x1xf32> {
    %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %a = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %a) -> (tensor<4x1xf32>) {
      %e1 = tensor.empty() : tensor<4x1xf32>
      %b = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
      scf.yield %b : tensor<4x1xf32>
    }
    return %r : tensor<4x1xf32>
  }

  // The pointwise reader of each sibling sits in a loop body. Its op is not
  // hoisted out of the loop, where the loop's uses would be out of scope.
  // CHECK-LABEL: func.func @merge_epilogue_in_loop
  // CHECK:         tensor.extract_slice
  // CHECK-NOT:     hip.max
  // CHECK:         scf.for
  // CHECK:         hip.max(%arg0)
  func.func @merge_epilogue_in_loop(%ctx: !hip.context, %x: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x2xf32>) {
    %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w2 = hip.constant {value = dense<[[5.0, 6.0]]> : tensor<1x2xf32>} : tensor<1x2xf32>
    %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %init = tensor.empty() : tensor<4x2xf32>
    %r = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %init) -> (tensor<4x2xf32>) {
      %me = tensor.empty() : tensor<4x1xf32>
      %m = hip.max(%ctx) ins(%p, %zero : tensor<4x1xf32>, tensor<f32>) outs(%me : tensor<4x1xf32>) : tensor<4x1xf32>
      %s = hip.matmul(%ctx) ins(%m, %w2 : tensor<4x1xf32>, tensor<1x2xf32>) outs(%acc : tensor<4x2xf32>) : tensor<4x2xf32>
      scf.yield %s : tensor<4x2xf32>
    }
    return %q, %r : tensor<4x1xf32>, tensor<4x2xf32>
  }

  // Two siblings with a Relu each, but on different contexts. The epilogue
  // is not shared, so each member keeps its own op on its slice.
  // CHECK-LABEL: func.func @merge_epilogue_context_mismatch
  // CHECK:         hip.matmul(%arg0)
  // CHECK-DAG:     tensor.extract_slice
  // CHECK-DAG:     hip.max(%arg0)
  // CHECK-DAG:     hip.max(%arg1)
  func.func @merge_epilogue_context_mismatch(%ctx: !hip.context,
                                             %ctx2: !hip.context,
                                             %x: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %zero0 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
    %zero1 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    %e2 = tensor.empty() : tensor<4x1xf32>
    %e3 = tensor.empty() : tensor<4x1xf32>
    %pr = hip.max(%ctx) ins(%p, %zero0 : tensor<4x1xf32>, tensor<f32>) outs(%e2 : tensor<4x1xf32>) : tensor<4x1xf32>
    %qr = hip.max(%ctx2) ins(%q, %zero1 : tensor<4x1xf32>, tensor<f32>) outs(%e3 : tensor<4x1xf32>) : tensor<4x1xf32>
    return %pr, %qr : tensor<4x1xf32>, tensor<4x1xf32>
  }

  // Both members apply the same Relu, but with a context that a call returns
  // after the siblings. The clone would sit before the call, so the Relus stay
  // on the slices.
  // CHECK-LABEL: func.func @merge_epilogue_context_after_siblings
  // CHECK:         hip.matmul(%arg0)
  // CHECK-NOT:     hip.max
  // CHECK:         call @make_ctx
  // CHECK:         hip.max(%{{.*}}) ins(
  // CHECK:         hip.max(%{{.*}}) ins(
  func.func private @make_ctx() -> !hip.context
  func.func @merge_epilogue_context_after_siblings(%ctx: !hip.context,
                                                   %x: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %zero0 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
    %zero1 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    %late = func.call @make_ctx() : () -> !hip.context
    %e2 = tensor.empty() : tensor<4x1xf32>
    %e3 = tensor.empty() : tensor<4x1xf32>
    %pr = hip.max(%late) ins(%p, %zero0 : tensor<4x1xf32>, tensor<f32>) outs(%e2 : tensor<4x1xf32>) : tensor<4x1xf32>
    %qr = hip.max(%late) ins(%q, %zero1 : tensor<4x1xf32>, tensor<f32>) outs(%e3 : tensor<4x1xf32>) : tensor<4x1xf32>
    return %pr, %qr : tensor<4x1xf32>, tensor<4x1xf32>
  }

  // A floating-point mod does not lower inside a kernel, so it is not hoisted
  // onto the merged result even though both members apply it.
  // CHECK-LABEL: func.func @merge_epilogue_float_mod_stays
  // CHECK:         %[[M:.*]] = hip.matmul(%arg0)
  // CHECK:         %[[P:.*]] = tensor.extract_slice %[[M]][0, 0]
  // CHECK:         %[[Q:.*]] = tensor.extract_slice %[[M]][0, 1]
  // CHECK:         hip.mod(%arg0) ins(%[[P]],
  // CHECK:         hip.mod(%arg0) ins(%[[Q]],
  func.func @merge_epilogue_float_mod_stays(%ctx: !hip.context,
                                            %x: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %d0 = hip.constant {value = dense<3.0> : tensor<f32>} : tensor<f32>
    %d1 = hip.constant {value = dense<3.0> : tensor<f32>} : tensor<f32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    %e2 = tensor.empty() : tensor<4x1xf32>
    %e3 = tensor.empty() : tensor<4x1xf32>
    %pm = hip.mod(%ctx) ins(%p, %d0 : tensor<4x1xf32>, tensor<f32>) outs(%e2 : tensor<4x1xf32>) {fmod = 1 : i64} : tensor<4x1xf32>
    %qm = hip.mod(%ctx) ins(%q, %d1 : tensor<4x1xf32>, tensor<f32>) outs(%e3 : tensor<4x1xf32>) {fmod = 1 : i64} : tensor<4x1xf32>
    return %pm, %qm : tensor<4x1xf32>, tensor<4x1xf32>
  }

  // A matmul with a bias operand is not a sibling: the merge would drop the
  // bias. The same pair without a bias merges.
  // CHECK-LABEL: func.func @biased_matmuls_not_merged
  // CHECK-COUNT-2: hip.matmul
  // CHECK-NOT:     tensor.extract_slice
  func.func @biased_matmuls_not_merged(%ctx: !hip.context, %x: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %b0 = hip.constant {value = dense<[5.0]> : tensor<1xf32>} : tensor<1xf32>
    %b1 = hip.constant {value = dense<[6.0]> : tensor<1xf32>} : tensor<1xf32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %p = hip.matmul(%ctx) ins(%x, %w0, %b0 : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %q = hip.matmul(%ctx) ins(%x, %w1, %b1 : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    return %p, %q : tensor<4x1xf32>, tensor<4x1xf32>
  }

  // CHECK-LABEL: func.func @unbiased_pair_merges
  // CHECK:         hip.matmul
  // CHECK-NOT:     hip.matmul
  // CHECK:         tensor.extract_slice
  func.func @unbiased_pair_merges(%ctx: !hip.context, %x: tensor<4x2xf32>)
      -> (tensor<4x1xf32>, tensor<4x1xf32>) {
    %w0 = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %w1 = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %e0 = tensor.empty() : tensor<4x1xf32>
    %e1 = tensor.empty() : tensor<4x1xf32>
    %p = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
    %q = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
    return %p, %q : tensor<4x1xf32>, tensor<4x1xf32>
  }
}
