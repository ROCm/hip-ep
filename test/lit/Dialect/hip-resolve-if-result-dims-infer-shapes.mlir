// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// `--hip-resolve-if-result-dims=infer-shapes=true` runs `hip-infer-shapes`
// only for a module that has a `hip.if_result_dim`. A module without one
// must come out unchanged, so a model with no dynamic If output reaches the
// later passes exactly as before.

// RUN: hip-mlir-opt --hip-resolve-if-result-dims=infer-shapes=true --split-input-file %s | FileCheck %s

// No placeholder: the matmul keeps its dynamic init and result.
// CHECK-LABEL: func.func @no_placeholder
// CHECK: %[[E:.*]] = tensor.empty(%{{.*}}, %{{.*}}) : tensor<?x?xf16>
// CHECK: hip.matmul
// CHECK-SAME: outs(%[[E]] : tensor<?x?xf16>) : tensor<?x?xf16>
// CHECK-NOT: tensor.cast
func.func @no_placeholder(%ctx: !hip.context, %a: tensor<2x4xf16>,
                          %b: tensor<4x8xf16>, %dM: index, %dN: index)
    -> tensor<?x?xf16> {
  %e = tensor.empty(%dM, %dN) : tensor<?x?xf16>
  %y = hip.matmul(%ctx)
    ins(%a, %b : tensor<2x4xf16>, tensor<4x8xf16>)
    outs(%e : tensor<?x?xf16>) : tensor<?x?xf16>
  return %y : tensor<?x?xf16>
}

// -----

// With a placeholder, shapes are inferred first (the matmul narrows to its
// static result) and then the placeholder is resolved.
module {
  // CHECK-LABEL: func.func @with_placeholder
  // CHECK: tensor.empty() : tensor<2x8xf16>
  // CHECK-NOT: hip.if_result_dim
  func.func @with_placeholder(%ctx: !hip.context, %c: i1,
      %a: tensor<2x4xf16>, %b: tensor<4x8xf16>, %dM: index, %dN: index,
      %x: tensor<?x?xf32>) -> (tensor<?x?xf16>, tensor<?xf32>) {
    %e = tensor.empty(%dM, %dN) : tensor<?x?xf16>
    %y = hip.matmul(%ctx)
      ins(%a, %b : tensor<2x4xf16>, tensor<4x8xf16>)
      outs(%e : tensor<?x?xf16>) : tensor<?x?xf16>
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @ph_then else @ph_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?xf32>)
        then @ph_then else @ph_else {num_outputs = 1 : i32}
    return %y, %r : tensor<?x?xf16>, tensor<?xf32>
  }

  func.func private @ph_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?xf32> {
    %y = tensor.collapse_shape %x [[0, 1]] : tensor<?x?xf32> into tensor<?xf32>
    return %y : tensor<?xf32>
  }

  func.func private @ph_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?xf32> {
    %shape = arith.constant dense<16> : tensor<1xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<1xi64>) -> tensor<?xf32>
    return %y : tensor<?xf32>
  }
}
