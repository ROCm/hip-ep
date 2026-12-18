// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// pixel_shuffle splits the channel axis, transposes the factor axes next to
// the spatial axes and merges them, for any number of leading batch axes.
// Factor one is the identity.


module {
  // CHECK-LABEL: func.func @rank3(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<8x3x5xf32>) -> tensor<2x6x10xf32>
  // CHECK: [[SPLIT:%.*]] = tensor.expand_shape [[IN]] {{\[\[}}0, 1, 2], [3], [4{{\]\]}} output_shape [2, 2, 2, 3, 5] : tensor<8x3x5xf32> into tensor<2x2x2x3x5xf32>
  // CHECK: [[T:%.*]] = hip.transpose([[CTX]]) ins([[SPLIT]] : tensor<2x2x2x3x5xf32>) outs({{.*}} : tensor<2x3x2x5x2xf32>) {perm = [0, 3, 1, 4, 2]} : tensor<2x3x2x5x2xf32>
  // CHECK: [[OUT:%.*]] = tensor.collapse_shape [[T]] {{\[\[}}0], [1, 2], [3, 4{{\]\]}} : tensor<2x3x2x5x2xf32> into tensor<2x6x10xf32>
  // CHECK: return [[OUT]] : tensor<2x6x10xf32>
  // CHECK-NOT: torch.
  func.func @rank3(%a: !torch.vtensor<[8,3,5],f32>) -> !torch.vtensor<[2,6,10],f32> {
    %r = torch.constant.int 2
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[8,3,5],f32>, !torch.int -> !torch.vtensor<[2,6,10],f32>
    return %o : !torch.vtensor<[2,6,10],f32>
  }
  // CHECK-LABEL: func.func @main(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x8x3x5xf16>) -> tensor<1x2x6x10xf16>
  // CHECK: [[SPLIT:%.*]] = tensor.expand_shape [[IN]] {{\[\[}}0], [1, 2, 3], [4], [5{{\]\]}} output_shape [1, 2, 2, 2, 3, 5] : tensor<1x8x3x5xf16> into tensor<1x2x2x2x3x5xf16>
  // CHECK: [[T:%.*]] = hip.transpose([[CTX]]) ins([[SPLIT]] : tensor<1x2x2x2x3x5xf16>) outs({{.*}} : tensor<1x2x3x2x5x2xf16>) {perm = [0, 1, 4, 2, 5, 3]} : tensor<1x2x3x2x5x2xf16>
  // CHECK: [[OUT:%.*]] = tensor.collapse_shape [[T]] {{\[\[}}0], [1], [2, 3], [4, 5{{\]\]}} : tensor<1x2x3x2x5x2xf16> into tensor<1x2x6x10xf16>
  // CHECK: return [[OUT]] : tensor<1x2x6x10xf16>
  // CHECK-NOT: torch.
  func.func @main(%a: !torch.vtensor<[1,8,3,5],f16>) -> !torch.vtensor<[1,2,6,10],f16> {
    %r = torch.constant.int 2
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[1,8,3,5],f16>, !torch.int -> !torch.vtensor<[1,2,6,10],f16>
    return %o : !torch.vtensor<[1,2,6,10],f16>
  }
  // CHECK-LABEL: func.func @lead2(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x1x8x3x5xf32>) -> tensor<2x1x2x6x10xf32>
  // CHECK: [[SPLIT:%.*]] = tensor.expand_shape [[IN]] {{\[\[}}0], [1], [2, 3, 4], [5], [6{{\]\]}} output_shape [2, 1, 2, 2, 2, 3, 5] : tensor<2x1x8x3x5xf32> into tensor<2x1x2x2x2x3x5xf32>
  // CHECK: [[T:%.*]] = hip.transpose([[CTX]]) ins([[SPLIT]] : tensor<2x1x2x2x2x3x5xf32>) outs({{.*}} : tensor<2x1x2x3x2x5x2xf32>) {perm = [0, 1, 2, 5, 3, 6, 4]} : tensor<2x1x2x3x2x5x2xf32>
  // CHECK: [[OUT:%.*]] = tensor.collapse_shape [[T]] {{\[\[}}0], [1], [2], [3, 4], [5, 6{{\]\]}} : tensor<2x1x2x3x2x5x2xf32> into tensor<2x1x2x6x10xf32>
  // CHECK: return [[OUT]] : tensor<2x1x2x6x10xf32>
  // CHECK-NOT: torch.
  func.func @lead2(%a: !torch.vtensor<[2,1,8,3,5],f32>) -> !torch.vtensor<[2,1,2,6,10],f32> {
    %r = torch.constant.int 2
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[2,1,8,3,5],f32>, !torch.int -> !torch.vtensor<[2,1,2,6,10],f32>
    return %o : !torch.vtensor<[2,1,2,6,10],f32>
  }
  // CHECK-LABEL: func.func @identity(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x4x3x5xf32>) -> tensor<1x4x3x5xf32>
  // CHECK-NOT: hip.transpose
  // CHECK: return [[IN]] : tensor<1x4x3x5xf32>
  // CHECK-NOT: torch.
  func.func @identity(%a: !torch.vtensor<[1,4,3,5],f32>) -> !torch.vtensor<[1,4,3,5],f32> {
    %r = torch.constant.int 1
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[1,4,3,5],f32>, !torch.int -> !torch.vtensor<[1,4,3,5],f32>
    return %o : !torch.vtensor<[1,4,3,5],f32>
  }
  // The transpose rank limit is the runtime's: factor one emits no transpose,
  // so a rank-7 input must still legalize.
  // CHECK-LABEL: func.func @identity_rank7(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x1x1x1x1x4x3xf32>) -> tensor<1x1x1x1x1x4x3xf32>
  // CHECK-NOT: hip.transpose
  // CHECK: return [[IN]] : tensor<1x1x1x1x1x4x3xf32>
  // CHECK-NOT: torch.
  func.func @identity_rank7(%a: !torch.vtensor<[1,1,1,1,1,4,3],f32>) -> !torch.vtensor<[1,1,1,1,1,4,3],f32> {
    %r = torch.constant.int 1
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[1,1,1,1,1,4,3],f32>, !torch.int -> !torch.vtensor<[1,1,1,1,1,4,3],f32>
    return %o : !torch.vtensor<[1,1,1,1,1,4,3],f32>
  }
}
