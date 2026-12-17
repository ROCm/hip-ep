// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The decomposition of aten.pixel_shuffle (split_dim, permute, collapse)
// lowers to the same transpose perm as the fused op: [0, 1, 4, 2, 5, 3].
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x8x3x5xf32>) -> tensor<1x2x6x10xf32>
// CHECK: [[S1:%.*]] = tensor.expand_shape [[IN]] {{\[\[}}0], [1, 2], [3], [4{{\]\]}} output_shape [1, 2, 4, 3, 5] : tensor<1x8x3x5xf32> into tensor<1x2x4x3x5xf32>
// CHECK: [[S2:%.*]] = tensor.expand_shape [[S1]] {{\[\[}}0], [1], [2, 3], [4], [5{{\]\]}} output_shape [1, 2, 2, 2, 3, 5] : tensor<1x2x4x3x5xf32> into tensor<1x2x2x2x3x5xf32>
// CHECK: [[T:%.*]] = hip.transpose([[CTX]]) ins([[S2]] : tensor<1x2x2x2x3x5xf32>) outs({{.*}} : tensor<1x2x3x2x5x2xf32>) {perm = [0, 1, 4, 2, 5, 3]} : tensor<1x2x3x2x5x2xf32>
// CHECK: [[C1:%.*]] = tensor.collapse_shape [[T]] {{\[\[}}0], [1], [2], [3], [4, 5{{\]\]}} : tensor<1x2x3x2x5x2xf32> into tensor<1x2x3x2x10xf32>
// CHECK: [[C2:%.*]] = tensor.collapse_shape [[C1]] {{\[\[}}0], [1], [2, 3], [4{{\]\]}} : tensor<1x2x3x2x10xf32> into tensor<1x2x6x10xf32>
// CHECK: return [[C2]] : tensor<1x2x6x10xf32>
// CHECK-NOT: torch.

// The form torch-mlir's decomposition of aten.pixel_shuffle produces.
module {
  func.func @main(%a: !torch.vtensor<[1,8,3,5],f32>) -> !torch.vtensor<[1,2,6,10],f32> {
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %three = torch.constant.int 3
    %four = torch.constant.int 4
    %five = torch.constant.int 5
    %s1 = torch.prims.split_dim %a, %one, %two : !torch.vtensor<[1,8,3,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,2,4,3,5],f32>
    %s2 = torch.prims.split_dim %s1, %two, %two : !torch.vtensor<[1,2,4,3,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,2,2,2,3,5],f32>
    %p0 = torch.constant.int 0
    %p4 = torch.constant.int 4
    %p2 = torch.constant.int 2
    %p5 = torch.constant.int 5
    %p3 = torch.constant.int 3
    %perm = torch.prim.ListConstruct %p0, %one, %p4, %p2, %p5, %p3 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %t = torch.aten.permute %s2, %perm : !torch.vtensor<[1,2,2,2,3,5],f32>, !torch.list<int> -> !torch.vtensor<[1,2,3,2,5,2],f32>
    %c1 = torch.prims.collapse %t, %four, %five : !torch.vtensor<[1,2,3,2,5,2],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,2,3,2,10],f32>
    %c2 = torch.prims.collapse %c1, %two, %three : !torch.vtensor<[1,2,3,2,10],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,2,6,10],f32>
    return %c2 : !torch.vtensor<[1,2,6,10],f32>
  }
}
