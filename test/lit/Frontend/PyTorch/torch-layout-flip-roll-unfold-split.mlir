// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// flip, roll, unfold, prims.squeeze and split_with_sizes with ListUnpack lower
// to hip.reverse, slices plus hip.concat, a window gather plus transpose, and
// views.

module {
  // flip normalizes the negative axis and becomes one hip.reverse.
  // CHECK-LABEL: func.func @flip(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
  // CHECK: [[OUT:%.*]] = hip.reverse([[CTX]]) ins([[IN]] : tensor<2x3x4xf32>) outs({{.*}} : tensor<2x3x4xf32>) {axes = [0, 2]} : tensor<2x3x4xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<2x3x4xf32>
  // CHECK-NOT: torch.
  func.func @flip(%a: !torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[2,3,4],f32> {
    %m1 = torch.constant.int -1
    %zero = torch.constant.int 0
    %dims = torch.prim.ListConstruct %m1, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    %r = torch.aten.flip %a, %dims : !torch.vtensor<[2,3,4],f32>, !torch.list<int> -> !torch.vtensor<[2,3,4],f32>
    return %r : !torch.vtensor<[2,3,4],f32>
  }
  // A multi-axis roll is one slice pair and concat per axis, in axis order.
  // Shifts reduce modulo the extent: -7 on an extent of 5 rolls right by 3.
  // CHECK-LABEL: func.func @roll(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x5xf32>) -> tensor<2x5xf32>
  // CHECK: [[TAIL0:%.*]] = tensor.extract_slice [[IN]][1, 0] [1, 5] [1, 1] : tensor<2x5xf32> to tensor<1x5xf32>
  // CHECK-NEXT: [[HEAD0:%.*]] = tensor.extract_slice [[IN]][0, 0] [1, 5] [1, 1] : tensor<2x5xf32> to tensor<1x5xf32>
  // CHECK-NEXT: [[EMPTY0:%.*]] = tensor.empty() : tensor<2x5xf32>
  // CHECK-NEXT: [[ROW:%.*]] = hip.concat([[CTX]]) ins([[TAIL0]], [[HEAD0]] : tensor<1x5xf32>, tensor<1x5xf32>) outs([[EMPTY0]] : tensor<2x5xf32>) {axis = 0 : i64} : tensor<2x5xf32>
  // CHECK-NEXT: [[TAIL1:%.*]] = tensor.extract_slice [[ROW]][0, 2] [2, 3] [1, 1] : tensor<2x5xf32> to tensor<2x3xf32>
  // CHECK-NEXT: [[HEAD1:%.*]] = tensor.extract_slice [[ROW]][0, 0] [2, 2] [1, 1] : tensor<2x5xf32> to tensor<2x2xf32>
  // CHECK-NEXT: [[EMPTY1:%.*]] = tensor.empty() : tensor<2x5xf32>
  // CHECK-NEXT: [[OUT:%.*]] = hip.concat([[CTX]]) ins([[TAIL1]], [[HEAD1]] : tensor<2x3xf32>, tensor<2x2xf32>) outs([[EMPTY1]] : tensor<2x5xf32>) {axis = 1 : i64} : tensor<2x5xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<2x5xf32>
  // CHECK-NOT: torch.
  func.func @roll(%a: !torch.vtensor<[2,5],f32>) -> !torch.vtensor<[2,5],f32> {
    %s0 = torch.constant.int 1
    %s1 = torch.constant.int -7
    %d0 = torch.constant.int 0
    %d1 = torch.constant.int 1
    %shifts = torch.prim.ListConstruct %s0, %s1 : (!torch.int, !torch.int) -> !torch.list<int>
    %dims = torch.prim.ListConstruct %d0, %d1 : (!torch.int, !torch.int) -> !torch.list<int>
    %r = torch.aten.roll %a, %shifts, %dims : !torch.vtensor<[2,5],f32>, !torch.list<int>, !torch.list<int> -> !torch.vtensor<[2,5],f32>
    return %r : !torch.vtensor<[2,5],f32>
  }
  // Overlapping windows (size 3, step 1) on the leading axis gather
  // [windows, size, cols] with the window indices below, then a transpose moves
  // the window elements last, as torch.unfold orders them.
  // CHECK-LABEL: func.func @unfold(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<5x3xf32>) -> tensor<3x3x3xf32>
  // CHECK: [[INDEX:%.*]] = hip.constant {value = dense<{{\[\[}}0, 1, 2], [1, 2, 3], [2, 3, 4{{\]\]}}> : tensor<3x3xi64>} : tensor<3x3xi64>
  // CHECK-NEXT: [[EMPTY0:%.*]] = tensor.empty() : tensor<3x3x3xf32>
  // CHECK-NEXT: [[GATHER:%.*]] = hip.gather([[CTX]]) ins([[IN]], [[INDEX]] : tensor<5x3xf32>, tensor<3x3xi64>) outs([[EMPTY0]] : tensor<3x3x3xf32>) : tensor<3x3x3xf32>
  // CHECK-NEXT: [[EMPTY1:%.*]] = tensor.empty() : tensor<3x3x3xf32>
  // CHECK-NEXT: [[OUT:%.*]] = hip.transpose([[CTX]]) ins([[GATHER]] : tensor<3x3x3xf32>) outs([[EMPTY1]] : tensor<3x3x3xf32>) {perm = [0, 2, 1]} : tensor<3x3x3xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<3x3x3xf32>
  // CHECK-NOT: torch.
  func.func @unfold(%a: !torch.vtensor<[5,3],f32>) -> !torch.vtensor<[3,3,3],f32> {
    %dim = torch.constant.int 0
    %size = torch.constant.int 3
    %step = torch.constant.int 1
    %r = torch.aten.unfold %a, %dim, %size, %step : !torch.vtensor<[5,3],f32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,3,3],f32>
    return %r : !torch.vtensor<[3,3,3],f32>
  }
  // Unfold has no rank cap of its own: a rank-8 input on a non-last axis
  // gathers and transposes at rank 9.
  // CHECK-LABEL: func.func @unfold_rank8(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x1x1x1x1x1x5x3xf32>) -> tensor<1x1x1x1x1x1x2x3x2xf32>
  // CHECK: [[INDEX:%.*]] = hip.constant {value = dense<{{\[\[}}0, 1], [2, 3{{\]\]}}> : tensor<2x2xi64>} : tensor<2x2xi64>
  // CHECK-NEXT: [[EMPTY0:%.*]] = tensor.empty() : tensor<1x1x1x1x1x1x2x2x3xf32>
  // CHECK-NEXT: [[GATHER:%.*]] = hip.gather([[CTX]]) ins([[IN]], [[INDEX]] : tensor<1x1x1x1x1x1x5x3xf32>, tensor<2x2xi64>) outs([[EMPTY0]] : tensor<1x1x1x1x1x1x2x2x3xf32>) {axis = 6 : i64} : tensor<1x1x1x1x1x1x2x2x3xf32>
  // CHECK-NEXT: [[EMPTY1:%.*]] = tensor.empty() : tensor<1x1x1x1x1x1x2x3x2xf32>
  // CHECK-NEXT: [[OUT:%.*]] = hip.transpose([[CTX]]) ins([[GATHER]] : tensor<1x1x1x1x1x1x2x2x3xf32>) outs([[EMPTY1]] : tensor<1x1x1x1x1x1x2x3x2xf32>) {perm = [0, 1, 2, 3, 4, 5, 6, 8, 7]} : tensor<1x1x1x1x1x1x2x3x2xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<1x1x1x1x1x1x2x3x2xf32>
  // CHECK-NOT: torch.
  func.func @unfold_rank8(%a: !torch.vtensor<[1,1,1,1,1,1,5,3],f32>) -> !torch.vtensor<[1,1,1,1,1,1,2,3,2],f32> {
    %dim = torch.constant.int 6
    %size = torch.constant.int 2
    %step = torch.constant.int 2
    %r = torch.aten.unfold %a, %dim, %size, %step : !torch.vtensor<[1,1,1,1,1,1,5,3],f32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1,1,1,1,1,1,2,3,2],f32>
    return %r : !torch.vtensor<[1,1,1,1,1,1,2,3,2],f32>
  }
  // Abutting windows that tile the axis split it with a reshape instead of a
  // gather; only a non-last axis still needs the transpose.
  // CHECK-LABEL: func.func @unfold_tiled(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<6x3xf32>) -> tensor<3x3x2xf32>
  // CHECK-NOT: hip.gather
  // CHECK: [[SPLIT:%.*]] = tensor.expand_shape [[IN]] {{\[\[}}0, 1], [2{{\]\]}} output_shape [3, 2, 3] : tensor<6x3xf32> into tensor<3x2x3xf32>
  // CHECK-NEXT: [[EMPTY:%.*]] = tensor.empty() : tensor<3x3x2xf32>
  // CHECK-NEXT: [[OUT:%.*]] = hip.transpose([[CTX]]) ins([[SPLIT]] : tensor<3x2x3xf32>) outs([[EMPTY]] : tensor<3x3x2xf32>) {perm = [0, 2, 1]} : tensor<3x3x2xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<3x3x2xf32>
  func.func @unfold_tiled(%a: !torch.vtensor<[6,3],f32>) -> !torch.vtensor<[3,3,2],f32> {
    %dim = torch.constant.int 0
    %size = torch.constant.int 2
    %r = torch.aten.unfold %a, %dim, %size, %size : !torch.vtensor<[6,3],f32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,3,2],f32>
    return %r : !torch.vtensor<[3,3,2],f32>
  }
  // CHECK-LABEL: func.func @unfold_tiled_last(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x6xf32>) -> tensor<2x2x3xf32>
  // CHECK: [[OUT:%.*]] = tensor.expand_shape [[IN]] {{\[\[}}0], [1, 2{{\]\]}} output_shape [2, 2, 3] : tensor<2x6xf32> into tensor<2x2x3xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<2x2x3xf32>
  func.func @unfold_tiled_last(%a: !torch.vtensor<[2,6],f32>) -> !torch.vtensor<[2,2,3],f32> {
    %dim = torch.constant.int -1
    %size = torch.constant.int 3
    %r = torch.aten.unfold %a, %dim, %size, %size : !torch.vtensor<[2,6],f32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,2,3],f32>
    return %r : !torch.vtensor<[2,2,3],f32>
  }
  // prims.squeeze of two singleton axes is one collapse_shape that folds each
  // singleton into its neighbor.
  // CHECK-LABEL: func.func @squeeze(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x3x1x4xf32>) -> tensor<3x4xf32>
  // CHECK: [[OUT:%.*]] = tensor.collapse_shape [[IN]] {{\[\[}}0, 1, 2], [3{{\]\]}} : tensor<1x3x1x4xf32> into tensor<3x4xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<3x4xf32>
  // CHECK-NOT: torch.
  func.func @squeeze(%a: !torch.vtensor<[1,3,1,4],f32>) -> !torch.vtensor<[3,4],f32> {
    %d0 = torch.constant.int 0
    %d2 = torch.constant.int 2
    %dims = torch.prim.ListConstruct %d0, %d2 : (!torch.int, !torch.int) -> !torch.list<int>
    %r = torch.prims.squeeze %a, %dims : !torch.vtensor<[1,3,1,4],f32>, !torch.list<int> -> !torch.vtensor<[3,4],f32>
    return %r : !torch.vtensor<[3,4],f32>
  }
  // split_with_sizes is one slice per size and ListUnpack forwards them.
  // CHECK-LABEL: func.func @split(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x6xf32>) -> (tensor<2x2xf32>, tensor<2x4xf32>)
  // CHECK: [[FIRST:%.*]] = tensor.extract_slice [[IN]][0, 0] [2, 2] [1, 1] : tensor<2x6xf32> to tensor<2x2xf32>
  // CHECK-NEXT: [[SECOND:%.*]] = tensor.extract_slice [[IN]][0, 2] [2, 4] [1, 1] : tensor<2x6xf32> to tensor<2x4xf32>
  // CHECK-NEXT: return [[FIRST]], [[SECOND]] : tensor<2x2xf32>, tensor<2x4xf32>
  // CHECK-NOT: torch.
  func.func @split(%a: !torch.vtensor<[2,6],f32>) -> (!torch.vtensor<[2,2],f32>, !torch.vtensor<[2,4],f32>) {
    %s0 = torch.constant.int 2
    %s1 = torch.constant.int 4
    %dim = torch.constant.int 1
    %sizes = torch.prim.ListConstruct %s0, %s1 : (!torch.int, !torch.int) -> !torch.list<int>
    %l = torch.aten.split_with_sizes %a, %sizes, %dim : !torch.vtensor<[2,6],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor<[?,?],f32>>
    %x, %y = torch.prim.ListUnpack %l : !torch.list<vtensor<[?,?],f32>> -> !torch.vtensor<[2,2],f32>, !torch.vtensor<[2,4],f32>
    return %x, %y : !torch.vtensor<[2,2],f32>, !torch.vtensor<[2,4],f32>
  }
}
