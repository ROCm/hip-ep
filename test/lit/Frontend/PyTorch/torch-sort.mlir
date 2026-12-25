// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// sort, argsort, their .stable overloads and topk each map to one hip.top_k.

module {
  // A sort is a hip.top_k over the whole normalized axis: k is the axis
  // extent, also as k_value, descending is largest = true (the default) and
  // sorted stays true.
  // The results are hip.top_k's own, with no hip.reverse.
  // CHECK-LABEL: func.func @sort(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x17821xf32>) -> (tensor<1x17821xf32>, tensor<1x17821xi64>)
  // CHECK: [[K:%.*]] = hip.constant {value = dense<17821> : tensor<i64>} : tensor<i64>
  // CHECK-NEXT: [[VALUES:%.*]] = tensor.empty() : tensor<1x17821xf32>
  // CHECK-NEXT: [[INDICES:%.*]] = tensor.empty() : tensor<1x17821xi64>
  // CHECK-NEXT: [[SORT:%[0-9]+]]:2 = hip.top_k([[CTX]]) ins([[IN]], [[K]] : tensor<1x17821xf32>, tensor<i64>) outs([[VALUES]], [[INDICES]] : tensor<1x17821xf32>, tensor<1x17821xi64>) {axis = 1 : i64, k_value = 17821 : i64} : tensor<1x17821xf32>, tensor<1x17821xi64>
  // CHECK-NEXT: return [[SORT]]#0, [[SORT]]#1 : tensor<1x17821xf32>, tensor<1x17821xi64>
  // CHECK-NOT: torch.
  func.func @sort(%scores: !torch.vtensor<[1,17821],f32>) -> (!torch.vtensor<[1,17821],f32>, !torch.vtensor<[1,17821],si64>) {
    %lastAxis = torch.constant.int -1
    %descending = torch.constant.bool true
    %values, %indices = torch.aten.sort %scores, %lastAxis, %descending : !torch.vtensor<[1,17821],f32>, !torch.int, !torch.bool -> !torch.vtensor<[1,17821],f32>, !torch.vtensor<[1,17821],si64>
    return %values, %indices : !torch.vtensor<[1,17821],f32>, !torch.vtensor<[1,17821],si64>
  }
  // sort.stable arrives as torch.operator and maps like sort; the stable flag
  // is not read, so stable=True maps too. Ascending is largest = false.
  // CHECK-LABEL: func.func @sort_stable_true(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x257xf32>)
  // CHECK: [[SORT:%[0-9]+]]:2 = hip.top_k([[CTX]]) ins([[IN]], {{%[0-9]+}} : tensor<2x257xf32>, tensor<i64>) outs({{%[0-9]+}}, {{%[0-9]+}} : tensor<2x257xf32>, tensor<2x257xi64>) {axis = 1 : i64, k_value = 257 : i64, largest = false} : tensor<2x257xf32>, tensor<2x257xi64>
  // CHECK-NEXT: return [[SORT]]#0, [[SORT]]#1 : tensor<2x257xf32>, tensor<2x257xi64>
  // CHECK-NOT: torch.
  func.func @sort_stable_true(%x: !torch.vtensor<[2,257],f32>) -> (!torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>) {
    %stable = torch.constant.bool true
    %dim = torch.constant.int -1
    %desc = torch.constant.bool false
    %values, %indices = torch.operator "torch.aten.sort.stable"(%x, %stable, %dim, %desc) : (!torch.vtensor<[2,257],f32>, !torch.bool, !torch.int, !torch.bool) -> (!torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>)
    return %values, %indices : !torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>
  }
  // A None stable flag maps the same.
  // CHECK-LABEL: func.func @sort_stable_none(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<3x300xf16>)
  // CHECK: [[SORT:%[0-9]+]]:2 = hip.top_k([[CTX]]) ins([[IN]], {{%[0-9]+}} : tensor<3x300xf16>, tensor<i64>) outs({{%[0-9]+}}, {{%[0-9]+}} : tensor<3x300xf16>, tensor<3x300xi64>) {axis = 1 : i64, k_value = 300 : i64} : tensor<3x300xf16>, tensor<3x300xi64>
  // CHECK-NEXT: return [[SORT]]#0, [[SORT]]#1 : tensor<3x300xf16>, tensor<3x300xi64>
  // CHECK-NOT: torch.
  func.func @sort_stable_none(%x: !torch.vtensor<[3,300],f16>) -> (!torch.vtensor<[3,300],f16>, !torch.vtensor<[3,300],si64>) {
    %stable = torch.constant.none
    %dim = torch.constant.int -1
    %desc = torch.constant.bool true
    %values, %indices = torch.operator "torch.aten.sort.stable"(%x, %stable, %dim, %desc) : (!torch.vtensor<[3,300],f16>, !torch.none, !torch.int, !torch.bool) -> (!torch.vtensor<[3,300],f16>, !torch.vtensor<[3,300],si64>)
    return %values, %indices : !torch.vtensor<[3,300],f16>, !torch.vtensor<[3,300],si64>
  }
  // argsort is the sort's hip.top_k and returns only its indices.
  // CHECK-LABEL: func.func @argsort(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x257xf32>) -> tensor<2x257xi64>
  // CHECK: [[SORT:%[0-9]+]]:2 = hip.top_k([[CTX]]) ins([[IN]], {{%[0-9]+}} : tensor<2x257xf32>, tensor<i64>) outs({{%[0-9]+}}, {{%[0-9]+}} : tensor<2x257xf32>, tensor<2x257xi64>) {axis = 1 : i64, k_value = 257 : i64, largest = false} : tensor<2x257xf32>, tensor<2x257xi64>
  // CHECK-NEXT: return [[SORT]]#1 : tensor<2x257xi64>
  // CHECK-NOT: torch.
  func.func @argsort(%x: !torch.vtensor<[2,257],f32>) -> !torch.vtensor<[2,257],si64> {
    %dim = torch.constant.int -1
    %desc = torch.constant.bool false
    %r = torch.aten.argsort %x, %dim, %desc : !torch.vtensor<[2,257],f32>, !torch.int, !torch.bool -> !torch.vtensor<[2,257],si64>
    return %r : !torch.vtensor<[2,257],si64>
  }
  // argsort.stable likewise returns only the indices.
  // CHECK-LABEL: func.func @argsort_stable(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x257xf32>) -> tensor<2x257xi64>
  // CHECK: [[SORT:%[0-9]+]]:2 = hip.top_k([[CTX]]) ins([[IN]], {{%[0-9]+}} : tensor<2x257xf32>, tensor<i64>) outs({{%[0-9]+}}, {{%[0-9]+}} : tensor<2x257xf32>, tensor<2x257xi64>) {axis = 1 : i64, k_value = 257 : i64} : tensor<2x257xf32>, tensor<2x257xi64>
  // CHECK-NEXT: return [[SORT]]#1 : tensor<2x257xi64>
  // CHECK-NOT: torch.
  func.func @argsort_stable(%x: !torch.vtensor<[2,257],f32>) -> !torch.vtensor<[2,257],si64> {
    %stable = torch.constant.bool false
    %dim = torch.constant.int -1
    %desc = torch.constant.bool true
    %r = torch.operator "torch.aten.argsort.stable"(%x, %stable, %dim, %desc) : (!torch.vtensor<[2,257],f32>, !torch.bool, !torch.int, !torch.bool) -> !torch.vtensor<[2,257],si64>
    return %r : !torch.vtensor<[2,257],si64>
  }
  // A dynamic axis builds k at run time from its tensor.dim, which also sizes
  // the results on that axis, and sets no k_value; the other dynamic extents
  // come from the input.
  // CHECK-LABEL: func.func @sort_dynamic(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<?x?xf32>)
  // CHECK: [[AXIS:%.*]] = arith.constant 1 : index
  // CHECK-NEXT: [[EXTENT:%.*]] = tensor.dim [[IN]], [[AXIS]] : tensor<?x?xf32>
  // CHECK-NEXT: [[EXTENT64:%.*]] = arith.index_cast [[EXTENT]] : index to i64
  // CHECK-NEXT: [[K:%.*]] = tensor.from_elements [[EXTENT64]] : tensor<i64>
  // CHECK-NEXT: [[ROW_AXIS0:%.*]] = arith.constant 0 : index
  // CHECK-NEXT: [[ROWS0:%.*]] = tensor.dim [[IN]], [[ROW_AXIS0]] : tensor<?x?xf32>
  // CHECK-NEXT: [[VALUES:%.*]] = tensor.empty([[ROWS0]], [[EXTENT]]) : tensor<?x?xf32>
  // CHECK-NEXT: [[ROW_AXIS1:%.*]] = arith.constant 0 : index
  // CHECK-NEXT: [[ROWS1:%.*]] = tensor.dim [[IN]], [[ROW_AXIS1]] : tensor<?x?xf32>
  // CHECK-NEXT: [[INDICES:%.*]] = tensor.empty([[ROWS1]], [[EXTENT]]) : tensor<?x?xi64>
  // CHECK-NEXT: [[SORT:%[0-9]+]]:2 = hip.top_k([[CTX]]) ins([[IN]], [[K]] : tensor<?x?xf32>, tensor<i64>) outs([[VALUES]], [[INDICES]] : tensor<?x?xf32>, tensor<?x?xi64>) {axis = 1 : i64, largest = false} : tensor<?x?xf32>, tensor<?x?xi64>
  // CHECK-NEXT: return [[SORT]]#0, [[SORT]]#1 : tensor<?x?xf32>, tensor<?x?xi64>
  // CHECK-NOT: torch.
  func.func @sort_dynamic(%x: !torch.vtensor<[?,?],f32>) -> (!torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],si64>) {
    %dim = torch.constant.int -1
    %descending = torch.constant.bool false
    %values, %indices = torch.aten.sort %x, %dim, %descending : !torch.vtensor<[?,?],f32>, !torch.int, !torch.bool -> !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],si64>
    return %values, %indices : !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],si64>
  }
  // topk maps k, dim, largest and sorted as given: a partial k on a middle
  // axis, both flags off their default.
  // CHECK-LABEL: func.func @topk_partial(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x300x3xf32>) -> (tensor<2x5x3xf32>, tensor<2x5x3xi64>)
  // CHECK: [[K:%.*]] = hip.constant {value = dense<5> : tensor<i64>} : tensor<i64>
  // CHECK-NEXT: [[VALUES:%.*]] = tensor.empty() : tensor<2x5x3xf32>
  // CHECK-NEXT: [[INDICES:%.*]] = tensor.empty() : tensor<2x5x3xi64>
  // CHECK-NEXT: [[TOPK:%[0-9]+]]:2 = hip.top_k([[CTX]]) ins([[IN]], [[K]] : tensor<2x300x3xf32>, tensor<i64>) outs([[VALUES]], [[INDICES]] : tensor<2x5x3xf32>, tensor<2x5x3xi64>) {axis = 1 : i64, k_value = 5 : i64, largest = false, sorted = false} : tensor<2x5x3xf32>, tensor<2x5x3xi64>
  // CHECK-NEXT: return [[TOPK]]#0, [[TOPK]]#1 : tensor<2x5x3xf32>, tensor<2x5x3xi64>
  // CHECK-NOT: torch.
  func.func @topk_partial(%x: !torch.vtensor<[2,300,3],f32>) -> (!torch.vtensor<[2,5,3],f32>, !torch.vtensor<[2,5,3],si64>) {
    %k = torch.constant.int 5
    %dim = torch.constant.int 1
    %largest = torch.constant.bool false
    %sorted = torch.constant.bool false
    %values, %indices = torch.aten.topk %x, %k, %dim, %largest, %sorted : !torch.vtensor<[2,300,3],f32>, !torch.int, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[2,5,3],f32>, !torch.vtensor<[2,5,3],si64>
    return %values, %indices : !torch.vtensor<[2,5,3],f32>, !torch.vtensor<[2,5,3],si64>
  }
}
