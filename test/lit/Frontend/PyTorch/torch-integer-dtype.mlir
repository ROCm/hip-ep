// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// An explicit integer dtype operand is compared with the Torch result dtype.
// The converted element type is signless, and asking torch-mlir for the scalar
// type of a signless integer aborts the compiler, so these valid graphs must
// lower instead of crashing.

module {
  // dtype 4 is torch.int64.
  // CHECK-LABEL: func.func @empty_int64(
  // CHECK: tensor.empty() : tensor<2x3xi64>
  // CHECK-NOT: torch.
  func.func @empty_int64() -> !torch.vtensor<[2,3],si64> {
    %two = torch.constant.int 2
    %three = torch.constant.int 3
    %size = torch.prim.ListConstruct %two, %three : (!torch.int, !torch.int) -> !torch.list<int>
    %dtype = torch.constant.int 4
    %none = torch.constant.none
    %device = torch.constant.device "cuda"
    %false = torch.constant.bool false
    %r = torch.aten.empty.memory_format %size, %dtype, %none, %device, %false, %none : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool, !torch.none -> !torch.vtensor<[2,3],si64>
    return %r : !torch.vtensor<[2,3],si64>
  }
}

// -----

module {
  // dtype 3 is torch.int32.
  // CHECK-LABEL: func.func @empty_int32(
  // CHECK: tensor.empty() : tensor<4xi32>
  // CHECK-NOT: torch.
  func.func @empty_int32() -> !torch.vtensor<[4],si32> {
    %four = torch.constant.int 4
    %size = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
    %dtype = torch.constant.int 3
    %none = torch.constant.none
    %device = torch.constant.device "cuda"
    %false = torch.constant.bool false
    %r = torch.aten.empty.memory_format %size, %dtype, %none, %device, %false, %none : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool, !torch.none -> !torch.vtensor<[4],si32>
    return %r : !torch.vtensor<[4],si32>
  }
}

// -----

module {
  // CHECK-LABEL: func.func @cumsum_int64(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xi64>) -> tensor<2x3xi64>
  // CHECK: [[OUT:%.*]] = hip.cumsum([[CTX]]) ins([[IN]], {{.*}} : tensor<2x3xi64>, tensor<i64>) outs({{.*}} : tensor<2x3xi64>)
  // CHECK: return [[OUT]] : tensor<2x3xi64>
  // CHECK-NOT: torch.
  func.func @cumsum_int64(%x: !torch.vtensor<[2,3],si64>) -> !torch.vtensor<[2,3],si64> {
    %dim = torch.constant.int 1
    %dtype = torch.constant.int 4
    %r = torch.aten.cumsum %x, %dim, %dtype : !torch.vtensor<[2,3],si64>, !torch.int, !torch.int -> !torch.vtensor<[2,3],si64>
    return %r : !torch.vtensor<[2,3],si64>
  }
}
