// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A cumulative sum of an INT32 tensor has an INT64 result in PyTorch. Position
// ids are counted this way from a token mask. It lowers as the widening cast
// followed by the INT64 scan.

// CHECK-LABEL: func.func @position_ids(
// CHECK: [[WIDE:%.+]] = hip.cast({{.*}}) ins({{.*}} : tensor<1x32xi32>) outs({{.*}} : tensor<1x32xi64>) {{.*}} : tensor<1x32xi64>
// CHECK: hip.cumsum({{.*}}) ins([[WIDE]], {{.*}} : tensor<1x32xi64>, tensor<i64>) outs({{.*}} : tensor<1x32xi64>)
// CHECK-NOT: torch.
module {
  func.func @position_ids(%mask: !torch.vtensor<[1,32],si32>) -> !torch.vtensor<[1,32],si64> {
    %dim = torch.constant.int 1
    %none = torch.constant.none
    %r = torch.aten.cumsum %mask, %dim, %none : !torch.vtensor<[1,32],si32>, !torch.int, !torch.none -> !torch.vtensor<[1,32],si64>
    return %r : !torch.vtensor<[1,32],si64>
  }
}
