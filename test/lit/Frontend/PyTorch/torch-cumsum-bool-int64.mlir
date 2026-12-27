// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// PyTorch gives the cumulative sum of a Boolean tensor an INT64 result, the
// count of true elements so far, when no dtype is given. It lowers as the
// conversion to 0 and 1 followed by the INT64 scan, like the FP32 form.

// CHECK-LABEL: func.func @count_true(
// CHECK-DAG: [[ONE:%.+]] = hip.constant {value = dense<1> : tensor<i64>} : tensor<i64>
// CHECK-DAG: [[ZERO:%.+]] = hip.constant {value = dense<0> : tensor<i64>} : tensor<i64>
// CHECK: [[BITS:%.+]] = hip.where({{.*}}) ins({{.*}}, [[ONE]], [[ZERO]] : tensor<1x32xi1>, tensor<i64>, tensor<i64>) outs({{.*}} : tensor<1x32xi64>)
// CHECK: hip.cumsum({{.*}}) ins([[BITS]], {{.*}} : tensor<1x32xi64>, tensor<i64>) outs({{.*}} : tensor<1x32xi64>)
// CHECK-NOT: torch.
module {
  func.func @count_true(%mask: !torch.vtensor<[1,32],i1>) -> !torch.vtensor<[1,32],si64> {
    %dim = torch.constant.int 1
    %none = torch.constant.none
    %r = torch.aten.cumsum %mask, %dim, %none : !torch.vtensor<[1,32],i1>, !torch.int, !torch.none -> !torch.vtensor<[1,32],si64>
    return %r : !torch.vtensor<[1,32],si64>
  }
}
