// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The gather kernel handles FP16 and FP32 data. A literal INT64 table, like
// the position-id buffer of a RoBERTa-style model, whose entries are exact in
// FP32, gathers as an FP32 constant and converts back.

// CHECK-LABEL: func.func @position_lookup(
// CHECK: hip.constant {value = dense<{{.*}}> : tensor<1x4xf32>} : tensor<1x4xf32>
// CHECK: [[G:%.+]] = hip.gather_elements({{.*}}) ins({{.*}} : tensor<1x4xf32>, tensor<1x2xi64>) outs({{.*}} : tensor<1x2xf32>)
// CHECK: hip.cast({{.*}}) ins([[G]] : tensor<1x2xf32>) outs({{.*}} : tensor<1x2xi64>)
// CHECK-NOT: torch.
module {
  func.func @position_lookup(%index: !torch.vtensor<[1,2],si64>) -> !torch.vtensor<[1,2],si64> {
    %table = torch.vtensor.literal(dense<[[0, 1, 2, 3]]> : tensor<1x4xsi64>) : !torch.vtensor<[1,4],si64>
    %dim = torch.constant.int 1
    %false = torch.constant.bool false
    %r = torch.aten.gather %table, %dim, %index, %false : !torch.vtensor<[1,4],si64>, !torch.int, !torch.vtensor<[1,2],si64>, !torch.bool -> !torch.vtensor<[1,2],si64>
    return %r : !torch.vtensor<[1,2],si64>
  }
}
