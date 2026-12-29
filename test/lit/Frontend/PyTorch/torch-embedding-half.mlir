// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The gather kernel moves embedding rows as bytes, so FP16 and BF16 tables
// lower like FP32 ones.

// CHECK-LABEL: func.func @half(
// CHECK: hip.gather({{.*}}) ins({{.*}}, {{.*}} : tensor<1500x16xf16>, tensor<1500xi64>) outs({{.*}} : tensor<1500x16xf16>) : tensor<1500x16xf16>
// CHECK-NOT: torch.
module {
  func.func @half(%weight: !torch.vtensor<[1500,16],f16>, %ids: !torch.vtensor<[1500],si64>) -> !torch.vtensor<[1500,16],f16> {
    %minus_one = torch.constant.int -1
    %false = torch.constant.bool false
    %r = torch.aten.embedding %weight, %ids, %minus_one, %false, %false : !torch.vtensor<[1500,16],f16>, !torch.vtensor<[1500],si64>, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[1500,16],f16>
    return %r : !torch.vtensor<[1500,16],f16>
  }
}

// -----

// CHECK-LABEL: func.func @bfloat(
// CHECK: hip.gather({{.*}}) ins({{.*}}, {{.*}} : tensor<8x4xbf16>, tensor<3xi64>) outs({{.*}} : tensor<3x4xbf16>) : tensor<3x4xbf16>
// CHECK-NOT: torch.
module {
  func.func @bfloat(%weight: !torch.vtensor<[8,4],bf16>, %ids: !torch.vtensor<[3],si64>) -> !torch.vtensor<[3,4],bf16> {
    %minus_one = torch.constant.int -1
    %false = torch.constant.bool false
    %r = torch.aten.embedding %weight, %ids, %minus_one, %false, %false : !torch.vtensor<[8,4],bf16>, !torch.vtensor<[3],si64>, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[3,4],bf16>
    return %r : !torch.vtensor<[3,4],bf16>
  }
}
