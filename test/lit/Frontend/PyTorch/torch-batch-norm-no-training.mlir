// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @bn
// CHECK: hip.batch_norm
// CHECK-NOT: torch.
func.func @bn(%x: !torch.vtensor<[2,4,3,3],f32>, %w: !torch.vtensor<[4],f32>, %b: !torch.vtensor<[4],f32>, %m: !torch.vtensor<[4],f32>, %v: !torch.vtensor<[4],f32>) -> !torch.vtensor<[2,4,3,3],f32> {
  %mom = torch.constant.float 1.000000e-01
  %eps = torch.constant.float 1.000000e-05
  %r:3 = torch.operator "torch.aten._native_batch_norm_legit_no_training"(%x, %w, %b, %m, %v, %mom, %eps) : (!torch.vtensor<[2,4,3,3],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.float, !torch.float) -> (!torch.vtensor<[2,4,3,3],f32>, !torch.vtensor<[0],f32>, !torch.vtensor<[0],f32>)
  return %r#0 : !torch.vtensor<[2,4,3,3],f32>
}
