// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// The group_norm kernel produces only the normalized tensor, so a native group
// norm whose saved mean is used, or whose stated extents disagree with its
// input, must not lower.

module {
  func.func @mean_is_used(%input: !torch.vtensor<[1,4,8],f32>, %weight: !torch.vtensor<[4],f32>, %bias: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,2],f32> {
    %n = torch.constant.int 1
    %c = torch.constant.int 4
    %hxw = torch.constant.int 8
    %groups = torch.constant.int 2
    %eps = torch.constant.float 1.000000e-05
    // expected-error@+1 {{failed to legalize operation 'torch.aten.native_group_norm'}}
    %out, %mean, %rstd = torch.aten.native_group_norm %input, %weight, %bias, %n, %c, %hxw, %groups, %eps : !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.float -> !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[1,2],f32>, !torch.vtensor<[1,2],f32>
    return %mean : !torch.vtensor<[1,2],f32>
  }
}

// -----

module {
  func.func @extents_disagree(%input: !torch.vtensor<[1,4,8],f32>, %weight: !torch.vtensor<[4],f32>, %bias: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,4,8],f32> {
    %n = torch.constant.int 1
    %c = torch.constant.int 4
    %hxw = torch.constant.int 16
    %groups = torch.constant.int 2
    %eps = torch.constant.float 1.000000e-05
    // expected-error@+1 {{failed to legalize operation 'torch.aten.native_group_norm'}}
    %out, %mean, %rstd = torch.aten.native_group_norm %input, %weight, %bias, %n, %c, %hxw, %groups, %eps : !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.float -> !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[1,2],f32>, !torch.vtensor<[1,2],f32>
    return %out : !torch.vtensor<[1,4,8],f32>
  }
}
