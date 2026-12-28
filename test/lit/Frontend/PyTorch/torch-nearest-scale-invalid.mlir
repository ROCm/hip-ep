// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// Only a nearest resize by exactly two is lowered; other scales must fail to
// legalize instead of silently resizing with the wrong coordinates.

module {
  func.func @scale_three(%input: !torch.vtensor<[1,1,2,3],f32>) -> !torch.vtensor<[1,1,6,9],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %nearest = torch.constant.str "nearest"
    %three = torch.constant.float 3.000000e+00
    %scales = torch.prim.ListConstruct %three, %three : (!torch.float, !torch.float) -> !torch.list<float>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.__interpolate.size_list_scale_list'}}
    %resized = torch.aten.__interpolate.size_list_scale_list %input, %none, %scales, %nearest, %none, %none, %false : !torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,6,9],f32>
    return %resized : !torch.vtensor<[1,1,6,9],f32>
  }
}
