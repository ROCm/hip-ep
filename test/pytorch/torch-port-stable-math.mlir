// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[8],f32>, %y: !torch.vtensor<[8],f32>) -> (!torch.vtensor<[8],f32>, !torch.vtensor<[8],i1>) {
    %zero = torch.constant.float 0.00001
    %one = torch.constant.float 1.0
    %twenty = torch.constant.float 20.0
    %true = torch.constant.bool true
    %log = torch.aten.log1p %x : !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
    %sum = torch.aten.logaddexp %log, %y : !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
    %sum2 = torch.aten.logaddexp2 %log, %y : !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
    %softplus = torch.aten.softplus %sum, %one, %twenty : !torch.vtensor<[8],f32>, !torch.float, !torch.float -> !torch.vtensor<[8],f32>
    %comparison = torch.aten.isclose %softplus, %sum2, %zero, %zero, %true : !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32>, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[8],i1>
    return %softplus, %comparison : !torch.vtensor<[8],f32>, !torch.vtensor<[8],i1>
  }
}
