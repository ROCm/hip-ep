// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%x: !torch.vtensor<[2,3],f32>, %y: !torch.vtensor<[3],f32>) -> (!torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],f32>) {
    %lo = torch.constant.float -1.000000e+00
    %hi = torch.constant.float 1.000000e+00
    %eq = torch.aten.eq.Tensor %x, %y : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],i1>
    %le = torch.aten.le.Tensor %x, %y : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],i1>
    %gt = torch.aten.gt.Tensor %x, %y : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],i1>
    %clamped = torch.aten.hardtanh %x, %lo, %hi : !torch.vtensor<[2,3],f32>, !torch.float, !torch.float -> !torch.vtensor<[2,3],f32>
    %ceil = torch.aten.ceil %clamped : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %inv = torch.aten.reciprocal %ceil : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    return %eq, %le, %gt, %inv : !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],f32>
  }
}
