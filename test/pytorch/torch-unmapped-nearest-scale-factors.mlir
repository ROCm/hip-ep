// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[1,1,2,3],f32>) -> !torch.vtensor<[1,1,4,6],f32> {
    %none = torch.constant.none
    %s0 = torch.constant.float 2.0
    %s1 = torch.constant.float 2.0
    %scales = torch.prim.ListConstruct %s0, %s1 : (!torch.float, !torch.float) -> !torch.list<float>
    %out = torch.aten.upsample_nearest2d.vec %x, %none, %scales : !torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.list<float> -> !torch.vtensor<[1,1,4,6],f32>
    return %out : !torch.vtensor<[1,1,4,6],f32>
  }
}
