// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[1,1,3],f32>) -> !torch.vtensor<[1,1,4],f32> {
    %align = torch.constant.bool false
    %n = torch.constant.int 4
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %f = torch.constant.float 1.5
    %scales = torch.prim.ListConstruct %f : (!torch.float) -> !torch.list<float>
    %out = torch.operator "aten.upsample_linear1d.vec"(%x, %size, %align, %scales) : (!torch.vtensor<[1,1,3],f32>, !torch.list<int>, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,1,4],f32>
    return %out : !torch.vtensor<[1,1,4],f32>
  }
}
