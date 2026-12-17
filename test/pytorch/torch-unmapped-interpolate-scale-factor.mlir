// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[1,1,4],f32>) -> !torch.vtensor<[1,1,8],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %mode = torch.constant.str "linear"
    %s0 = torch.constant.float 2.0
    %scales = torch.prim.ListConstruct %s0 : (!torch.float) -> !torch.list<float>
    %out = torch.aten.__interpolate.size_list_scale_list %x, %none, %scales, %mode, %false, %none, %false : !torch.vtensor<[1,1,4],f32>, !torch.none, !torch.list<float>, !torch.str, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,1,8],f32>
    return %out : !torch.vtensor<[1,1,8],f32>
  }
}
