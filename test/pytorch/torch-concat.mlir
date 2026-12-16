// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @neg_dim(%a: !torch.vtensor<[2,3],f32>, %b: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,6],f32> {
    %dim = torch.constant.int -1
    %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) -> !torch.list<vtensor>
    %out = torch.operator "torch.aten.concat"(%list, %dim) : (!torch.list<vtensor>, !torch.int) -> !torch.vtensor<[2,6],f32>
    return %out : !torch.vtensor<[2,6],f32>
  }
  func.func @unprefixed(%a: !torch.vtensor<[2,3],f32>, %b: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[4,3],f32> {
    %dim = torch.constant.int 0
    %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) -> !torch.list<vtensor>
    %out = torch.operator "aten.concat"(%list, %dim) : (!torch.list<vtensor>, !torch.int) -> !torch.vtensor<[4,3],f32>
    return %out : !torch.vtensor<[4,3],f32>
  }
}
