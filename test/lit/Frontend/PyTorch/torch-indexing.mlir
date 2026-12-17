// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%table: !torch.vtensor<[3,2],f32>, %indices: !torch.vtensor<[4],si64>, %image: !torch.vtensor<[1,1,2,3],f32>) -> (!torch.vtensor<[4,2],f32>, !torch.vtensor<[1,1,82,2],f32>) {
    %rows = torch.prim.ListConstruct %indices : (!torch.vtensor<[4],si64>) -> !torch.list<vtensor>
    %lookup = torch.aten.index.Tensor_hacked_twin %table, %rows : !torch.vtensor<[3,2],f32>, !torch.list<vtensor> -> !torch.vtensor<[4,2],f32>
    %height = torch.constant.int 82
    %width = torch.constant.int 2
    %size = torch.prim.ListConstruct %height, %width : (!torch.int, !torch.int) -> !torch.list<int>
    %none = torch.constant.none
    %mode = torch.constant.str "nearest"
    %false = torch.constant.bool false
    %resized = torch.aten.__interpolate.size_list_scale_list %image, %size, %none, %mode, %none, %none, %false : !torch.vtensor<[1,1,2,3],f32>, !torch.list<int>, !torch.none, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,82,2],f32>
    return %lookup, %resized : !torch.vtensor<[4,2],f32>, !torch.vtensor<[1,1,82,2],f32>
  }
}
