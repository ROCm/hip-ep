// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%data: !torch.vtensor<[2,4,6],f32>, %rows: !torch.vtensor<[2,1],si32>, %cols: !torch.vtensor<[1,3],si64>) -> (!torch.vtensor<[2,2,3],f32>, !torch.vtensor<[2,3,6],f32>) {
    %none = torch.constant.none
    %batched = torch.prim.ListConstruct %none, %rows, %cols : (!torch.none, !torch.vtensor<[2,1],si32>, !torch.vtensor<[1,3],si64>) -> !torch.list<optional<vtensor>>
    %keep_batch = torch.aten.index.Tensor %data, %batched : !torch.vtensor<[2,4,6],f32>, !torch.list<optional<vtensor>> -> !torch.vtensor<[2,2,3],f32>
    %leading = torch.prim.ListConstruct %rows, %cols : (!torch.vtensor<[2,1],si32>, !torch.vtensor<[1,3],si64>) -> !torch.list<vtensor>
    %keep_slice = torch.aten.index.Tensor_hacked_twin %data, %leading : !torch.vtensor<[2,4,6],f32>, !torch.list<vtensor> -> !torch.vtensor<[2,3,6],f32>
    return %keep_batch, %keep_slice : !torch.vtensor<[2,2,3],f32>, !torch.vtensor<[2,3,6],f32>
  }
}
