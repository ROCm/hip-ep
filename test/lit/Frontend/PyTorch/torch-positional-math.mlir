// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%data: !torch.vtensor<[2,3],f32>, %mask: !torch.vtensor<[2,3],i1>, %ids: !torch.vtensor<[2,3],si64>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],si64>) {
    %dim0 = torch.constant.int 0
    %last = torch.constant.int -1
    %f32 = torch.constant.int 6
    %none = torch.constant.none
    %false = torch.constant.bool false
    %values, %indices = torch.aten.max.dim %data, %last, %false : !torch.vtensor<[2,3],f32>, !torch.int, !torch.bool -> !torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>
    %mask_scan = torch.aten.cumsum %mask, %dim0, %f32 : !torch.vtensor<[2,3],i1>, !torch.int, !torch.int -> !torch.vtensor<[2,3],f32>
    %id_scan = torch.aten.cumsum %ids, %last, %none : !torch.vtensor<[2,3],si64>, !torch.int, !torch.none -> !torch.vtensor<[2,3],si64>
    return %values, %indices, %mask_scan, %id_scan : !torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],si64>
  }

  func.func @position(%input: !torch.vtensor<[5],f32>, %divisor: !torch.vtensor<[],si64>, %mask: !torch.vtensor<[1,5],i1>) -> !torch.vtensor<[1,5],f32> {
    %floor = torch.constant.str "floor"
    %base = torch.constant.int 20
    %exponent = torch.aten.div.Tensor_mode %input, %divisor, %floor : !torch.vtensor<[5],f32>, !torch.vtensor<[],si64>, !torch.str -> !torch.vtensor<[5],f32>
    %pow = torch.aten.pow.Scalar %base, %exponent : !torch.int, !torch.vtensor<[5],f32> -> !torch.vtensor<[5],f32>
    %selected = torch.aten.where.self %mask, %pow, %input : !torch.vtensor<[1,5],i1>, !torch.vtensor<[5],f32>, !torch.vtensor<[5],f32> -> !torch.vtensor<[1,5],f32>
    return %selected : !torch.vtensor<[1,5],f32>
  }
}
