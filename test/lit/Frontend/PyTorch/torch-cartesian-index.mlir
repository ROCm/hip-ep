// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,6],f32> {
    %cpu = torch.constant.device "cpu"
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %six = torch.constant.int 6
    %float = torch.constant.int 6
    %long = torch.constant.int 4
    %half = torch.constant.float 5.000000e-01
    %false = torch.constant.bool false
    %none = torch.constant.none
    %rows = torch.aten.arange.start_step %zero, %two, %one, %none, %zero, %cpu, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[2],si64>
    %row_index = torch.aten.unsqueeze %rows, %one : !torch.vtensor<[2],si64>, !torch.int -> !torch.vtensor<[2,1],si64>
    %columns = torch.aten.arange.start_step %zero, %six, %one, %none, %zero, %cpu, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[6],si64>
    %float_cols = torch.aten.to.dtype %columns, %float, %false, %false, %none : !torch.vtensor<[6],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[6],f32>
    %scaled = torch.aten.mul.Scalar %float_cols, %half : !torch.vtensor<[6],f32>, !torch.float -> !torch.vtensor<[6],f32>
    %column_index = torch.aten.to.dtype %scaled, %long, %false, %false, %none : !torch.vtensor<[6],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[6],si64>
    %list = torch.prim.ListConstruct %row_index, %column_index : (!torch.vtensor<[2,1],si64>, !torch.vtensor<[6],si64>) -> !torch.list<vtensor>
    %result = torch.aten.index.Tensor_hacked_twin %input, %list : !torch.vtensor<[2,3],f32>, !torch.list<vtensor> -> !torch.vtensor<[2,6],f32>
    return %result : !torch.vtensor<[2,6],f32>
  }
}
