// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// Only a range that starts at 0 is folded. This one starts at 1, so the lookup
// must be refused and not read the positions 0 and 1.

module {
  func.func @range_starts_at_one(%input: !torch.vtensor<[2,4],f32>) -> !torch.vtensor<[1,2],f32> {
    %int1 = torch.constant.int 1
    %int3 = torch.constant.int 3
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda"
    %rows = torch.vtensor.literal(dense<0> : tensor<1x1xsi64>) : !torch.vtensor<[1,1],si64>
    %columns = torch.aten.arange.start %int1, %int3, %none, %none, %device, %false : !torch.int, !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[2],si64>
    %list = torch.prim.ListConstruct %rows, %columns : (!torch.vtensor<[1,1],si64>, !torch.vtensor<[2],si64>) -> !torch.list<optional<vtensor>>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index.Tensor'}}
    %result = torch.aten.index.Tensor %input, %list : !torch.vtensor<[2,4],f32>, !torch.list<optional<vtensor>> -> !torch.vtensor<[1,2],f32>
    return %result : !torch.vtensor<[1,2],f32>
  }
}
