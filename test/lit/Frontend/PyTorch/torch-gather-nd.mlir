// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// Several advanced indices need Cartesian coordinates that the existing HIP
// gather cannot take from runtime tensors. The pattern declines with a match
// failure, so the user sees the standard legalization error and the Torch op
// is not rewritten partially.

module {
  func.func @batched(%data: !torch.vtensor<[2,4,6],f32>, %rows: !torch.vtensor<[2,1],si32>, %cols: !torch.vtensor<[1,3],si64>) -> !torch.vtensor<[2,2,3],f32> {
    %none = torch.constant.none
    %batched = torch.prim.ListConstruct %none, %rows, %cols : (!torch.none, !torch.vtensor<[2,1],si32>, !torch.vtensor<[1,3],si64>) -> !torch.list<optional<vtensor>>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index.Tensor'}}
    %keep_batch = torch.aten.index.Tensor %data, %batched : !torch.vtensor<[2,4,6],f32>, !torch.list<optional<vtensor>> -> !torch.vtensor<[2,2,3],f32>
    return %keep_batch : !torch.vtensor<[2,2,3],f32>
  }
}

// -----

module {
  func.func @leading(%data: !torch.vtensor<[2,4,6],f32>, %rows: !torch.vtensor<[2,1],si32>, %cols: !torch.vtensor<[1,3],si64>) -> !torch.vtensor<[2,3,6],f32> {
    %leading = torch.prim.ListConstruct %rows, %cols : (!torch.vtensor<[2,1],si32>, !torch.vtensor<[1,3],si64>) -> !torch.list<vtensor>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index.Tensor_hacked_twin'}}
    %keep_slice = torch.aten.index.Tensor_hacked_twin %data, %leading : !torch.vtensor<[2,4,6],f32>, !torch.list<vtensor> -> !torch.vtensor<[2,3,6],f32>
    return %keep_slice : !torch.vtensor<[2,3,6],f32>
  }
}
