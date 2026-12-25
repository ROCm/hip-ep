// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// hip.top_k receives the input geometry and K but no output capacities, so
// results that disagree with them would be written out of bounds.
func.func @short_results(%x: !torch.vtensor<[2,257],f32>) -> (!torch.vtensor<[2,1],f32>, !torch.vtensor<[2,1],si64>) {
  %true = torch.constant.bool true
  %dim = torch.constant.int 1
  %desc = torch.constant.bool false
  // expected-error@+1 {{failed to legalize operation 'torch.operator'}}
  %v, %i = torch.operator "torch.aten.sort.stable"(%x, %true, %dim, %desc) : (!torch.vtensor<[2,257],f32>, !torch.bool, !torch.int, !torch.bool) -> (!torch.vtensor<[2,1],f32>, !torch.vtensor<[2,1],si64>)
  return %v, %i : !torch.vtensor<[2,1],f32>, !torch.vtensor<[2,1],si64>
}

// -----

func.func @topk_k_mismatch(%x: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],si64>) {
  %k = torch.constant.int 4
  %dim = torch.constant.int 1
  %true = torch.constant.bool true
  // expected-error@+1 {{failed to legalize operation 'torch.aten.topk'}}
  %v, %i = torch.aten.topk %x, %k, %dim, %true, %true : !torch.vtensor<[2,8],f32>, !torch.int, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],si64>
  return %v, %i : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],si64>
}
