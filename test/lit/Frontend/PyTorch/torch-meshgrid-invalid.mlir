// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// PyTorch knows only "ij" and "xy".
func.func @unknown_indexing(%a: !torch.vtensor<[3],f32>, %b: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3,3],f32> {
  %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>) -> !torch.list<vtensor>
  %word = torch.constant.str "yx"
  // expected-error@+1 {{failed to legalize operation 'torch.aten.meshgrid.indexing'}}
  %grids = torch.aten.meshgrid.indexing %list, %word : !torch.list<vtensor>, !torch.str -> !torch.list<vtensor>
  %g:2 = torch.prim.ListUnpack %grids : !torch.list<vtensor> -> !torch.vtensor<[3,3],f32>, !torch.vtensor<[3,3],f32>
  return %g#0 : !torch.vtensor<[3,3],f32>
}

// -----

func.func @mixed_dtypes(%a: !torch.vtensor<[3],f32>, %b: !torch.vtensor<[3],si64>) -> !torch.vtensor<[3,3],f32> {
  %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[3],f32>, !torch.vtensor<[3],si64>) -> !torch.list<vtensor>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.meshgrid'}}
  %grids = torch.aten.meshgrid %list : !torch.list<vtensor> -> !torch.list<vtensor>
  %g:2 = torch.prim.ListUnpack %grids : !torch.list<vtensor> -> !torch.vtensor<[3,3],f32>, !torch.vtensor<[3,3],si64>
  return %g#0 : !torch.vtensor<[3,3],f32>
}

// -----

func.func @matrix_input(%a: !torch.vtensor<[3,1],f32>, %b: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3,3],f32> {
  %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[3,1],f32>, !torch.vtensor<[3],f32>) -> !torch.list<vtensor>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.meshgrid'}}
  %grids = torch.aten.meshgrid %list : !torch.list<vtensor> -> !torch.list<vtensor>
  %g:2 = torch.prim.ListUnpack %grids : !torch.list<vtensor> -> !torch.vtensor<[3,3],f32>, !torch.vtensor<[3,3],f32>
  return %g#0 : !torch.vtensor<[3,3],f32>
}

// -----

// hip.expand has at most 8 dimensions.
func.func @nine_inputs(%a: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32> {
  %list = torch.prim.ListConstruct %a, %a, %a, %a, %a, %a, %a, %a, %a : (!torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> !torch.list<vtensor>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.meshgrid'}}
  %grids = torch.aten.meshgrid %list : !torch.list<vtensor> -> !torch.list<vtensor>
  %g:9 = torch.prim.ListUnpack %grids : !torch.list<vtensor> -> !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32>, !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32>, !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32>, !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32>, !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32>, !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32>, !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32>, !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32>, !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32>
  return %g#0 : !torch.vtensor<[1,1,1,1,1,1,1,1,1],f32>
}
