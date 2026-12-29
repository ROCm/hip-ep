// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// SDPA forms the lowering does not support must fail to legalize, not miscompile.

module {
  func.func @causal_with_mask(%q: !torch.vtensor<[1,2,3,4],f32>, %k: !torch.vtensor<[1,2,3,4],f32>, %v: !torch.vtensor<[1,2,3,4],f32>, %mask: !torch.vtensor<[3,3],i1>) -> !torch.vtensor<[1,2,3,4],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %true = torch.constant.bool true
    %dropout = torch.constant.float 0.0
    // expected-error@+1 {{failed to legalize operation 'torch.aten.scaled_dot_product_attention'}}
    %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %mask, %dropout, %true, %none, %false : !torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[3,3],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,2,3,4],f32>
    return %out : !torch.vtensor<[1,2,3,4],f32>
  }
}

// -----

// Grouped-query attention (fewer key/value heads) is not lowered.
module {
  func.func @gqa(%q: !torch.vtensor<[1,2,3,4],f32>, %k: !torch.vtensor<[1,1,3,4],f32>, %v: !torch.vtensor<[1,1,3,4],f32>) -> !torch.vtensor<[1,2,3,4],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %true = torch.constant.bool true
    %dropout = torch.constant.float 0.0
    // expected-error@+1 {{failed to legalize operation 'torch.aten.scaled_dot_product_attention'}}
    %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %none, %dropout, %false, %none, %true : !torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[1,1,3,4],f32>, !torch.vtensor<[1,1,3,4],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,2,3,4],f32>
    return %out : !torch.vtensor<[1,2,3,4],f32>
  }
}
