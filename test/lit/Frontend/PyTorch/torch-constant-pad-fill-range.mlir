// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics | FileCheck %s

// PyTorch rejects a finite pad value beyond the element type's range rather
// than padding with infinity, so such a pad stays unlowered. The largest
// finite value and an explicit infinity still lower.

module {
  func.func @fp16_float_overflow(%x: !torch.vtensor<[4],f16>) -> !torch.vtensor<[6],f16> {
    %one = torch.constant.int 1
    %pads = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %fill = torch.constant.float 7.000000e+04
    // expected-error@+1 {{failed to legalize operation 'torch.aten.constant_pad_nd'}}
    %r = torch.aten.constant_pad_nd %x, %pads, %fill : !torch.vtensor<[4],f16>, !torch.list<int>, !torch.float -> !torch.vtensor<[6],f16>
    return %r : !torch.vtensor<[6],f16>
  }
}

// -----

module {
  func.func @fp16_int_overflow(%x: !torch.vtensor<[4],f16>) -> !torch.vtensor<[6],f16> {
    %one = torch.constant.int 1
    %pads = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %fill = torch.constant.int -70000
    // expected-error@+1 {{failed to legalize operation 'torch.aten.constant_pad_nd'}}
    %r = torch.aten.constant_pad_nd %x, %pads, %fill : !torch.vtensor<[4],f16>, !torch.list<int>, !torch.int -> !torch.vtensor<[6],f16>
    return %r : !torch.vtensor<[6],f16>
  }
}

// -----

// CHECK-LABEL: func.func @fp16_in_range(
// CHECK: hip.pad({{.*}}static_constant_value = 6.550400e+04 : f16
// CHECK: hip.pad({{.*}}static_constant_value = 0xFC00 : f16
// CHECK-NOT: torch.aten
module {
  func.func @fp16_in_range(%x: !torch.vtensor<[4],f16>) -> !torch.vtensor<[8],f16> {
    %one = torch.constant.int 1
    %pads = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %largest = torch.constant.int 65504
    %p = torch.aten.constant_pad_nd %x, %pads, %largest : !torch.vtensor<[4],f16>, !torch.list<int>, !torch.int -> !torch.vtensor<[6],f16>
    %ninf = torch.constant.float 0xFFF0000000000000
    %r = torch.aten.constant_pad_nd %p, %pads, %ninf : !torch.vtensor<[6],f16>, !torch.list<int>, !torch.float -> !torch.vtensor<[8],f16>
    return %r : !torch.vtensor<[8],f16>
  }
}
