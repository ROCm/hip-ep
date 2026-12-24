// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// bf16 subtraction lowers like the other bf16 binary ops; whether the runtime
// has a kernel for it is the runtime's concern, not the frontend's.
// CHECK-LABEL: func.func @main
// CHECK: hip.sub(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x3xbf16>, tensor<3xbf16>) outs(%{{.*}} : tensor<2x3xbf16>) : tensor<2x3xbf16>
// CHECK-NOT: torch.
module {
  func.func @main(%x: !torch.vtensor<[2,3],bf16>, %y: !torch.vtensor<[3],bf16>) -> !torch.vtensor<[2,3],bf16> {
    %one = torch.constant.int 1
    %sub = torch.aten.sub.Tensor %x, %y, %one : !torch.vtensor<[2,3],bf16>, !torch.vtensor<[3],bf16>, !torch.int -> !torch.vtensor<[2,3],bf16>
    return %sub : !torch.vtensor<[2,3],bf16>
  }
}
