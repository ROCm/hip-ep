// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// bitwise_not on i1 is a logical not.

// CHECK-NOT: torch.
// CHECK-LABEL: func.func @main
// CHECK-SAME: (%{{.*}}: !hip.context, %{{.*}}: tensor<1x17821xi1>) -> tensor<1x17821xi1>
// CHECK: [[INIT:%.*]] = tensor.empty() : tensor<1x17821xi1>
// CHECK: [[R:%.*]] = hip.not(%{{.*}}) ins(%{{.*}} : tensor<1x17821xi1>) outs([[INIT]] : tensor<1x17821xi1>) : tensor<1x17821xi1>
// CHECK: return [[R]] : tensor<1x17821xi1>
// CHECK-NOT: torch.

module {
  func.func @main(%arg0: !torch.vtensor<[1,17821],i1>) -> !torch.vtensor<[1,17821],i1> {
    %0 = torch.aten.bitwise_not %arg0 : !torch.vtensor<[1,17821],i1> -> !torch.vtensor<[1,17821],i1>
    return %0 : !torch.vtensor<[1,17821],i1>
  }
}
