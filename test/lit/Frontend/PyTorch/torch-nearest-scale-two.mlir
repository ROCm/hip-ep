// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A nearest resize by a literal scale list of two maps to one hip.resize with
// the floor(dst / 2) source coordinate: mode 0 (nearest), asymmetric
// coordinates (1) and the floor nearest mode (2). BF16 is accepted.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.resize([[CTX]]) ins({{.*}} : tensor<1x1x2x3xbf16>) outs({{.*}} : tensor<1x1x4x6xbf16>) {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x1x4x6xbf16>
// CHECK: return {{.*}} : tensor<1x1x4x6xbf16>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[1,1,2,3],bf16>) -> !torch.vtensor<[1,1,4,6],bf16> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %nearest = torch.constant.str "nearest"
    %two = torch.constant.float 2.000000e+00
    %scales = torch.prim.ListConstruct %two, %two : (!torch.float, !torch.float) -> !torch.list<float>
    %resized = torch.aten.__interpolate.size_list_scale_list %input, %none, %scales, %nearest, %none, %none, %false : !torch.vtensor<[1,1,2,3],bf16>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,4,6],bf16>
    return %resized : !torch.vtensor<[1,1,4,6],bf16>
  }
}
