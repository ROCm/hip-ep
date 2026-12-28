// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The lowering must accept valid Torch graphs, not only reject invalid ones.
// These cases cover what it registers: tensor signatures and the integer,
// boolean, None and list constants. The negative tests alone would stay green
// if every graph were rejected.

// A value tensor becomes a builtin tensor and the graph gains !hip.context.
// CHECK-LABEL: func.func @signature
// CHECK-SAME: (%{{.*}}: !hip.context, %[[IN:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: return %[[IN]] : tensor<2x3xf32>
func.func @signature(%arg0: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  return %arg0 : !torch.vtensor<[2,3],f32>
}

// -----

// Signed integers become signless builtin integers.
// CHECK-LABEL: func.func @signed_integer
// CHECK-SAME: (%{{.*}}: !hip.context, %{{.*}}: tensor<4xi64>) -> tensor<4xi64>
func.func @signed_integer(%arg0: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],si64> {
  return %arg0 : !torch.vtensor<[4],si64>
}

// -----

// Unknown extents become dynamic dimensions.
// CHECK-LABEL: func.func @dynamic
// CHECK-SAME: (%{{.*}}: !hip.context, %{{.*}}: tensor<?x8xf32>) -> tensor<?x8xf32>
func.func @dynamic(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[?,8],f32> {
  return %arg0 : !torch.vtensor<[?,8],f32>
}

// -----

// Scalar and list constants lower to arith and tensor ops; None carries no
// value and disappears.
// CHECK-LABEL: func.func @constants
// CHECK-DAG: %[[INT:.*]] = arith.constant 3 : i64
// CHECK-DAG: arith.constant true
// CHECK-DAG: tensor.from_elements %[[INT]], %[[INT]] : tensor<2xi64>
// CHECK-NOT: torch.
func.func @constants(%arg0: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1],f32> {
  %int3 = torch.constant.int 3
  %true = torch.constant.bool true
  %none = torch.constant.none
  %list = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  return %arg0 : !torch.vtensor<[1],f32>
}
