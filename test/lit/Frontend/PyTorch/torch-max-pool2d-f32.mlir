// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// An FP32 max pool pools the FP32 tensor. Its NaN marker stays FP16, the type
// the comparison kernel has, and only the NaN written back is FP32.
// The pool kernel starts an FP32 maximum at -FLT_MAX, so the marker also
// records -inf: 2 marks NaN, 0 marks -inf and 1 any other value. A window whose
// marker maximum is 0 holds only -inf and must stay -inf as in PyTorch.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: [[POOLED:%.*]] = hip.pool([[CTX]]) ins({{.*}} : tensor<1x2x6x6xf32>) outs({{.*}} : tensor<1x2x3x3xf32>) {ceil_mode = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x2x3x3xf32>
// CHECK: [[ISNAN:%.*]] = hip.isnan([[CTX]]) ins({{.*}} : tensor<1x2x6x6xf32>) outs({{.*}} : tensor<1x2x6x6xi1>) : tensor<1x2x6x6xi1>
// CHECK-DAG: [[ZERO:%.*]] = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
// CHECK-DAG: [[ONE:%.*]] = hip.constant {value = dense<1.000000e+00> : tensor<f16>} : tensor<f16>
// CHECK-DAG: [[TWO:%.*]] = hip.constant {value = dense<2.000000e+00> : tensor<f16>} : tensor<f16>
// CHECK-DAG: [[NEGINF:%.*]] = hip.constant {value = dense<0xFF800000> : tensor<f32>} : tensor<f32>
// CHECK: [[ISNEGINF:%.*]] = hip.equal([[CTX]]) ins({{.*}}, [[NEGINF]] : tensor<1x2x6x6xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x6x6xi1>) : tensor<1x2x6x6xi1>
// CHECK: [[FINITE:%.*]] = hip.where([[CTX]]) ins([[ISNEGINF]], [[ZERO]], [[ONE]] : tensor<1x2x6x6xi1>, tensor<f16>, tensor<f16>) outs({{.*}} : tensor<1x2x6x6xf16>) : tensor<1x2x6x6xf16>
// CHECK: [[MARKED:%.*]] = hip.where([[CTX]]) ins([[ISNAN]], [[TWO]], [[FINITE]] : tensor<1x2x6x6xi1>, tensor<f16>, tensor<1x2x6x6xf16>) outs({{.*}} : tensor<1x2x6x6xf16>) : tensor<1x2x6x6xf16>
// CHECK: [[MARKER:%.*]] = hip.pool([[CTX]]) ins([[MARKED]] : tensor<1x2x6x6xf16>) outs({{.*}} : tensor<1x2x3x3xf16>)
// CHECK: [[ANYNAN:%.*]] = hip.less([[CTX]]) ins([[ONE]], [[MARKER]] : tensor<f16>, tensor<1x2x3x3xf16>) outs({{.*}} : tensor<1x2x3x3xi1>) : tensor<1x2x3x3xi1>
// CHECK: [[ALLNEGINF:%.*]] = hip.less([[CTX]]) ins([[MARKER]], [[ONE]] : tensor<1x2x3x3xf16>, tensor<f16>) outs({{.*}} : tensor<1x2x3x3xi1>) : tensor<1x2x3x3xi1>
// CHECK: [[KEPT:%.*]] = hip.where([[CTX]]) ins([[ALLNEGINF]], [[NEGINF]], [[POOLED]] : tensor<1x2x3x3xi1>, tensor<f32>, tensor<1x2x3x3xf32>) outs({{.*}} : tensor<1x2x3x3xf32>) : tensor<1x2x3x3xf32>
// CHECK: [[NAN:%.*]] = hip.constant {value = dense<0x7FC00000> : tensor<f32>} : tensor<f32>
// CHECK: [[OUT:%.*]] = hip.where([[CTX]]) ins([[ANYNAN]], [[NAN]], [[KEPT]] : tensor<1x2x3x3xi1>, tensor<f32>, tensor<1x2x3x3xf32>) outs({{.*}} : tensor<1x2x3x3xf32>) : tensor<1x2x3x3xf32>
// CHECK: return [[OUT]] : tensor<1x2x3x3xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[1,2,6,6],f32>) -> !torch.vtensor<[1,2,3,3],f32> {
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %kernel = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %stride = torch.prim.ListConstruct : () -> !torch.list<int>
    %pad = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    %dilation = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %result = torch.aten.max_pool2d %input, %kernel, %stride, %pad, %dilation, %false : !torch.vtensor<[1,2,6,6],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,2,3,3],f32>
    return %result : !torch.vtensor<[1,2,3,3],f32>
  }
}
