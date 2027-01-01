// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// torch.min(a, b) is torch.minimum(a, b). On integers it is one hip.min.

// T5 relative position bucket: a distance is capped at 15.
// CHECK-LABEL: func.func @t5_position_bucket(
// CHECK-NOT: hip.less
// CHECK: hip.min({{.*}} : tensor<128x128xi64>, tensor<128x128xi64>) outs({{.*}} : tensor<128x128xi64>)
// CHECK-NOT: hip.less
// CHECK: hip.where({{.*}} : tensor<128x128xi1>, tensor<128x128xi64>, tensor<128x128xi64>)
// CHECK-NOT: torch.
func.func @t5_position_bucket(%60: !torch.vtensor<[128,128],si64>, %61: !torch.vtensor<[128,128],i1>) -> !torch.vtensor<[128,128],si64> {
  %int6_114 = torch.constant.int 6
  %none_115 = torch.constant.none
  %none_116 = torch.constant.none
  %none_117 = torch.constant.none
  %false_118 = torch.constant.bool false
  %none_119 = torch.constant.none
  %62 = torch.aten._to_copy %60, %int6_114, %none_115, %none_116, %none_117, %false_118, %none_119 : !torch.vtensor<[128,128],si64>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[128,128],f32>
  %int8_120 = torch.constant.int 8
  %63 = torch.aten.div.Scalar %62, %int8_120 : !torch.vtensor<[128,128],f32>, !torch.int -> !torch.vtensor<[128,128],f32>
  %64 = torch.aten.log %63 : !torch.vtensor<[128,128],f32> -> !torch.vtensor<[128,128],f32>
  %float2.772590e00 = torch.constant.float 2.7725887222397811
  %65 = torch.aten.div.Scalar %64, %float2.772590e00 : !torch.vtensor<[128,128],f32>, !torch.float -> !torch.vtensor<[128,128],f32>
  %int8_121 = torch.constant.int 8
  %66 = torch.aten.mul.Scalar %65, %int8_121 : !torch.vtensor<[128,128],f32>, !torch.int -> !torch.vtensor<[128,128],f32>
  %int4_127 = torch.constant.int 4
  %none_128 = torch.constant.none
  %none_129 = torch.constant.none
  %none_130 = torch.constant.none
  %false_131 = torch.constant.bool false
  %none_132 = torch.constant.none
  %67 = torch.aten._to_copy %66, %int4_127, %none_128, %none_129, %none_130, %false_131, %none_132 : !torch.vtensor<[128,128],f32>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[128,128],si64>
  %int8_133 = torch.constant.int 8
  %int1_134 = torch.constant.int 1
  %68 = torch.aten.add.Scalar %67, %int8_133, %int1_134 : !torch.vtensor<[128,128],si64>, !torch.int, !torch.int -> !torch.vtensor<[128,128],si64>
  %int15 = torch.constant.int 15
  %none_135 = torch.constant.none
  %none_136 = torch.constant.none
  %none_137 = torch.constant.none
  %false_138 = torch.constant.bool false
  %none_139 = torch.constant.none
  %69 = torch.aten.full_like %68, %int15, %none_135, %none_136, %none_137, %false_138, %none_139 : !torch.vtensor<[128,128],si64>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[128,128],si64>
  %70 = torch.aten.min.other %68, %69 : !torch.vtensor<[128,128],si64>, !torch.vtensor<[128,128],si64> -> !torch.vtensor<[128,128],si64>
  %71 = torch.aten.where.self %61, %60, %70 : !torch.vtensor<[128,128],i1>, !torch.vtensor<[128,128],si64>, !torch.vtensor<[128,128],si64> -> !torch.vtensor<[128,128],si64>
  return %71 : !torch.vtensor<[128,128],si64>
}

// -----

// T5 decoder: only distances to earlier words are kept.
// CHECK-LABEL: func.func @t5_past_distance(
// CHECK-NOT: hip.less
// CHECK: %[[MIN:.*]] = hip.min({{.*}} : tensor<128x128xi64>, tensor<128x128xi64>) outs({{.*}} : tensor<128x128xi64>)
// CHECK: hip.mul({{.*}}) ins(%[[MIN]],
// CHECK-NOT: torch.
func.func @t5_past_distance(%435: !torch.vtensor<[128,1],si64>, %437: !torch.vtensor<[1,128],si64>) -> !torch.vtensor<[128,128],si64> {
  %int1_655 = torch.constant.int 1
  %438 = torch.aten.sub.Tensor %437, %435, %int1_655 : !torch.vtensor<[1,128],si64>, !torch.vtensor<[128,1],si64>, !torch.int -> !torch.vtensor<[128,128],si64>
  %none_656 = torch.constant.none
  %none_657 = torch.constant.none
  %none_658 = torch.constant.none
  %false_659 = torch.constant.bool false
  %none_660 = torch.constant.none
  %439 = torch.aten.zeros_like %438, %none_656, %none_657, %none_658, %false_659, %none_660 : !torch.vtensor<[128,128],si64>, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[128,128],si64>
  %440 = torch.aten.min.other %438, %439 : !torch.vtensor<[128,128],si64>, !torch.vtensor<[128,128],si64> -> !torch.vtensor<[128,128],si64>
  %441 = torch.aten.neg %440 : !torch.vtensor<[128,128],si64> -> !torch.vtensor<[128,128],si64>
  return %441 : !torch.vtensor<[128,128],si64>
}

// -----

// WavLM relative position bucket.
// CHECK-LABEL: func.func @wavlm_position_bucket(
// CHECK-NOT: hip.less
// CHECK: %[[MIN:.*]] = hip.min({{.*}} : tensor<169x169xi64>, tensor<169x169xi64>) outs({{.*}} : tensor<169x169xi64>)
// CHECK: hip.where({{.*}}, %[[MIN]] : tensor<169x169xi1>, tensor<169x169xi64>, tensor<169x169xi64>)
// CHECK-NOT: torch.
func.func @wavlm_position_bucket(%81: !torch.vtensor<[169,169],si64>, %82: !torch.vtensor<[169,169],i1>, %88: !torch.vtensor<[169,169],f32>) -> !torch.vtensor<[169,169],si64> {
  %int4_98 = torch.constant.int 4
  %none_99 = torch.constant.none
  %none_100 = torch.constant.none
  %none_101 = torch.constant.none
  %false_102 = torch.constant.bool false
  %none_103 = torch.constant.none
  %89 = torch.aten._to_copy %88, %int4_98, %none_99, %none_100, %none_101, %false_102, %none_103 : !torch.vtensor<[169,169],f32>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[169,169],si64>
  %int159 = torch.constant.int 159
  %none_104 = torch.constant.none
  %none_105 = torch.constant.none
  %none_106 = torch.constant.none
  %false_107 = torch.constant.bool false
  %none_108 = torch.constant.none
  %90 = torch.aten.full_like %89, %int159, %none_104, %none_105, %none_106, %false_107, %none_108 : !torch.vtensor<[169,169],si64>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[169,169],si64>
  %91 = torch.aten.min.other %89, %90 : !torch.vtensor<[169,169],si64>, !torch.vtensor<[169,169],si64> -> !torch.vtensor<[169,169],si64>
  %92 = torch.aten.where.self %82, %81, %91 : !torch.vtensor<[169,169],i1>, !torch.vtensor<[169,169],si64>, !torch.vtensor<[169,169],si64> -> !torch.vtensor<[169,169],si64>
  return %92 : !torch.vtensor<[169,169],si64>
}

// -----

// torch.max(a, b) is torch.maximum(a, b) in the same way.
// CHECK-LABEL: func.func @max_other(
// CHECK: hip.max({{.*}} : tensor<3xi64>, tensor<3xi64>) outs({{.*}} : tensor<3xi64>)
// CHECK-NOT: torch.
func.func @max_other(%a: !torch.vtensor<[3],si64>, %b: !torch.vtensor<[3],si64>) -> !torch.vtensor<[3],si64> {
  %r = torch.aten.max.other %a, %b : !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64> -> !torch.vtensor<[3],si64>
  return %r : !torch.vtensor<[3],si64>
}

// -----

// The FP32 kernel of hip.min drops a NaN in its first operand, so floats
// restore it.
// CHECK-LABEL: func.func @float_keeps_nan(
// CHECK-NOT: hip.min
// CHECK: hip.isnan
// CHECK: hip.where
// CHECK-NOT: torch.
func.func @float_keeps_nan(%a: !torch.vtensor<[4],f32>, %b: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %r = torch.aten.min.other %a, %b : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
  return %r : !torch.vtensor<[4],f32>
}
