// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// GatedDeltaNetF16Gates makes hip.gated_delta_net read fp16 decay and beta
// in place of their f16 -> f32 hip.cast results.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// Both gates are widened fp16: the casts go, including the one whose result
// still sized another destination through tensor.dim.
// CHECK-LABEL: func.func @widened_gates
// CHECK-NOT:     hip.cast
// CHECK:         tensor.dim %arg2, %{{.*}} : tensor<1x?x32xf16>
// CHECK:         hip.gated_delta_net(%{{.*}}) ins(%arg1, %arg2, %arg3, %arg4, %arg5, %arg6 :
// CHECK-SAME:      tensor<1x?x32xf16>, tensor<1x?x32xf16>
func.func @widened_gates(%ctx: !hip.context, %qkv: tensor<1x?x12288xf16>,
                         %d16: tensor<1x?x32xf16>, %b16: tensor<1x?x32xf16>,
                         %state: tensor<1x32x128x128xf32>,
                         %a_log: tensor<32xf32>, %dt_bias: tensor<32xf32>)
    -> (tensor<1x?x32x128xf16>, tensor<1x32x128x128xf32>) {
  %c1 = arith.constant 1 : index
  %m = tensor.dim %d16, %c1 : tensor<1x?x32xf16>
  %ed = tensor.empty(%m) : tensor<1x?x32xf32>
  %d = hip.cast(%ctx) ins(%d16 : tensor<1x?x32xf16>)
      outs(%ed : tensor<1x?x32xf32>) {to = 1 : i64} : tensor<1x?x32xf32>
  %md = tensor.dim %d, %c1 : tensor<1x?x32xf32>
  %eb = tensor.empty(%md) : tensor<1x?x32xf32>
  %b = hip.cast(%ctx) ins(%b16 : tensor<1x?x32xf16>)
      outs(%eb : tensor<1x?x32xf32>) {to = 1 : i64} : tensor<1x?x32xf32>
  %eo = tensor.empty(%m) : tensor<1x?x32x128xf16>
  %es = tensor.empty() : tensor<1x32x128x128xf32>
  %o, %s = hip.gated_delta_net(%ctx)
      ins(%qkv, %d, %b, %state, %a_log, %dt_bias :
          tensor<1x?x12288xf16>, tensor<1x?x32xf32>, tensor<1x?x32xf32>,
          tensor<1x32x128x128xf32>, tensor<32xf32>, tensor<32xf32>)
      outs(%eo, %es : tensor<1x?x32x128xf16>, tensor<1x32x128x128xf32>)
      {scale = 0.0 : f32} : tensor<1x?x32x128xf16>, tensor<1x32x128x128xf32>
  return %o, %s : tensor<1x?x32x128xf16>, tensor<1x32x128x128xf32>
}

// -----

// Only decay is a widened cast: beta stays fp32 and so does decay, since the
// two must share an element type.
// CHECK-LABEL: func.func @one_widened_gate
// CHECK:         %[[D:.*]] = hip.cast
// CHECK:         hip.gated_delta_net(%{{.*}}) ins(%arg1, %[[D]], %arg3,
func.func @one_widened_gate(%ctx: !hip.context, %qkv: tensor<1x1x12288xf16>,
                            %d16: tensor<1x1x32xf16>, %b: tensor<1x1x32xf32>,
                            %state: tensor<1x32x128x128xf32>,
                            %a_log: tensor<32xf32>, %dt_bias: tensor<32xf32>)
    -> (tensor<1x1x32x128xf16>, tensor<1x32x128x128xf32>) {
  %ed = tensor.empty() : tensor<1x1x32xf32>
  %d = hip.cast(%ctx) ins(%d16 : tensor<1x1x32xf16>)
      outs(%ed : tensor<1x1x32xf32>) {to = 1 : i64} : tensor<1x1x32xf32>
  %eo = tensor.empty() : tensor<1x1x32x128xf16>
  %es = tensor.empty() : tensor<1x32x128x128xf32>
  %o, %s = hip.gated_delta_net(%ctx)
      ins(%qkv, %d, %b, %state, %a_log, %dt_bias :
          tensor<1x1x12288xf16>, tensor<1x1x32xf32>, tensor<1x1x32xf32>,
          tensor<1x32x128x128xf32>, tensor<32xf32>, tensor<32xf32>)
      outs(%eo, %es : tensor<1x1x32x128xf16>, tensor<1x32x128x128xf32>)
      {scale = 0.0 : f32} : tensor<1x1x32x128xf16>, tensor<1x32x128x128xf32>
  return %o, %s : tensor<1x1x32x128xf16>, tensor<1x32x128x128xf32>
}
