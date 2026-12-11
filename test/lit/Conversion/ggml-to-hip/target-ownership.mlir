// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/swiglu.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SWIGLU
// RUN: hip-mlir-opt %t/geglu.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=GEGLU
// RUN: hip-mlir-opt %t/set-rows.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SET-ROWS

// SWIGLU-LABEL: func.func @swiglu(
// SWIGLU: hip.swiglu
// SWIGLU-NOT: ggml.

//--- swiglu.mlir


func.func @swiglu(%gate: tensor<1x1x4x8xf32>,
                  %up: tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32> {
  %result = "ggml.glu"(%gate, %up) <{
    glu_kind = #ggml.glu_kind<swiglu>
  }>
      : (tensor<1x1x4x8xf32>, tensor<1x1x4x8xf32>)
        -> tensor<1x1x4x8xf32>
  return %result : tensor<1x1x4x8xf32>
}


// GEGLU is the gate's GELU (the tanh form; GEGLU_ERF's is the exact one)
// times up.
// GEGLU-LABEL: func.func @geglu(
// GEGLU: %[[TANH:.*]] = hip.gelu(%{{.*}}) ins(%arg1
// GEGLU-SAME: approximate = "tanh"
// GEGLU: hip.mul(%{{.*}}) ins(%[[TANH]], %arg2
// GEGLU: %[[ERF:.*]] = hip.gelu(%{{.*}}) ins(%arg1
// GEGLU-NOT: approximate
// GEGLU: hip.mul(%{{.*}}) ins(%[[ERF]], %arg2
// GEGLU-NOT: ggml.

//--- geglu.mlir


func.func @geglu(%gate: tensor<1x1x4x8xf32>, %up: tensor<1x1x4x8xf32>)
    -> (tensor<1x1x4x8xf32>, tensor<1x1x4x8xf32>) {
  %tanh = "ggml.glu"(%gate, %up) <{
    glu_kind = #ggml.glu_kind<geglu>
  }>
      : (tensor<1x1x4x8xf32>, tensor<1x1x4x8xf32>)
        -> tensor<1x1x4x8xf32>
  %erf = "ggml.glu"(%gate, %up) <{
    glu_kind = #ggml.glu_kind<geglu_erf>
  }>
      : (tensor<1x1x4x8xf32>, tensor<1x1x4x8xf32>)
        -> tensor<1x1x4x8xf32>
  return %tanh, %erf : tensor<1x1x4x8xf32>, tensor<1x1x4x8xf32>
}


// F32 rows written into the F16 cache, rounded to its type as they are.
// SET-ROWS-LABEL: func.func @set_rows(
// SET-ROWS-NOT: hip.cast
// SET-ROWS: hip.set_rows
// SET-ROWS-SAME: tensor<2x8xf32>, tensor<2xi64>, tensor<16x8xf16>
// SET-ROWS-NOT: ggml.

//--- set-rows.mlir
#updates = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>
#indices = #ggml.layout<ne = [2, 1, 1, 1], nb = [8, 16, 16, 16], offset = 0>
#state = #ggml.layout<ne = [8, 16, 1, 1], nb = [2, 16, 256, 256], offset = 0>

func.func @set_rows(
    %updates: tensor<1x1x2x8xf32, #updates> ,
    %indices: tensor<1x1x1x2xi64, #indices> ,
    %state: tensor<1x1x16x8xf16, #state>)
    -> tensor<1x1x16x8xf16, #state> {
  %result = "ggml.set_rows"(%updates, %indices, %state)  : (tensor<1x1x2x8xf32, #updates>, tensor<1x1x1x2xi64, #indices>, tensor<1x1x16x8xf16, #state>) -> tensor<1x1x16x8xf16, #state>
  return %result : tensor<1x1x16x8xf16, #state>
}
