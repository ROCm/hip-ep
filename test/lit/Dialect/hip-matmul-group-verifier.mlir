// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The runtime indexes hip.matmul_group's weights and outputs by segment and
// sizes each launch from them, so the verifier rejects groups whose operands
// do not describe the projections the epilogue writes.
//
// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @concat_ok
// CHECK:         hip.matmul_group
func.func @concat_ok(%ctx: !hip.context, %A: memref<1x1x64xf16, 1>,
                     %W0: memref<64x16xf16, 1>, %W1: memref<64x32xf16, 1>,
                     %o0: memref<1x1x16xf16, 1>, %o1: memref<1x1x32xf16, 1>) {
  hip.matmul_group(%ctx) ins(%A : memref<1x1x64xf16, 1>)
      weights(%W0, %W1 : memref<64x16xf16, 1>, memref<64x32xf16, 1>)
      outs(%o0, %o1 : memref<1x1x16xf16, 1>, memref<1x1x32xf16, 1>)
  return
}

// -----

func.func @silu_mul_unequal_n(%ctx: !hip.context, %A: memref<1x1x64xf16, 1>,
                              %W0: memref<64x16xf16, 1>, %W1: memref<64x32xf16, 1>,
                              %o: memref<1x1x16xf16, 1>) {
  // expected-error @+1 {{silu_mul epilogue expects equal N}}
  hip.matmul_group(%ctx) ins(%A : memref<1x1x64xf16, 1>)
      weights(%W0, %W1 : memref<64x16xf16, 1>, memref<64x32xf16, 1>)
      outs(%o : memref<1x1x16xf16, 1>) {epilogue = 1 : i64}
  return
}

// -----

func.func @concat_output_count(%ctx: !hip.context, %A: memref<1x1x64xf16, 1>,
                               %W0: memref<64x16xf16, 1>, %W1: memref<64x16xf16, 1>,
                               %o: memref<1x1x16xf16, 1>) {
  // expected-error @+1 {{concat epilogue expects one output per weight}}
  hip.matmul_group(%ctx) ins(%A : memref<1x1x64xf16, 1>)
      weights(%W0, %W1 : memref<64x16xf16, 1>, memref<64x16xf16, 1>)
      outs(%o : memref<1x1x16xf16, 1>)
  return
}

// -----

func.func @weight_rows(%ctx: !hip.context, %A: memref<1x1x64xf16, 1>,
                       %W0: memref<32x16xf16, 1>, %o: memref<1x1x16xf16, 1>) {
  // expected-error @+1 {{weight rows must equal K of A}}
  hip.matmul_group(%ctx) ins(%A : memref<1x1x64xf16, 1>)
      weights(%W0 : memref<32x16xf16, 1>)
      outs(%o : memref<1x1x16xf16, 1>)
  return
}

// -----

func.func @output_columns(%ctx: !hip.context, %A: memref<1x1x64xf16, 1>,
                          %W0: memref<64x16xf16, 1>, %o: memref<1x1x8xf16, 1>) {
  // expected-error @+1 {{output 0 must have N columns}}
  hip.matmul_group(%ctx) ins(%A : memref<1x1x64xf16, 1>)
      weights(%W0 : memref<64x16xf16, 1>)
      outs(%o : memref<1x1x8xf16, 1>)
  return
}

// -----

func.func @unknown_epilogue(%ctx: !hip.context, %A: memref<1x1x64xf16, 1>,
                            %W0: memref<64x16xf16, 1>, %o: memref<1x1x16xf16, 1>) {
  // expected-error @+1 {{unknown epilogue 2}}
  hip.matmul_group(%ctx) ins(%A : memref<1x1x64xf16, 1>)
      weights(%W0 : memref<64x16xf16, 1>)
      outs(%o : memref<1x1x16xf16, 1>) {epilogue = 2 : i64}
  return
}
