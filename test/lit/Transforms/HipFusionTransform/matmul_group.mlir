// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// MatmulGroup folds fp16 hip.matmul ops that read the same activation into
// one hip.matmul_group, and a gate/up pair consumed only by a plain
// hip.swiglu into one group with the silu_mul epilogue.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// Three projections of one activation become one group in program order;
// the later members' inits are defined after the first projection and are
// moved above the group.
// CHECK-LABEL: func.func @three_projections
// CHECK:         %[[G:.*]]:3 = hip.matmul_group(%{{.*}}) ins(%{{.*}} : tensor<1x?x1024xf16>)
// CHECK-SAME:      weights(%arg2, %arg3, %arg4 : tensor<1024x16xf16>, tensor<1024x6144xf16>, tensor<1024x2048xf16>)
// CHECK-SAME:      : tensor<1x?x16xf16>, tensor<1x?x6144xf16>, tensor<1x?x2048xf16>{{$}}
// CHECK-NOT:     {{hip\.matmul\(}}
// CHECK:         return %[[G]]#0, %[[G]]#1, %[[G]]#2
func.func @three_projections(%ctx: !hip.context, %x: tensor<1x?x1024xf16>,
                             %wa: tensor<1024x16xf16>,
                             %wq: tensor<1024x6144xf16>,
                             %wz: tensor<1024x2048xf16>)
    -> (tensor<1x?x16xf16>, tensor<1x?x6144xf16>, tensor<1x?x2048xf16>) {
  %c1 = arith.constant 1 : index
  %m = tensor.dim %x, %c1 : tensor<1x?x1024xf16>
  %ea = tensor.empty(%m) : tensor<1x?x16xf16>
  %a = hip.matmul(%ctx) ins(%x, %wa : tensor<1x?x1024xf16>, tensor<1024x16xf16>)
       outs(%ea : tensor<1x?x16xf16>) : tensor<1x?x16xf16>
  %eq = tensor.empty(%m) : tensor<1x?x6144xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<1x?x1024xf16>, tensor<1024x6144xf16>)
       outs(%eq : tensor<1x?x6144xf16>) : tensor<1x?x6144xf16>
  %ez = tensor.empty(%m) : tensor<1x?x2048xf16>
  %z = hip.matmul(%ctx) ins(%x, %wz : tensor<1x?x1024xf16>, tensor<1024x2048xf16>)
       outs(%ez : tensor<1x?x2048xf16>) : tensor<1x?x2048xf16>
  return %a, %q, %z : tensor<1x?x16xf16>, tensor<1x?x6144xf16>, tensor<1x?x2048xf16>
}

// -----

// A group holds at most four projections; the fifth stays a hip.matmul.
// CHECK-LABEL: func.func @five_projections
// CHECK:         hip.matmul_group({{.*}}) ins({{.*}}) weights(%arg2, %arg3, %arg4, %arg5 :
// CHECK:         hip.matmul({{.*}}) ins(%arg1, %arg6 :
func.func @five_projections(%ctx: !hip.context, %x: tensor<1x1x64xf16>,
                            %w0: tensor<64x8xf16>, %w1: tensor<64x8xf16>,
                            %w2: tensor<64x8xf16>, %w3: tensor<64x8xf16>,
                            %w4: tensor<64x8xf16>)
    -> (tensor<1x1x8xf16>, tensor<1x1x8xf16>, tensor<1x1x8xf16>,
        tensor<1x1x8xf16>, tensor<1x1x8xf16>) {
  %e = tensor.empty() : tensor<1x1x8xf16>
  %y0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<1x1x64xf16>, tensor<64x8xf16>)
        outs(%e : tensor<1x1x8xf16>) : tensor<1x1x8xf16>
  %y1 = hip.matmul(%ctx) ins(%x, %w1 : tensor<1x1x64xf16>, tensor<64x8xf16>)
        outs(%e : tensor<1x1x8xf16>) : tensor<1x1x8xf16>
  %y2 = hip.matmul(%ctx) ins(%x, %w2 : tensor<1x1x64xf16>, tensor<64x8xf16>)
        outs(%e : tensor<1x1x8xf16>) : tensor<1x1x8xf16>
  %y3 = hip.matmul(%ctx) ins(%x, %w3 : tensor<1x1x64xf16>, tensor<64x8xf16>)
        outs(%e : tensor<1x1x8xf16>) : tensor<1x1x8xf16>
  %y4 = hip.matmul(%ctx) ins(%x, %w4 : tensor<1x1x64xf16>, tensor<64x8xf16>)
        outs(%e : tensor<1x1x8xf16>) : tensor<1x1x8xf16>
  return %y0, %y1, %y2, %y3, %y4 : tensor<1x1x8xf16>, tensor<1x1x8xf16>,
      tensor<1x1x8xf16>, tensor<1x1x8xf16>, tensor<1x1x8xf16>
}

// -----

// Up is computed before gate; the silu_mul epilogue still takes the gate
// weight first.
// CHECK-LABEL: func.func @swiglu_up_first
// CHECK:         %[[Y:.*]] = hip.matmul_group({{.*}}) ins(%arg1 : tensor<1x1x64xf16>)
// CHECK-SAME:      weights(%arg2, %arg3 : tensor<64x32xf16>, tensor<64x32xf16>)
// CHECK-SAME:      {epilogue = 1 : i64} : tensor<1x1x32xf16>
// CHECK-NOT:     hip.swiglu
// CHECK:         return %[[Y]]
func.func @swiglu_up_first(%ctx: !hip.context, %x: tensor<1x1x64xf16>,
                           %wg: tensor<64x32xf16>, %wu: tensor<64x32xf16>)
    -> tensor<1x1x32xf16> {
  %eu = tensor.empty() : tensor<1x1x32xf16>
  %u = hip.matmul(%ctx) ins(%x, %wu : tensor<1x1x64xf16>, tensor<64x32xf16>)
       outs(%eu : tensor<1x1x32xf16>) : tensor<1x1x32xf16>
  %eg = tensor.empty() : tensor<1x1x32xf16>
  %g = hip.matmul(%ctx) ins(%x, %wg : tensor<1x1x64xf16>, tensor<64x32xf16>)
       outs(%eg : tensor<1x1x32xf16>) : tensor<1x1x32xf16>
  %ey = tensor.empty() : tensor<1x1x32xf16>
  %y = hip.swiglu(%ctx) ins(%g, %u : tensor<1x1x32xf16>, tensor<1x1x32xf16>)
       outs(%ey : tensor<1x1x32xf16>) : tensor<1x1x32xf16>
  return %y : tensor<1x1x32xf16>
}

// -----

// The gate has a second reader, so the products stay separate outputs and
// the hip.swiglu remains.
// CHECK-LABEL: func.func @swiglu_gate_reused
// CHECK:         %[[G:.*]]:2 = hip.matmul_group({{.*}}) : tensor<1x1x32xf16>, tensor<1x1x32xf16>{{$}}
// CHECK:         hip.swiglu({{.*}}) ins(%[[G]]#0, %[[G]]#1 :
// CHECK:         return {{.*}}, %[[G]]#0
func.func @swiglu_gate_reused(%ctx: !hip.context, %x: tensor<1x1x64xf16>,
                              %wg: tensor<64x32xf16>, %wu: tensor<64x32xf16>)
    -> (tensor<1x1x32xf16>, tensor<1x1x32xf16>) {
  %e = tensor.empty() : tensor<1x1x32xf16>
  %g = hip.matmul(%ctx) ins(%x, %wg : tensor<1x1x64xf16>, tensor<64x32xf16>)
       outs(%e : tensor<1x1x32xf16>) : tensor<1x1x32xf16>
  %u = hip.matmul(%ctx) ins(%x, %wu : tensor<1x1x64xf16>, tensor<64x32xf16>)
       outs(%e : tensor<1x1x32xf16>) : tensor<1x1x32xf16>
  %y = hip.swiglu(%ctx) ins(%g, %u : tensor<1x1x32xf16>, tensor<1x1x32xf16>)
       outs(%e : tensor<1x1x32xf16>) : tensor<1x1x32xf16>
  return %y, %g : tensor<1x1x32xf16>, tensor<1x1x32xf16>
}

// -----

// Only fp16 projections group.
// CHECK-LABEL: func.func @f32_not_grouped
// CHECK-NOT:     hip.matmul_group
// CHECK-COUNT-2: {{hip\.matmul\(}}
func.func @f32_not_grouped(%ctx: !hip.context, %x: tensor<1x1x64xf32>,
                           %w0: tensor<64x8xf32>, %w1: tensor<64x8xf32>)
    -> (tensor<1x1x8xf32>, tensor<1x1x8xf32>) {
  %e = tensor.empty() : tensor<1x1x8xf32>
  %y0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<1x1x64xf32>, tensor<64x8xf32>)
        outs(%e : tensor<1x1x8xf32>) : tensor<1x1x8xf32>
  %y1 = hip.matmul(%ctx) ins(%x, %w1 : tensor<1x1x64xf32>, tensor<64x8xf32>)
        outs(%e : tensor<1x1x8xf32>) : tensor<1x1x8xf32>
  return %y0, %y1 : tensor<1x1x8xf32>, tensor<1x1x8xf32>
}

// -----

// A transposed weight is not a [K, N] projection.
// CHECK-LABEL: func.func @trans_b_not_grouped
// CHECK-NOT:     hip.matmul_group
func.func @trans_b_not_grouped(%ctx: !hip.context, %x: tensor<1x1x64xf16>,
                               %w0: tensor<8x64xf16>, %w1: tensor<8x64xf16>)
    -> (tensor<1x1x8xf16>, tensor<1x1x8xf16>) {
  %e = tensor.empty() : tensor<1x1x8xf16>
  %y0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<1x1x64xf16>, tensor<8x64xf16>)
        outs(%e : tensor<1x1x8xf16>) {transB = 1 : i64} : tensor<1x1x8xf16>
  %y1 = hip.matmul(%ctx) ins(%x, %w1 : tensor<1x1x64xf16>, tensor<8x64xf16>)
        outs(%e : tensor<1x1x8xf16>) {transB = 1 : i64} : tensor<1x1x8xf16>
  return %y0, %y1 : tensor<1x1x8xf16>, tensor<1x1x8xf16>
}
