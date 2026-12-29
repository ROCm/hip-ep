// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// convert-hip-to-tosa on hip.rocmlir_attention, an attention that the graph
// holds as separate ops, inside a rocMLIR kernel: the region becomes one
// tosa.custom attention op (include/hip/Conversion/HipToTosa/TosaAttention.h)
// with TOSA ops around it, as a hip.multi_head_attention does (test_mha.mlir).
// The kernels are those the rocMLIR fusion outlines for the cases of
// test/lit/Dialect/hip-fuse-rocmlir-attention-pieces.mlir. Each case checks
// the inputs of the op in their order and its implementation_attrs, and that
// no op of the region is left.

// RUN: hip-mlir-opt --convert-hip-to-tosa %s | FileCheck %s

// The two products and the softmax alone. Heads-major Q [B, N, S, H] and
// V are one reshape to the groups, K [B, N, H, T] holds its keys in columns,
// and the result is reshaped back.

// CHECK-LABEL: func.func @plain(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @plain(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg3: !hip.context, %arg4: tensor<2x4x16x8xf16>, %arg5: tensor<2x4x8x16xf16>, %arg6: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg3) ins(%arg4, %arg5 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %4 = tensor.empty() : tensor<2x4x16x16xf16>
    %5 = hip.miopen.softmax(%arg3) ins(%3 : tensor<2x4x16x16xf16>) outs(%4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %6 = tensor.empty() : tensor<2x4x16x8xf16>
    %7 = hip.matmul(%arg3) ins(%5, %arg6 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%6 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %7 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// Rank-3 operands [G, S, H] are the groups already: no view at all.

// CHECK-LABEL: func.func @folded_heads(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @folded_heads(%arg0: tensor<8x16x8xf16>, %arg1: tensor<8x8x16xf16>, %arg2: tensor<8x16x8xf16>) -> tensor<8x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2 : tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>) -> tensor<8x16x8xf16> {
  ^bb0(%arg3: !hip.context, %arg4: tensor<8x16x8xf16>, %arg5: tensor<8x8x16xf16>, %arg6: tensor<8x16x8xf16>):
    %2 = tensor.empty() : tensor<8x16x16xf16>
    %3 = hip.matmul(%arg3) ins(%arg4, %arg5 : tensor<8x16x8xf16>, tensor<8x8x16xf16>) outs(%2 : tensor<8x16x16xf16>) : tensor<8x16x16xf16>
    %4 = tensor.empty() : tensor<8x16x16xf16>
    %5 = hip.miopen.softmax(%arg3) ins(%3 : tensor<8x16x16xf16>) outs(%4 : tensor<8x16x16xf16>) -> tensor<8x16x16xf16>
    %6 = tensor.empty() : tensor<8x16x8xf16>
    %7 = hip.matmul(%arg3) ins(%5, %arg6 : tensor<8x16x16xf16>, tensor<8x16x8xf16>) outs(%6 : tensor<8x16x8xf16>) : tensor<8x16x8xf16>
    hip.yield %7 : tensor<8x16x8xf16>
  }
  return %1 : tensor<8x16x8xf16>
}

// A K [B, N, T, H] read with transB holds its keys in rows.

// CHECK-LABEL: func.func @key_rows(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=rows;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x16x8xf16>, tensor<8x16x8xf16>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @key_rows(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x16x8xf16>, %arg2: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2 : tensor<2x4x16x8xf16>, tensor<2x4x16x8xf16>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg3: !hip.context, %arg4: tensor<2x4x16x8xf16>, %arg5: tensor<2x4x16x8xf16>, %arg6: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg3) ins(%arg4, %arg5 : tensor<2x4x16x8xf16>, tensor<2x4x16x8xf16>) outs(%2 : tensor<2x4x16x16xf16>) {transB = 1 : i64} : tensor<2x4x16x16xf16>
    %4 = tensor.empty() : tensor<2x4x16x16xf16>
    %5 = hip.miopen.softmax(%arg3) ins(%3 : tensor<2x4x16x16xf16>) outs(%4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %6 = tensor.empty() : tensor<2x4x16x8xf16>
    %7 = hip.matmul(%arg3) ins(%5, %arg6 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%6 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %7 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// A division of the scores by a constant is the scale of the op.

// CHECK-LABEL: func.func @scale(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.125;keys=columns;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @scale(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg3: !hip.context, %arg4: tensor<2x4x16x8xf16>, %arg5: tensor<2x4x8x16xf16>, %arg6: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg3) ins(%arg4, %arg5 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %4 = hip.constant {value = dense<8.000000e+00> : tensor<f16>} : tensor<f16>
    %5 = tensor.empty() : tensor<f16>
    %6 = hip.reciprocal(%arg3) ins(%4 : tensor<f16>) outs(%5 : tensor<f16>) : tensor<f16>
    %7 = tensor.empty() : tensor<2x4x16x16xf16>
    %8 = hip.mul(%arg3) ins(%3, %6 : tensor<2x4x16x16xf16>, tensor<f16>) outs(%7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %9 = tensor.empty() : tensor<2x4x16x16xf16>
    %10 = hip.miopen.softmax(%arg3) ins(%8 : tensor<2x4x16x16xf16>) outs(%9 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %11 = tensor.empty() : tensor<2x4x16x8xf16>
    %12 = hip.matmul(%arg3) ins(%10, %arg6 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%11 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %12 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// A tensor the scores are multiplied by is the factor, in front of the terms.

// CHECK-LABEL: func.func @tensor_scale(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=2x4x16x16;terms=none;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>, tensor<1x4x1x1xf16>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @tensor_scale(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<4x1x1xf16>, %arg3: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2, %arg3 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<4x1x1xf16>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg4: !hip.context, %arg5: tensor<2x4x16x8xf16>, %arg6: tensor<2x4x8x16xf16>, %arg7: tensor<4x1x1xf16>, %arg8: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg4) ins(%arg5, %arg6 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %4 = tensor.empty() : tensor<2x4x16x16xf16>
    %5 = hip.mul(%arg4) ins(%3, %arg7 : tensor<2x4x16x16xf16>, tensor<4x1x1xf16>) outs(%4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %6 = tensor.empty() : tensor<2x4x16x16xf16>
    %7 = hip.miopen.softmax(%arg4) ins(%5 : tensor<2x4x16x16xf16>) outs(%6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %8 = tensor.empty() : tensor<2x4x16x8xf16>
    %9 = hip.matmul(%arg4) ins(%7, %arg8 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %9 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// A scalar behind the tensor scale is written with the factor: the op
// multiplies by it after the factor, as the graph does.

// CHECK-LABEL: func.func @tensor_scale_then_scalar(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=2x4x16x16*2;terms=none;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>, tensor<1x4x1x1xf16>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @tensor_scale_then_scalar(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<4x1x1xf16>, %arg3: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2, %arg3 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<4x1x1xf16>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg4: !hip.context, %arg5: tensor<2x4x16x8xf16>, %arg6: tensor<2x4x8x16xf16>, %arg7: tensor<4x1x1xf16>, %arg8: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg4) ins(%arg5, %arg6 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %4 = tensor.empty() : tensor<2x4x16x16xf16>
    %5 = hip.mul(%arg4) ins(%3, %arg7 : tensor<2x4x16x16xf16>, tensor<4x1x1xf16>) outs(%4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %c = hip.constant {value = dense<2.0> : tensor<f16>} : tensor<f16>
    %ec = tensor.empty() : tensor<2x4x16x16xf16>
    %sc = hip.mul(%arg4) ins(%5, %c : tensor<2x4x16x16xf16>, tensor<f16>) outs(%ec : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %6 = tensor.empty() : tensor<2x4x16x16xf16>
    %7 = hip.miopen.softmax(%arg4) ins(%sc : tensor<2x4x16x16xf16>) outs(%6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %8 = tensor.empty() : tensor<2x4x16x8xf16>
    %9 = hip.matmul(%arg4) ins(%7, %arg8 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %9 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// A scale, a position bias shared by the batch and a mask shared by the heads
// and the queries: two terms in the order of the graph, each with the scores
// [B, N, S, T] as its shape.

// CHECK-LABEL: func.func @bias_and_mask(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35351562;keys=columns;causal=0;factor=none;terms=2x4x16x16,2x4x16x16;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>, tensor<1x4x16x16xf16>, tensor<2x1x1x16xf16>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @bias_and_mask(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<1x4x16x16xf16>, %arg3: tensor<2x1x1x16xf16>, %arg4: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2, %arg3, %arg4 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<1x4x16x16xf16>, tensor<2x1x1x16xf16>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg5: !hip.context, %arg6: tensor<2x4x16x8xf16>, %arg7: tensor<2x4x8x16xf16>, %arg8: tensor<1x4x16x16xf16>, %arg9: tensor<2x1x1x16xf16>, %arg10: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg5) ins(%arg6, %arg7 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %4 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
    %5 = tensor.empty() : tensor<2x4x16x16xf16>
    %6 = hip.mul(%arg5) ins(%3, %4 : tensor<2x4x16x16xf16>, tensor<f16>) outs(%5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %7 = tensor.empty() : tensor<2x4x16x16xf16>
    %8 = hip.add(%arg5) ins(%6, %arg8 : tensor<2x4x16x16xf16>, tensor<1x4x16x16xf16>) outs(%7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %9 = tensor.empty() : tensor<2x4x16x16xf16>
    %10 = hip.add(%arg5) ins(%8, %arg9 : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>) outs(%9 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %11 = tensor.empty() : tensor<2x4x16x16xf16>
    %12 = hip.miopen.softmax(%arg5) ins(%10 : tensor<2x4x16x16xf16>) outs(%11 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %13 = tensor.empty() : tensor<2x4x16x8xf16>
    %14 = hip.matmul(%arg5) ins(%12, %arg10 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%13 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %14 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// A mask added to the scores viewed as windows [B/W, W, N, S, T] keeps that
// view as its shape.

// CHECK-LABEL: func.func @window_mask(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=none;terms=2x2x4x16x16;last_valid_key=0") : (tensor<16x16x8xf16>, tensor<16x8x16xf16>, tensor<16x16x8xf16>, tensor<1x2x1x16x16xf16>) -> tensor<16x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @window_mask(%arg0: tensor<4x4x16x8xf16>, %arg1: tensor<4x4x8x16xf16>, %arg2: tensor<1x2x1x16x16xf16>, %arg3: tensor<4x4x16x8xf16>) -> tensor<4x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2, %arg3 : tensor<4x4x16x8xf16>, tensor<4x4x8x16xf16>, tensor<1x2x1x16x16xf16>, tensor<4x4x16x8xf16>) -> tensor<4x4x16x8xf16> {
  ^bb0(%arg4: !hip.context, %arg5: tensor<4x4x16x8xf16>, %arg6: tensor<4x4x8x16xf16>, %arg7: tensor<1x2x1x16x16xf16>, %arg8: tensor<4x4x16x8xf16>):
    %2 = tensor.empty() : tensor<4x4x16x16xf16>
    %3 = hip.matmul(%arg4) ins(%arg5, %arg6 : tensor<4x4x16x8xf16>, tensor<4x4x8x16xf16>) outs(%2 : tensor<4x4x16x16xf16>) : tensor<4x4x16x16xf16>
    %expanded = tensor.expand_shape %3 [[0, 1], [2], [3], [4]] output_shape [2, 2, 4, 16, 16] : tensor<4x4x16x16xf16> into tensor<2x2x4x16x16xf16>
    %4 = tensor.empty() : tensor<2x2x4x16x16xf16>
    %5 = hip.add(%arg4) ins(%expanded, %arg7 : tensor<2x2x4x16x16xf16>, tensor<1x2x1x16x16xf16>) outs(%4 : tensor<2x2x4x16x16xf16>) -> tensor<2x2x4x16x16xf16>
    %collapsed = tensor.collapse_shape %5 [[0, 1], [2], [3], [4]] : tensor<2x2x4x16x16xf16> into tensor<4x4x16x16xf16>
    %6 = tensor.empty() : tensor<4x4x16x16xf16>
    %7 = hip.miopen.softmax(%arg4) ins(%collapsed : tensor<4x4x16x16xf16>) outs(%6 : tensor<4x4x16x16xf16>) -> tensor<4x4x16x16xf16>
    %8 = tensor.empty() : tensor<4x4x16x8xf16>
    %9 = hip.matmul(%arg4) ins(%7, %arg8 : tensor<4x4x16x16xf16>, tensor<4x4x16x8xf16>) outs(%8 : tensor<4x4x16x8xf16>) : tensor<4x4x16x8xf16>
    hip.yield %9 : tensor<4x4x16x8xf16>
  }
  return %1 : tensor<4x4x16x8xf16>
}

// Two terms on a view of the scores of rank 5.

// CHECK-LABEL: func.func @two_terms(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=none;terms=2x4x4x4x4,2x4x4x4x4;last_valid_key=0") : (tensor<2x16x8xf16>, tensor<2x8x16xf16>, tensor<2x16x8xf16>, tensor<2x4x4x4x1xf16>, tensor<2x4x4x1x4xf16>) -> tensor<2x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @two_terms(%arg0: tensor<2x16x8xf16>, %arg1: tensor<2x8x16xf16>, %arg2: tensor<2x4x4x4x1xf16>, %arg3: tensor<2x4x4x1x4xf16>, %arg4: tensor<2x16x8xf16>) -> tensor<2x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2, %arg3, %arg4 : tensor<2x16x8xf16>, tensor<2x8x16xf16>, tensor<2x4x4x4x1xf16>, tensor<2x4x4x1x4xf16>, tensor<2x16x8xf16>) -> tensor<2x16x8xf16> {
  ^bb0(%arg5: !hip.context, %arg6: tensor<2x16x8xf16>, %arg7: tensor<2x8x16xf16>, %arg8: tensor<2x4x4x4x1xf16>, %arg9: tensor<2x4x4x1x4xf16>, %arg10: tensor<2x16x8xf16>):
    %2 = tensor.empty() : tensor<2x16x16xf16>
    %3 = hip.matmul(%arg5) ins(%arg6, %arg7 : tensor<2x16x8xf16>, tensor<2x8x16xf16>) outs(%2 : tensor<2x16x16xf16>) : tensor<2x16x16xf16>
    %expanded = tensor.expand_shape %3 [[0], [1, 2], [3, 4]] output_shape [2, 4, 4, 4, 4] : tensor<2x16x16xf16> into tensor<2x4x4x4x4xf16>
    %4 = tensor.empty() : tensor<2x4x4x4x4xf16>
    %5 = hip.add(%arg5) ins(%expanded, %arg8 : tensor<2x4x4x4x4xf16>, tensor<2x4x4x4x1xf16>) outs(%4 : tensor<2x4x4x4x4xf16>) -> tensor<2x4x4x4x4xf16>
    %6 = tensor.empty() : tensor<2x4x4x4x4xf16>
    %7 = hip.add(%arg5) ins(%5, %arg9 : tensor<2x4x4x4x4xf16>, tensor<2x4x4x1x4xf16>) outs(%6 : tensor<2x4x4x4x4xf16>) -> tensor<2x4x4x4x4xf16>
    %collapsed = tensor.collapse_shape %7 [[0], [1, 2], [3, 4]] : tensor<2x4x4x4x4xf16> into tensor<2x16x16xf16>
    %8 = tensor.empty() : tensor<2x16x16xf16>
    %9 = hip.miopen.softmax(%arg5) ins(%collapsed : tensor<2x16x16xf16>) outs(%8 : tensor<2x16x16xf16>) -> tensor<2x16x16xf16>
    %10 = tensor.empty() : tensor<2x16x8xf16>
    %11 = hip.matmul(%arg5) ins(%9, %arg10 : tensor<2x16x16xf16>, tensor<2x16x8xf16>) outs(%10 : tensor<2x16x8xf16>) : tensor<2x16x8xf16>
    hip.yield %11 : tensor<2x16x8xf16>
  }
  return %1 : tensor<2x16x8xf16>
}

// A constant causal mask added to the scores is the causal setting; the
// constant is gone.

// CHECK-LABEL: func.func @causal_added(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35351562;keys=columns;causal=1;factor=none;terms=none;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @causal_added(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg3: !hip.context, %arg4: tensor<2x4x16x8xf16>, %arg5: tensor<2x4x8x16xf16>, %arg6: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg3) ins(%arg4, %arg5 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %4 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
    %5 = tensor.empty() : tensor<2x4x16x16xf16>
    %6 = hip.mul(%arg3) ins(%3, %4 : tensor<2x4x16x16xf16>, tensor<f16>) outs(%5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %7 = hip.constant {value = dense<"0x0000E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F000000000E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0000000000000E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F00000000000000000E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F000000000000000000000E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0000000000000000000000000E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F00000000000000000000000000000E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F000000000000000000000000000000000E2F0E2F0E2F0E2F0E2F0E2F0E2F0E2F0000000000000000000000000000000000000E2F0E2F0E2F0E2F0E2F0E2F0E2F00000000000000000000000000000000000000000E2F0E2F0E2F0E2F0E2F0E2F000000000000000000000000000000000000000000000E2F0E2F0E2F0E2F0E2F0000000000000000000000000000000000000000000000000E2F0E2F0E2F0E2F00000000000000000000000000000000000000000000000000000E2F0E2F0E2F000000000000000000000000000000000000000000000000000000000E2F0E2F0000000000000000000000000000000000000000000000000000000000000E2F00000000000000000000000000000000000000000000000000000000000000000"> : tensor<1x1x16x16xf16>} : tensor<1x1x16x16xf16>
    %8 = tensor.empty() : tensor<2x4x16x16xf16>
    %9 = hip.add(%arg3) ins(%6, %7 : tensor<2x4x16x16xf16>, tensor<1x1x16x16xf16>) outs(%8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %10 = tensor.empty() : tensor<2x4x16x16xf16>
    %11 = hip.miopen.softmax(%arg3) ins(%9 : tensor<2x4x16x16xf16>) outs(%10 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %12 = tensor.empty() : tensor<2x4x16x8xf16>
    %13 = hip.matmul(%arg3) ins(%11, %arg6 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%12 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %13 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// A constant causal mask as the condition of a hip.where is the causal
// setting as well.

// CHECK-LABEL: func.func @causal_where(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=1;factor=none;terms=none;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @causal_where(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg3: !hip.context, %arg4: tensor<2x4x16x8xf16>, %arg5: tensor<2x4x8x16xf16>, %arg6: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg3) ins(%arg4, %arg5 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %4 = hip.constant {value = dense<"0x01000000000000000000000000000000010100000000000000000000000000000101010000000000000000000000000001010101000000000000000000000000010101010100000000000000000000000101010101010000000000000000000001010101010101000000000000000000010101010101010100000000000000000101010101010101010000000000000001010101010101010101000000000000010101010101010101010100000000000101010101010101010101010000000001010101010101010101010101000000010101010101010101010101010100000101010101010101010101010101010001010101010101010101010101010101"> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
    %5 = hip.constant {value = dense<-1.000000e+04> : tensor<f16>} : tensor<f16>
    %6 = tensor.empty() : tensor<2x4x16x16xf16>
    %7 = hip.where(%arg3) ins(%4, %3, %5 : tensor<1x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>) outs(%6 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %8 = tensor.empty() : tensor<2x4x16x16xf16>
    %9 = hip.miopen.softmax(%arg3) ins(%7 : tensor<2x4x16x16xf16>) outs(%8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %10 = tensor.empty() : tensor<2x4x16x8xf16>
    %11 = hip.matmul(%arg3) ins(%9, %arg6 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%10 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %11 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// A hip.where on run-time byte flags [B, 1, 1, T] stays a selection: the
// flags are a term with the fill value, here one that drops the key where
// the flag is set. Nothing is added to the scores.

// CHECK-LABEL: func.func @key_flags(
// CHECK-NOT: = hip.
// CHECK-NOT: tosa.select
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=none;terms=drop:-inf:2x4x16x16;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>, tensor<2x1x1x16xi8>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @key_flags(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<2x1x1x16xi8>, %arg3: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2, %arg3 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xi8>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg4: !hip.context, %arg5: tensor<2x4x16x8xf16>, %arg6: tensor<2x4x8x16xf16>, %arg7: tensor<2x1x1x16xi8>, %arg8: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg4) ins(%arg5, %arg6 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %4 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
    %5 = tensor.empty() : tensor<2x4x16x16xf16>
    %6 = hip.where(%arg4) ins(%arg7, %4, %3 : tensor<2x1x1x16xi8>, tensor<f16>, tensor<2x4x16x16xf16>) outs(%5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %7 = tensor.empty() : tensor<2x4x16x16xf16>
    %8 = hip.miopen.softmax(%arg4) ins(%6 : tensor<2x4x16x16xf16>) outs(%7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %9 = tensor.empty() : tensor<2x4x16x8xf16>
    %10 = hip.matmul(%arg4) ins(%8, %arg8 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %10 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// Byte flags for each query and key, [B, 1, S, T], that keep the score where
// they are set.

// CHECK-LABEL: func.func @query_key_flags(
// CHECK-NOT: = hip.
// CHECK-NOT: tosa.select
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=none;terms=keep:-inf:2x4x16x16;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>, tensor<2x1x16x16xi8>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @query_key_flags(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<2x1x16x16xi8>, %arg3: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2, %arg3 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x16x16xi8>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg4: !hip.context, %arg5: tensor<2x4x16x8xf16>, %arg6: tensor<2x4x8x16xf16>, %arg7: tensor<2x1x16x16xi8>, %arg8: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg4) ins(%arg5, %arg6 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %4 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
    %5 = tensor.empty() : tensor<2x4x16x16xf16>
    %6 = hip.where(%arg4) ins(%arg7, %3, %4 : tensor<2x1x16x16xi8>, tensor<2x4x16x16xf16>, tensor<f16>) outs(%5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %7 = tensor.empty() : tensor<2x4x16x16xf16>
    %8 = hip.miopen.softmax(%arg4) ins(%6 : tensor<2x4x16x16xf16>) outs(%7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %9 = tensor.empty() : tensor<2x4x16x8xf16>
    %10 = hip.matmul(%arg4) ins(%8, %arg8 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %10 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// A selection after an added term keeps its place: the terms apply in the
// order of the graph. A finite fill value beyond the mask limit of the kernel,
// here the lowest f32, is given as the limit, -2^127.

// CHECK-LABEL: func.func @bias_then_flags_lowest_fill(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=none;terms=2x4x16x16,keep:-1.70141{{[0-9]*}}e+38:2x4x16x16;last_valid_key=0") : (tensor<8x16x8xf32>, tensor<8x8x16xf32>, tensor<8x16x8xf32>, tensor<1x4x16x16xf32>, tensor<2x1x1x16xi8>) -> tensor<8x16x8xf32>
// CHECK-NOT: = hip.
// CHECK: return
func.func @bias_then_flags_lowest_fill(%arg0: tensor<2x4x16x8xf32>, %arg1: tensor<2x4x8x16xf32>, %bias: tensor<1x4x16x16xf32>, %arg2: tensor<2x1x1x16xi8>, %arg3: tensor<2x4x16x8xf32>) -> tensor<2x4x16x8xf32> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %bias, %arg2, %arg3 : tensor<2x4x16x8xf32>, tensor<2x4x8x16xf32>, tensor<1x4x16x16xf32>, tensor<2x1x1x16xi8>, tensor<2x4x16x8xf32>) -> tensor<2x4x16x8xf32> {
  ^bb0(%arg4: !hip.context, %arg5: tensor<2x4x16x8xf32>, %arg6: tensor<2x4x8x16xf32>, %arg9: tensor<1x4x16x16xf32>, %arg7: tensor<2x1x1x16xi8>, %arg8: tensor<2x4x16x8xf32>):
    %2 = tensor.empty() : tensor<2x4x16x16xf32>
    %3 = hip.matmul(%arg4) ins(%arg5, %arg6 : tensor<2x4x16x8xf32>, tensor<2x4x8x16xf32>) outs(%2 : tensor<2x4x16x16xf32>) : tensor<2x4x16x16xf32>
    %b0 = tensor.empty() : tensor<2x4x16x16xf32>
    %b1 = hip.add(%arg4) ins(%3, %arg9 : tensor<2x4x16x16xf32>, tensor<1x4x16x16xf32>) outs(%b0 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
    %4 = hip.constant {value = dense<-3.40282347E+38> : tensor<f32>} : tensor<f32>
    %5 = tensor.empty() : tensor<2x4x16x16xf32>
    %6 = hip.where(%arg4) ins(%arg7, %b1, %4 : tensor<2x1x1x16xi8>, tensor<2x4x16x16xf32>, tensor<f32>) outs(%5 : tensor<2x4x16x16xf32>) : tensor<2x4x16x16xf32>
    %7 = tensor.empty() : tensor<2x4x16x16xf32>
    %8 = hip.miopen.softmax(%arg4) ins(%6 : tensor<2x4x16x16xf32>) outs(%7 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
    %9 = tensor.empty() : tensor<2x4x16x8xf32>
    %10 = hip.matmul(%arg4) ins(%8, %arg8 : tensor<2x4x16x16xf32>, tensor<2x4x16x8xf32>) outs(%9 : tensor<2x4x16x8xf32>) : tensor<2x4x16x8xf32>
    hip.yield %10 : tensor<2x4x16x8xf32>
  }
  return %1 : tensor<2x4x16x8xf32>
}

// A softmax between two casts, with an f32 term: the op computes its scores
// in f32 for every element type, so the casts leave nothing.

// CHECK-LABEL: func.func @softmax_f32(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=0.35351562;keys=columns;causal=0;factor=none;terms=2x4x16x16;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>, tensor<2x1x1x16xf32>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @softmax_f32(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<2x1x1x16xf32>, %arg3: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2, %arg3 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xf32>, tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%arg4: !hip.context, %arg5: tensor<2x4x16x8xf16>, %arg6: tensor<2x4x8x16xf16>, %arg7: tensor<2x1x1x16xf32>, %arg8: tensor<2x4x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg4) ins(%arg5, %arg6 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %4 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
    %5 = tensor.empty() : tensor<2x4x16x16xf16>
    %6 = hip.mul(%arg4) ins(%3, %4 : tensor<2x4x16x16xf16>, tensor<f16>) outs(%5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    %7 = tensor.empty() : tensor<2x4x16x16xf32>
    %8 = hip.cast(%arg4) ins(%6 : tensor<2x4x16x16xf16>) outs(%7 : tensor<2x4x16x16xf32>) {to = 1 : i64} : tensor<2x4x16x16xf32>
    %9 = tensor.empty() : tensor<2x4x16x16xf32>
    %10 = hip.add(%arg4) ins(%8, %arg7 : tensor<2x4x16x16xf32>, tensor<2x1x1x16xf32>) outs(%9 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
    %11 = tensor.empty() : tensor<2x4x16x16xf32>
    %12 = hip.miopen.softmax(%arg4) ins(%10 : tensor<2x4x16x16xf32>) outs(%11 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
    %13 = tensor.empty() : tensor<2x4x16x16xf16>
    %14 = hip.cast(%arg4) ins(%12 : tensor<2x4x16x16xf32>) outs(%13 : tensor<2x4x16x16xf16>) {to = 10 : i64} : tensor<2x4x16x16xf16>
    %15 = tensor.empty() : tensor<2x4x16x8xf16>
    %16 = hip.matmul(%arg4) ins(%14, %arg8 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>) outs(%15 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
    hip.yield %16 : tensor<2x4x16x8xf16>
  }
  return %1 : tensor<2x4x16x8xf16>
}

// The second product reads the probabilities and a V folded to [G, T, Hv]:
// the result of the op is the result of the graph.

// CHECK-LABEL: func.func @result_reshaped(
// CHECK-NOT: = hip.
// CHECK: tosa.custom %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} operator_name("attention") domain_name("hip") implementation_attrs("v1;scale=1;keys=columns;causal=0;factor=none;terms=none;last_valid_key=0") : (tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>) -> tensor<8x16x8xf16>
// CHECK-NOT: = hip.
// CHECK: return
func.func @result_reshaped(%arg0: tensor<2x4x16x8xf16>, %arg1: tensor<2x4x8x16xf16>, %arg2: tensor<8x16x8xf16>) -> tensor<8x16x8xf16> attributes {rock.kernel} {
  %0 = ub.poison : !hip.context
  %1 = hip.rocmlir_attention(%0) ins(%arg0, %arg1, %arg2 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<8x16x8xf16>) -> tensor<8x16x8xf16> {
  ^bb0(%arg3: !hip.context, %arg4: tensor<2x4x16x8xf16>, %arg5: tensor<2x4x8x16xf16>, %arg6: tensor<8x16x8xf16>):
    %2 = tensor.empty() : tensor<2x4x16x16xf16>
    %3 = hip.matmul(%arg3) ins(%arg4, %arg5 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>) outs(%2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
    %collapsed = tensor.collapse_shape %3 [[0, 1], [2], [3]] : tensor<2x4x16x16xf16> into tensor<8x16x16xf16>
    %4 = tensor.empty() : tensor<8x16x16xf16>
    %5 = hip.miopen.softmax(%arg3) ins(%collapsed : tensor<8x16x16xf16>) outs(%4 : tensor<8x16x16xf16>) -> tensor<8x16x16xf16>
    %6 = tensor.empty() : tensor<8x16x8xf16>
    %7 = hip.matmul(%arg3) ins(%5, %arg6 : tensor<8x16x16xf16>, tensor<8x16x8xf16>) outs(%6 : tensor<8x16x8xf16>) : tensor<8x16x8xf16>
    hip.yield %7 : tensor<8x16x8xf16>
  }
  return %1 : tensor<8x16x8xf16>
}
