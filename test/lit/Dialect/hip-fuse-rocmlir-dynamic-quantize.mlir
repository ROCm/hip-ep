// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-rocmlir-fusion %s | FileCheck %s

// The DynamicQuantizeLinear decomposition keeps its scale / zero-point math on
// one-element vectors (rank-0 ops never join a rocMLIR module). The chain from
// the range to the zero point then becomes one elementwise kernel instead of a
// HIP launch per op. Only max(x_max, 0) stays out: the module grows from
// min(x_min, 0), and the max feeds it from outside. The quantize carries
// hip.exact_quantize, so it stays on the HIP kernel (which divides by the
// scale) and reads the scale and zero point from the kernel, which is marked
// hip.strict_float (compiled without fast math).

// CHECK-LABEL: func.func @mlir_min_sub_div_equal_where_sub_div_round_min_max_cast_cast_{{[0-9]+}}
// CHECK-SAME: -> (tensor<1xf32>, tensor<1xui8>)
// CHECK-SAME: attributes {hip.strict_float, rock.elementwise, rock.kernel}
// CHECK-NOT: hip.quantize_linear
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK-COUNT-3: hip.reduce_min
// CHECK-COUNT-3: hip.reduce_max
// CHECK: hip.max
// CHECK-NOT: hip.min
// CHECK: %[[K:.*]]:2 = hip.rocmlir({{.*}}) @mlir_min_sub_div_equal_where_sub_div_round_min_max_cast_cast_{{[0-9]+}}
// CHECK: %[[Y:.*]] = hip.quantize_linear(%{{.*}}) ins(%{{.*}}, %[[K]]#0 : tensor<1x8x6x6xf32>, tensor<1xf32>) zero_point(%[[K]]#1 : tensor<1xui8>)
// CHECK-SAME: hip.exact_quantize
// CHECK: return %[[Y]], %[[K]]#0, %[[K]]#1

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x6x6xf32>)
    -> (tensor<1x8x6x6xui8>, tensor<1xf32>, tensor<1xui8>) {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<1xf32>} : tensor<1xf32>
  %one = hip.constant {value = dense<1.000000e+00> : tensor<1xf32>} : tensor<1xf32>
  %c255 = hip.constant {value = dense<2.550000e+02> : tensor<1xf32>} : tensor<1xf32>
  %ax3 = arith.constant dense<3> : tensor<1xi64>
  %ax2 = arith.constant dense<2> : tensor<1xi64>
  %ax1 = arith.constant dense<1> : tensor<1xi64>
  %e0 = tensor.empty() : tensor<1x8x6xf32>
  %r0 = hip.reduce_min(%ctx) ins(%x, %ax3 : tensor<1x8x6x6xf32>, tensor<1xi64>) outs(%e0 : tensor<1x8x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<1x8x6xf32>
  %e1 = tensor.empty() : tensor<1x8xf32>
  %r1 = hip.reduce_min(%ctx) ins(%r0, %ax2 : tensor<1x8x6xf32>, tensor<1xi64>) outs(%e1 : tensor<1x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<1x8xf32>
  %e2 = tensor.empty() : tensor<1xf32>
  %xmin = hip.reduce_min(%ctx) ins(%r1, %ax1 : tensor<1x8xf32>, tensor<1xi64>) outs(%e2 : tensor<1xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<1xf32>
  %f0 = tensor.empty() : tensor<1x8x6xf32>
  %s0 = hip.reduce_max(%ctx) ins(%x, %ax3 : tensor<1x8x6x6xf32>, tensor<1xi64>) outs(%f0 : tensor<1x8x6xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 3>} : tensor<1x8x6xf32>
  %f1 = tensor.empty() : tensor<1x8xf32>
  %s1 = hip.reduce_max(%ctx) ins(%s0, %ax2 : tensor<1x8x6xf32>, tensor<1xi64>) outs(%f1 : tensor<1x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<1x8xf32>
  %f2 = tensor.empty() : tensor<1xf32>
  %xmax = hip.reduce_max(%ctx) ins(%s1, %ax1 : tensor<1x8xf32>, tensor<1xi64>) outs(%f2 : tensor<1xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<1xf32>
  %g0 = tensor.empty() : tensor<1xf32>
  %mn = hip.min(%ctx) ins(%xmin, %zero : tensor<1xf32>, tensor<1xf32>) outs(%g0 : tensor<1xf32>) : tensor<1xf32>
  %g1 = tensor.empty() : tensor<1xf32>
  %mx = hip.max(%ctx) ins(%xmax, %zero : tensor<1xf32>, tensor<1xf32>) outs(%g1 : tensor<1xf32>) : tensor<1xf32>
  %g2 = tensor.empty() : tensor<1xf32>
  %span = hip.sub(%ctx) ins(%mx, %mn : tensor<1xf32>, tensor<1xf32>) outs(%g2 : tensor<1xf32>) : tensor<1xf32>
  %g3 = tensor.empty() : tensor<1xf32>
  %raw = hip.div(%ctx) ins(%span, %c255 : tensor<1xf32>, tensor<1xf32>) outs(%g3 : tensor<1xf32>) : tensor<1xf32>
  %g4 = tensor.empty() : tensor<1xi1>
  %isz = hip.equal(%ctx) ins(%raw, %zero : tensor<1xf32>, tensor<1xf32>) outs(%g4 : tensor<1xi1>) : tensor<1xi1>
  %g5 = tensor.empty() : tensor<1xf32>
  %scale = hip.where(%ctx) ins(%isz, %one, %raw : tensor<1xi1>, tensor<1xf32>, tensor<1xf32>) outs(%g5 : tensor<1xf32>) : tensor<1xf32>
  %g6 = tensor.empty() : tensor<1xf32>
  %neg = hip.sub(%ctx) ins(%zero, %mn : tensor<1xf32>, tensor<1xf32>) outs(%g6 : tensor<1xf32>) : tensor<1xf32>
  %g7 = tensor.empty() : tensor<1xf32>
  %zd = hip.div(%ctx) ins(%neg, %scale : tensor<1xf32>, tensor<1xf32>) outs(%g7 : tensor<1xf32>) : tensor<1xf32>
  %g8 = tensor.empty() : tensor<1xf32>
  %zr = hip.round(%ctx) ins(%zd : tensor<1xf32>) outs(%g8 : tensor<1xf32>) : tensor<1xf32>
  %g9 = tensor.empty() : tensor<1xf32>
  %zh = hip.min(%ctx) ins(%zr, %c255 : tensor<1xf32>, tensor<1xf32>) outs(%g9 : tensor<1xf32>) : tensor<1xf32>
  %g10 = tensor.empty() : tensor<1xf32>
  %zl = hip.max(%ctx) ins(%zh, %zero : tensor<1xf32>, tensor<1xf32>) outs(%g10 : tensor<1xf32>) : tensor<1xf32>
  %g11 = tensor.empty() : tensor<1xi32>
  %zi = hip.cast(%ctx) ins(%zl : tensor<1xf32>) outs(%g11 : tensor<1xi32>) {to = 6 : i64} : tensor<1xi32>
  %g12 = tensor.empty() : tensor<1xui8>
  %zu = hip.cast(%ctx) ins(%zi : tensor<1xi32>) outs(%g12 : tensor<1xui8>) {to = 2 : i64} : tensor<1xui8>
  %ye = tensor.empty() : tensor<1x8x6x6xui8>
  %y = hip.quantize_linear(%ctx) ins(%x, %scale : tensor<1x8x6x6xf32>, tensor<1xf32>) zero_point(%zu : tensor<1xui8>) outs(%ye : tensor<1x8x6x6xui8>) {axis = 0 : i64, block_size = 0 : i64, hip.exact_quantize, precision = 0 : i64, saturate = 1 : i64} : tensor<1x8x6x6xui8>
  return %y, %scale, %zu : tensor<1x8x6x6xui8>, tensor<1xf32>, tensor<1xui8>
}
