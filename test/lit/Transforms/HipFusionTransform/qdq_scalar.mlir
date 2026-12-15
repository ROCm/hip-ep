// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A mul or div of a dequantize's result by one positive constant (a div may
// arrive as a mul by the reciprocal of the constant) becomes the scale of the
// dequantize, and an add or sub of a whole number of quantization steps
// becomes its zero point (QdqRoundTrip.pdll). Each KEEP case differs from a
// rewritten one in the single fact that makes the fold wrong or unproven.
//
// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// dq * 2: the scale doubles, the zero point stays.
// CHECK-LABEL: func.func @mul_ui8
// CHECK-DAG:     %[[S:.*]] = hip.constant {value = dense<2.500000e-01> : tensor<f32>}
// CHECK-DAG:     %[[Z:.*]] = hip.constant {value = dense<3> : tensor<ui8>}
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear(%{{.*}}) ins(%{{.*}}, %[[S]] : tensor<2x3xui8>, tensor<f32>) zero_point(%[[Z]] : tensor<ui8>)
// CHECK-NOT:     hip.{{mul|div|add|sub}}
// CHECK:         return %[[DQ]] : tensor<2x3xf32>
func.func @mul_ui8(%ctx: !hip.context,
                  %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// 3 * dq with a scale per channel: every scale is tripled.
// CHECK-LABEL: func.func @mul_lhs_per_axis_i8
// CHECK-DAG:     %[[S:.*]] = hip.constant {value = dense<[1.500000e+00, 7.500000e-01, 3.750000e-01]> : tensor<3xf32>}
// CHECK-DAG:     %[[Z:.*]] = hip.constant {value = dense<[0, -5, 7]> : tensor<3xi8>}
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear(%{{.*}}) ins(%{{.*}}, %[[S]] : tensor<2x3xi8>, tensor<3xf32>) zero_point(%[[Z]] : tensor<3xi8>)
// CHECK-NOT:     hip.{{mul|div|add|sub}}
// CHECK:         return %[[DQ]] : tensor<2x3xf32>
func.func @mul_lhs_per_axis_i8(%ctx: !hip.context,
                              %x: tensor<2x3xi8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<[5.000000e-01, 2.500000e-01, 1.250000e-01]> : tensor<3xf32>} : tensor<3xf32>
  %zp = hip.constant {value = dense<[0, -5, 7]> : tensor<3xi8>} : tensor<3xi8>
  %k = hip.constant {value = dense<3.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xi8>, tensor<3xf32>)
      zero_point(%zp : tensor<3xi8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%k, %dq : tensor<f32>, tensor<2x3xf32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// dq / 4 in half precision: the scale is divided.
// CHECK-LABEL: func.func @div_f16
// CHECK-DAG:     %[[S:.*]] = hip.constant {value = dense<1.250000e-01> : tensor<f16>}
// CHECK-DAG:     %[[Z:.*]] = hip.constant {value = dense<128> : tensor<ui8>}
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear(%{{.*}}) ins(%{{.*}}, %[[S]] : tensor<2x3xui8>, tensor<f16>) zero_point(%[[Z]] : tensor<ui8>)
// CHECK-NOT:     hip.{{mul|div|add|sub}}
// CHECK:         return %[[DQ]] : tensor<2x3xf16>
func.func @div_f16(%ctx: !hip.context,
                  %x: tensor<2x3xui8>) -> tensor<2x3xf16> {
  %scale = hip.constant {value = dense<5.000000e-01> : tensor<f16>} : tensor<f16>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<4.000000e+00> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<2x3xf16>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f16>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf16>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf16>
  %e1 = tensor.empty() : tensor<2x3xf16>
  %r = hip.div(%ctx) ins(%dq, %k : tensor<2x3xf16>, tensor<f16>)
      outs(%e1 : tensor<2x3xf16>) : tensor<2x3xf16>
  return %r : tensor<2x3xf16>
}

// -----

// dq + 0.5 with a scale of 0.125: four steps, so the zero point drops by 4.
// CHECK-LABEL: func.func @add_ui8
// CHECK-DAG:     %[[S:.*]] = hip.constant {value = dense<1.250000e-01> : tensor<f32>}
// CHECK-DAG:     %[[Z:.*]] = hip.constant {value = dense<6> : tensor<ui8>}
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear(%{{.*}}) ins(%{{.*}}, %[[S]] : tensor<2x3xui8>, tensor<f32>) zero_point(%[[Z]] : tensor<ui8>)
// CHECK-NOT:     hip.{{mul|div|add|sub}}
// CHECK:         return %[[DQ]] : tensor<2x3xf32>
func.func @add_ui8(%ctx: !hip.context,
                  %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<10> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.add(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// 0.3 + dq with a scale of 0.05: six steps of a scale that is not a power
// of two.
// CHECK-LABEL: func.func @add_lhs_i16
// CHECK-DAG:     %[[S:.*]] = hip.constant {value = dense<5.000000e-02> : tensor<f32>}
// CHECK-DAG:     %[[Z:.*]] = hip.constant {value = dense<-106> : tensor<i16>}
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear(%{{.*}}) ins(%{{.*}}, %[[S]] : tensor<2x3xi16>, tensor<f32>) zero_point(%[[Z]] : tensor<i16>)
// CHECK-NOT:     hip.{{mul|div|add|sub}}
// CHECK:         return %[[DQ]] : tensor<2x3xf32>
func.func @add_lhs_i16(%ctx: !hip.context,
                      %x: tensor<2x3xi16>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<-100> : tensor<i16>} : tensor<i16>
  %k = hip.constant {value = dense<3.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xi16>, tensor<f32>)
      zero_point(%zp : tensor<i16>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.add(%ctx) ins(%k, %dq : tensor<f32>, tensor<2x3xf32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// dq - 0.5: the zero point rises by 4.
// CHECK-LABEL: func.func @sub_i8
// CHECK-DAG:     %[[S:.*]] = hip.constant {value = dense<1.250000e-01> : tensor<f32>}
// CHECK-DAG:     %[[Z:.*]] = hip.constant {value = dense<-96> : tensor<i8>}
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear(%{{.*}}) ins(%{{.*}}, %[[S]] : tensor<2x3xi8>, tensor<f32>) zero_point(%[[Z]] : tensor<i8>)
// CHECK-NOT:     hip.{{mul|div|add|sub}}
// CHECK:         return %[[DQ]] : tensor<2x3xf32>
func.func @sub_i8(%ctx: !hip.context,
                 %x: tensor<2x3xi8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<-100> : tensor<i8>} : tensor<i8>
  %k = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xi8>, tensor<f32>)
      zero_point(%zp : tensor<i8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.sub(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// The new zero point is the lowest code, still in range.
// CHECK-LABEL: func.func @add_to_lowest_code
// CHECK-DAG:     %[[S:.*]] = hip.constant {value = dense<1.250000e-01> : tensor<f32>}
// CHECK-DAG:     %[[Z:.*]] = hip.constant {value = dense<0> : tensor<ui8>}
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear(%{{.*}}) ins(%{{.*}}, %[[S]] : tensor<2x3xui8>, tensor<f32>) zero_point(%[[Z]] : tensor<ui8>)
// CHECK-NOT:     hip.{{mul|div|add|sub}}
// CHECK:         return %[[DQ]] : tensor<2x3xf32>
func.func @add_to_lowest_code(%ctx: !hip.context,
                             %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<4> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.add(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: the zero point would be -1, which ui8 does not hold.
// CHECK-LABEL: func.func @keep_add_out_of_range
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.add(
// CHECK:         return %[[R]]
func.func @keep_add_out_of_range(%ctx: !hip.context,
                                %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.add(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: the zero point would be 130, which i8 does not hold.
// CHECK-LABEL: func.func @keep_sub_out_of_range
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.sub(
// CHECK:         return %[[R]]
func.func @keep_sub_out_of_range(%ctx: !hip.context,
                                %x: tensor<2x3xi8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<126> : tensor<i8>} : tensor<i8>
  %k = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xi8>, tensor<f32>)
      zero_point(%zp : tensor<i8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.sub(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: 0.3 is 2.4 steps of 0.125.
// CHECK-LABEL: func.func @keep_add_part_of_step
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.add(
// CHECK:         return %[[R]]
func.func @keep_add_part_of_step(%ctx: !hip.context,
                                %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<10> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<3.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.add(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: a negative factor would make the scale negative.
// CHECK-LABEL: func.func @keep_negative_factor
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.mul(
// CHECK:         return %[[R]]
func.func @keep_negative_factor(%ctx: !hip.context,
                               %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<-2.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: a zero factor would make the scale zero.
// CHECK-LABEL: func.func @keep_zero_factor
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.mul(
// CHECK:         return %[[R]]
func.func @keep_zero_factor(%ctx: !hip.context,
                           %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: 4 / dq is not a dequantize.
// CHECK-LABEL: func.func @keep_reversed_div
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.div(
// CHECK:         return %[[R]]
func.func @keep_reversed_div(%ctx: !hip.context,
                            %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<4.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.div(%ctx) ins(%k, %dq : tensor<f32>, tensor<2x3xf32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: 0.5 - dq would need a negative scale.
// CHECK-LABEL: func.func @keep_reversed_sub
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.sub(
// CHECK:         return %[[R]]
func.func @keep_reversed_sub(%ctx: !hip.context,
                            %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<10> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.sub(%ctx) ins(%k, %dq : tensor<f32>, tensor<2x3xf32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: the scale would overflow.
// CHECK-LABEL: func.func @keep_overflowing_scale
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.mul(
// CHECK:         return %[[R]]
func.func @keep_overflowing_scale(%ctx: !hip.context,
                                 %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<3.000000e+38> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: the factor is a tensor of different values.
// CHECK-LABEL: func.func @keep_per_element_factor
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.mul(
// CHECK:         return %[[R]]
func.func @keep_per_element_factor(%ctx: !hip.context,
                                   %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<[2.000000e+00, 3.000000e+00, 4.000000e+00]> : tensor<3xf32>} : tensor<3xf32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<3xf32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: the factor is not a constant.
// CHECK-LABEL: func.func @keep_runtime_factor
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.mul(
// CHECK:         return %[[R]]
func.func @keep_runtime_factor(%ctx: !hip.context, %x: tensor<2x3xui8>,
                               %k: tensor<f32>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: the constant broadcasts the dequantized tensor to more rows.
// CHECK-LABEL: func.func @keep_broadcasting_factor
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.mul(
// CHECK:         return %[[R]]
func.func @keep_broadcasting_factor(%ctx: !hip.context,
                                    %x: tensor<1x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<2.000000e+00> : tensor<2x3xf32>} : tensor<2x3xf32>
  %e0 = tensor.empty() : tensor<1x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<1x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%dq, %k : tensor<1x3xf32>, tensor<2x3xf32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: the dequantize has a second reader, so it would stay next to its
// copy.
// CHECK-LABEL: func.func @keep_shared_dequantize
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.mul(
// CHECK:         return %[[R]], %[[DQ]]
func.func @keep_shared_dequantize(%ctx: !hip.context, %x: tensor<2x3xui8>)
    -> (tensor<2x3xf32>, tensor<2x3xf32>) {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r, %dq : tensor<2x3xf32>, tensor<2x3xf32>
}

// -----

// KEEP: no zero point operand to replace.
// CHECK-LABEL: func.func @keep_add_without_zero_point
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.add(
// CHECK:         return %[[R]]
func.func @keep_add_without_zero_point(%ctx: !hip.context,
                                       %x: tensor<2x3xi8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %k = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xi8>, tensor<f32>)
      outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.add(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// DQ - Mul - Q where the quantize has the scaled parameters: the mul goes into
// the dequantize, and the pair that is left is a round trip.
// CHECK-LABEL: func.func @mul_then_matching_quantize
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3xui8>) -> tensor<2x3xui8> {
// CHECK-NEXT:    return %[[X]] : tensor<2x3xui8>
// CHECK-NEXT:  }
func.func @mul_then_matching_quantize(%ctx: !hip.context,
                                      %x: tensor<2x3xui8>) -> tensor<2x3xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %scale2 = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale2 : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e2 : tensor<2x3xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x3xui8>
  return %q : tensor<2x3xui8>
}

// -----

// Two ops in a row: both go into the dequantize, the mul first.
// CHECK-LABEL: func.func @mul_then_add
// CHECK-DAG:     %[[S:.*]] = hip.constant {value = dense<2.500000e-01> : tensor<f32>}
// CHECK-DAG:     %[[Z:.*]] = hip.constant {value = dense<8> : tensor<ui8>}
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear(%{{.*}}) ins(%{{.*}}, %[[S]] : tensor<2x3xui8>, tensor<f32>) zero_point(%[[Z]] : tensor<ui8>)
// CHECK-NOT:     hip.{{mul|add}}
// CHECK:         return %[[DQ]] : tensor<2x3xf32>
func.func @mul_then_add(%ctx: !hip.context,
                        %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<10> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
  %c = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %m = hip.mul(%ctx) ins(%dq, %k : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xf32>
  %r = hip.add(%ctx) ins(%m, %c : tensor<2x3xf32>, tensor<f32>)
      outs(%e2 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// A Div by a constant arrives as a mul by the reciprocal of the constant: the
// scale is divided.
// CHECK-LABEL: func.func @mul_by_reciprocal
// CHECK-DAG:     %[[S:.*]] = hip.constant {value = dense<1.250000e-01> : tensor<f32>}
// CHECK-DAG:     %[[Z:.*]] = hip.constant {value = dense<3> : tensor<ui8>}
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear(%{{.*}}) ins(%{{.*}}, %[[S]] : tensor<2x3xui8>, tensor<f32>) zero_point(%[[Z]] : tensor<ui8>)
// CHECK-NOT:     hip.{{mul|reciprocal}}
// CHECK:         return %[[DQ]] : tensor<2x3xf32>
func.func @mul_by_reciprocal(%ctx: !hip.context,
                             %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<7.500000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<6.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %ek = tensor.empty() : tensor<f32>
  %inv = hip.reciprocal(%ctx) ins(%k : tensor<f32>) outs(%ek : tensor<f32>) : tensor<f32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%inv, %dq : tensor<f32>, tensor<2x3xf32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: the reciprocal of a value known only at run time.
// CHECK-LABEL: func.func @keep_runtime_reciprocal
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.mul(
// CHECK:         return %[[R]]
func.func @keep_runtime_reciprocal(%ctx: !hip.context, %x: tensor<2x3xui8>,
                                   %k: tensor<f32>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<7.500000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %ek = tensor.empty() : tensor<f32>
  %inv = hip.reciprocal(%ctx) ins(%k : tensor<f32>) outs(%ek : tensor<f32>) : tensor<f32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.mul(%ctx) ins(%dq, %inv : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// KEEP: an add of the reciprocal of a constant is not taken, only a mul.
// CHECK-LABEL: func.func @keep_add_of_reciprocal
// CHECK:         hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.add(
// CHECK:         return %[[R]]
func.func @keep_add_of_reciprocal(%ctx: !hip.context,
                                  %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<10> : tensor<ui8>} : tensor<ui8>
  %k = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %ek = tensor.empty() : tensor<f32>
  %inv = hip.reciprocal(%ctx) ins(%k : tensor<f32>) outs(%ek : tensor<f32>) : tensor<f32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.add(%ctx) ins(%dq, %inv : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}
