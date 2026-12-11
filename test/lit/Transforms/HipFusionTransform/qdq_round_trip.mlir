// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A layout op only moves elements, so with identical parameters on both ends
// the Q/DQ pair is a no-op and the op can run on the quantized tensor. Every
// case here therefore expects the dequantize and the quantize to be gone, not
// replaced by a fused op.
//
// The scale and zero point are one shared constant per case, because the two
// ends agreeing is the whole precondition. The two negative cases at the end
// are the same chains with one parameter perturbed.
//
// Storage width is deliberately not part of the match, unlike the hip.q*
// fusions: no new kernel is involved, only the layout op's existing lowering.
//
// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// hip.transpose is a DPS op, so the rebuilt copy needs a fresh init carrying
// the quantized element type.
// CHECK-LABEL: func.func @qdq_transpose
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x2x3x4xui16>) -> tensor<1x3x2x4xui16> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x3x2x4xui16>
// CHECK-NEXT:    %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[X]] : tensor<1x2x3x4xui16>) outs(%[[INIT]] : tensor<1x3x2x4xui16>) {perm = [0, 2, 1, 3]} : tensor<1x3x2x4xui16>
// CHECK-NEXT:    return %[[T]] : tensor<1x3x2x4xui16>
// CHECK-NEXT:  }
func.func @qdq_transpose(%ctx: !hip.context,
                         %x: tensor<1x2x3x4xui16>) -> tensor<1x3x2x4xui16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>

  %e0 = tensor.empty() : tensor<1x2x3x4xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x2x3x4xui16>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e0 : tensor<1x2x3x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x3x4xf32>

  %e1 = tensor.empty() : tensor<1x3x2x4xf32>
  %t = hip.transpose(%ctx) ins(%dq : tensor<1x2x3x4xf32>)
      outs(%e1 : tensor<1x3x2x4xf32>) {perm = [0, 2, 1, 3]}
      : tensor<1x3x2x4xf32>

  %e2 = tensor.empty() : tensor<1x3x2x4xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%t, %scale : tensor<1x3x2x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e2 : tensor<1x3x2x4xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<1x3x2x4xui16>

  return %q : tensor<1x3x2x4xui16>
}

// -----

// onnx.Squeeze, Reshape and Flatten all converge on tensor.collapse_shape, so
// one case covers what took three patterns at the ONNX layer. Being pure
// metadata it carries no init, only a reassociation that survives untouched.
// CHECK-LABEL: func.func @qdq_collapse_shape
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x1x3xui16>) -> tensor<2x3xui16> {
// CHECK-NEXT:    %[[C:.*]] = tensor.collapse_shape %[[X]] {{\[}}[0, 1], [2]] : tensor<2x1x3xui16> into tensor<2x3xui16>
// CHECK-NEXT:    return %[[C]] : tensor<2x3xui16>
// CHECK-NEXT:  }
func.func @qdq_collapse_shape(%ctx: !hip.context,
                              %x: tensor<2x1x3xui16>) -> tensor<2x3xui16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>

  %e0 = tensor.empty() : tensor<2x1x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x1x3xui16>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e0 : tensor<2x1x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x1x3xf32>

  %c = tensor.collapse_shape %dq [[0, 1], [2]]
      : tensor<2x1x3xf32> into tensor<2x3xf32>

  %e1 = tensor.empty() : tensor<2x3xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%c, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e1 : tensor<2x3xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<2x3xui16>

  return %q : tensor<2x3xui16>
}

// -----

// The expanding direction, where output_shape also has to carry over.
// CHECK-LABEL: func.func @qdq_expand_shape
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3xui16>) -> tensor<2x1x3xui16> {
// CHECK-NEXT:    %[[E:.*]] = tensor.expand_shape %[[X]] {{\[}}[0, 1], [2]] output_shape [2, 1, 3] : tensor<2x3xui16> into tensor<2x1x3xui16>
// CHECK-NEXT:    return %[[E]] : tensor<2x1x3xui16>
// CHECK-NEXT:  }
func.func @qdq_expand_shape(%ctx: !hip.context,
                            %x: tensor<2x3xui16>) -> tensor<2x1x3xui16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>

  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui16>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>

  %e = tensor.expand_shape %dq [[0, 1], [2]] output_shape [2, 1, 3]
      : tensor<2x3xf32> into tensor<2x1x3xf32>

  %e1 = tensor.empty() : tensor<2x1x3xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%e, %scale : tensor<2x1x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e1 : tensor<2x1x3xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<2x1x3xui16>

  return %q : tensor<2x1x3xui16>
}

// -----

// onnx.Identity is replaced by its operand during conversion, so what used to
// be a three-op chain arrives as an adjacent pair with nothing between it.
// There is no op left to rebuild: the quantize's users read the dequantize's
// input directly.
// CHECK-LABEL: func.func @qdq_pair
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3xui16>) -> tensor<2x3xui16> {
// CHECK-NEXT:    return %[[X]] : tensor<2x3xui16>
// CHECK-NEXT:  }
func.func @qdq_pair(%ctx: !hip.context,
                    %x: tensor<2x3xui16>) -> tensor<2x3xui16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>

  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui16>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>

  %e1 = tensor.empty() : tensor<2x3xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%dq, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e1 : tensor<2x3xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<2x3xui16>

  return %q : tensor<2x3xui16>
}

// -----

// Signed 8-bit storage takes the same path: the elimination leans on the
// layout op's own lowering, which is width-agnostic, so nothing about the
// match is pinned to one width or signedness.
// CHECK-LABEL: func.func @qdq_transpose_i8
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3xi8>) -> tensor<3x2xi8> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<3x2xi8>
// CHECK-NEXT:    %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[X]] : tensor<2x3xi8>) outs(%[[INIT]] : tensor<3x2xi8>) {perm = [1, 0]} : tensor<3x2xi8>
// CHECK-NEXT:    return %[[T]] : tensor<3x2xi8>
// CHECK-NEXT:  }
func.func @qdq_transpose_i8(%ctx: !hip.context,
                            %x: tensor<2x3xi8>) -> tensor<3x2xi8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<-5> : tensor<i8>} : tensor<i8>

  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xi8>, tensor<f32>)
      zero_point(%zp : tensor<i8>)
      outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>

  %e1 = tensor.empty() : tensor<3x2xf32>
  %t = hip.transpose(%ctx) ins(%dq : tensor<2x3xf32>)
      outs(%e1 : tensor<3x2xf32>) {perm = [1, 0]} : tensor<3x2xf32>

  %e2 = tensor.empty() : tensor<3x2xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%t, %scale : tensor<3x2xf32>, tensor<f32>)
      zero_point(%zp : tensor<i8>)
      outs(%e2 : tensor<3x2xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<3x2xi8>

  return %q : tensor<3x2xi8>
}

// -----

// Different scales make the pair a real requantization, not a round trip, so
// all three ops have to survive.
// CHECK-LABEL: func.func @different_scale_stays_unfused
// CHECK:         hip.dequantize_linear
// CHECK:         hip.transpose
// CHECK:         hip.quantize_linear
func.func @different_scale_stays_unfused(%ctx: !hip.context,
                                         %x: tensor<2x3xui16>) -> tensor<3x2xui16> {
  %in_s = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %out_s = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>

  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x3xui16>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>

  %e1 = tensor.empty() : tensor<3x2xf32>
  %t = hip.transpose(%ctx) ins(%dq : tensor<2x3xf32>)
      outs(%e1 : tensor<3x2xf32>) {perm = [1, 0]} : tensor<3x2xf32>

  %e2 = tensor.empty() : tensor<3x2xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%t, %out_s : tensor<3x2xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e2 : tensor<3x2xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<3x2xui16>

  return %q : tensor<3x2xui16>
}

// -----

// Same for a shifted zero point: the codes come back offset by one, which a
// bare collapse_shape would not reproduce.
// CHECK-LABEL: func.func @different_zp_stays_unfused
// CHECK:         hip.dequantize_linear
// CHECK:         tensor.collapse_shape
// CHECK:         hip.quantize_linear
func.func @different_zp_stays_unfused(%ctx: !hip.context,
                                      %x: tensor<2x1x3xui16>) -> tensor<2x3xui16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %out_z = hip.constant {value = dense<32769> : tensor<ui16>} : tensor<ui16>

  %e0 = tensor.empty() : tensor<2x1x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x1x3xui16>, tensor<f32>)
      zero_point(%in_z : tensor<ui16>)
      outs(%e0 : tensor<2x1x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x1x3xf32>

  %c = tensor.collapse_shape %dq [[0, 1], [2]]
      : tensor<2x1x3xf32> into tensor<2x3xf32>

  %e1 = tensor.empty() : tensor<2x3xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%c, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui16>)
      outs(%e1 : tensor<2x3xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<2x3xui16>

  return %q : tensor<2x3xui16>
}

// -----

// A pad copies its input elements and fills the others with one value, so it
// runs on the quantized tensor with the code of that value as the fill:
// 1.0 / 0.125 + 128 = 136.
// CHECK-LABEL: func.func @qdq_pad_fill_operand
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x2x4x4xui8>) -> tensor<1x2x6x6xui8> {
// CHECK-NEXT:    %[[PADS:.*]] = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x2x6x6xui8>
// CHECK-NEXT:    %[[C:.*]] = hip.constant {value = dense<136> : tensor<ui8>} : tensor<ui8>
// CHECK-NEXT:    %[[P:.*]] = hip.pad(%[[CTX]]) ins(%[[X]], %[[PADS]] : tensor<1x2x4x4xui8>, tensor<8xi64>) cval(%[[C]] : tensor<ui8>) outs(%[[INIT]] : tensor<1x2x6x6xui8>) : tensor<1x2x6x6xui8>
// CHECK-NEXT:    return %[[P]] : tensor<1x2x6x6xui8>
// CHECK-NEXT:  }
func.func @qdq_pad_fill_operand(%ctx: !hip.context,
    %x: tensor<1x2x4x4xui8>) -> tensor<1x2x6x6xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
  %c = hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<1x2x4x4xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x2x4x4xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<1x2x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>

  %e1 = tensor.empty() : tensor<1x2x6x6xf32>
  %p = hip.pad(%ctx) ins(%dq, %pads : tensor<1x2x4x4xf32>, tensor<8xi64>)
      cval(%c : tensor<f32>)
      outs(%e1 : tensor<1x2x6x6xf32>) : tensor<1x2x6x6xf32>

  %e2 = tensor.empty() : tensor<1x2x6x6xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x2x6x6xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<1x2x6x6xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<1x2x6x6xui8>

  return %q : tensor<1x2x6x6xui8>
}

// -----

// The fill as `static_constant_value`: -100.0 / 0.125 - 3 saturates at the
// lowest i8 code.
// CHECK-LABEL: func.func @qdq_pad_static_fill_i8
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x2x4x4xi8>) -> tensor<1x2x6x6xi8> {
// CHECK-NEXT:    %[[PADS:.*]] = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x2x6x6xi8>
// CHECK-NEXT:    %[[P:.*]] = hip.pad(%[[CTX]]) ins(%[[X]], %[[PADS]] : tensor<1x2x4x4xi8>, tensor<8xi64>) outs(%[[INIT]] : tensor<1x2x6x6xi8>) {static_constant_value = -128 : i8, static_lower_pads = array<i64: 0, 0, 1, 1>} : tensor<1x2x6x6xi8>
// CHECK-NEXT:    return %[[P]] : tensor<1x2x6x6xi8>
// CHECK-NEXT:  }
func.func @qdq_pad_static_fill_i8(%ctx: !hip.context,
    %x: tensor<1x2x4x4xi8>) -> tensor<1x2x6x6xi8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<-3> : tensor<i8>} : tensor<i8>
  %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>

  %e0 = tensor.empty() : tensor<1x2x4x4xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x2x4x4xi8>, tensor<f32>)
      zero_point(%zp : tensor<i8>)
      outs(%e0 : tensor<1x2x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>

  %e1 = tensor.empty() : tensor<1x2x6x6xf32>
  %p = hip.pad(%ctx) ins(%dq, %pads : tensor<1x2x4x4xf32>, tensor<8xi64>)
      outs(%e1 : tensor<1x2x6x6xf32>)
      {static_constant_value = -1.000000e+02 : f32, static_lower_pads = array<i64: 0, 0, 1, 1>} : tensor<1x2x6x6xf32>

  %e2 = tensor.empty() : tensor<1x2x6x6xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x2x6x6xf32>, tensor<f32>)
      zero_point(%zp : tensor<i8>)
      outs(%e2 : tensor<1x2x6x6xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<1x2x6x6xi8>

  return %q : tensor<1x2x6x6xi8>
}

// -----

// No fill given means 0.0, whose code is the zero point. With
// `static_lower_pads` the code goes into `static_constant_value`.
// CHECK-LABEL: func.func @qdq_pad_default_fill_static
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x2x4x4xui16>) -> tensor<1x2x6x6xui16> {
// CHECK-NEXT:    %[[PADS:.*]] = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x2x6x6xui16>
// CHECK-NEXT:    %[[P:.*]] = hip.pad(%[[CTX]]) ins(%[[X]], %[[PADS]] : tensor<1x2x4x4xui16>, tensor<8xi64>) outs(%[[INIT]] : tensor<1x2x6x6xui16>) {static_constant_value = 32768 : ui16, static_lower_pads = array<i64: 0, 0, 1, 1>} : tensor<1x2x6x6xui16>
// CHECK-NEXT:    return %[[P]] : tensor<1x2x6x6xui16>
// CHECK-NEXT:  }
func.func @qdq_pad_default_fill_static(%ctx: !hip.context,
    %x: tensor<1x2x4x4xui16>) -> tensor<1x2x6x6xui16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>

  %e0 = tensor.empty() : tensor<1x2x4x4xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x2x4x4xui16>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e0 : tensor<1x2x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>

  %e1 = tensor.empty() : tensor<1x2x6x6xf32>
  %p = hip.pad(%ctx) ins(%dq, %pads : tensor<1x2x4x4xf32>, tensor<8xi64>)
      outs(%e1 : tensor<1x2x6x6xf32>)
      {static_lower_pads = array<i64: 0, 0, 1, 1>} : tensor<1x2x6x6xf32>

  %e2 = tensor.empty() : tensor<1x2x6x6xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x2x6x6xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e2 : tensor<1x2x6x6xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<1x2x6x6xui16>

  return %q : tensor<1x2x6x6xui16>
}

// -----

// Reflect copies input elements only: no fill to convert.
// CHECK-LABEL: func.func @qdq_pad_reflect
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x2x4x4xi16>) -> tensor<1x2x6x6xi16> {
// CHECK-NEXT:    %[[PADS:.*]] = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x2x6x6xi16>
// CHECK-NEXT:    %[[P:.*]] = hip.pad(%[[CTX]]) ins(%[[X]], %[[PADS]] : tensor<1x2x4x4xi16>, tensor<8xi64>) outs(%[[INIT]] : tensor<1x2x6x6xi16>) {mode = "reflect"} : tensor<1x2x6x6xi16>
// CHECK-NEXT:    return %[[P]] : tensor<1x2x6x6xi16>
// CHECK-NEXT:  }
func.func @qdq_pad_reflect(%ctx: !hip.context,
    %x: tensor<1x2x4x4xi16>) -> tensor<1x2x6x6xi16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<5> : tensor<i16>} : tensor<i16>
  %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>

  %e0 = tensor.empty() : tensor<1x2x4x4xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x2x4x4xi16>, tensor<f32>)
      zero_point(%zp : tensor<i16>)
      outs(%e0 : tensor<1x2x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>

  %e1 = tensor.empty() : tensor<1x2x6x6xf32>
  %p = hip.pad(%ctx) ins(%dq, %pads : tensor<1x2x4x4xf32>, tensor<8xi64>)
      outs(%e1 : tensor<1x2x6x6xf32>)
      {mode = "reflect"} : tensor<1x2x6x6xf32>

  %e2 = tensor.empty() : tensor<1x2x6x6xi16>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x2x6x6xf32>, tensor<f32>)
      zero_point(%zp : tensor<i16>)
      outs(%e2 : tensor<1x2x6x6xi16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<1x2x6x6xi16>

  return %q : tensor<1x2x6x6xi16>
}

// -----

// No fill, no `static_lower_pads` and a zero point other than 0: the pad
// would fill with code 0, which is not the code of 0.0, and there is no
// operand to put the right code in.
// CHECK-LABEL: func.func @pad_default_fill_without_static_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[P:.*]] = hip.pad(%{{.*}}) ins(%[[DQ]],
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[P]],
// CHECK:         return %[[Q]]
func.func @pad_default_fill_without_static_stays(%ctx: !hip.context,
    %x: tensor<1x2x4x4xui8>) -> tensor<1x2x6x6xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>

  %e0 = tensor.empty() : tensor<1x2x4x4xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x2x4x4xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<1x2x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>

  %e1 = tensor.empty() : tensor<1x2x6x6xf32>
  %p = hip.pad(%ctx) ins(%dq, %pads : tensor<1x2x4x4xf32>, tensor<8xi64>)
      outs(%e1 : tensor<1x2x6x6xf32>) : tensor<1x2x6x6xf32>

  %e2 = tensor.empty() : tensor<1x2x6x6xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x2x6x6xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<1x2x6x6xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<1x2x6x6xui8>

  return %q : tensor<1x2x6x6xui8>
}

// -----

// A fill that is known only at run time has no code yet.
// CHECK-LABEL: func.func @pad_runtime_fill_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[P:.*]] = hip.pad(%{{.*}}) ins(%[[DQ]],
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[P]],
// CHECK:         return %[[Q]]
func.func @pad_runtime_fill_stays(%ctx: !hip.context,
    %x: tensor<1x2x4x4xui8>,
    %c: tensor<f32>) -> tensor<1x2x6x6xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>

  %e0 = tensor.empty() : tensor<1x2x4x4xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x2x4x4xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<1x2x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x2x4x4xf32>

  %e1 = tensor.empty() : tensor<1x2x6x6xf32>
  %p = hip.pad(%ctx) ins(%dq, %pads : tensor<1x2x4x4xf32>, tensor<8xi64>)
      cval(%c : tensor<f32>)
      outs(%e1 : tensor<1x2x6x6xf32>) : tensor<1x2x6x6xf32>

  %e2 = tensor.empty() : tensor<1x2x6x6xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x2x6x6xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<1x2x6x6xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<1x2x6x6xui8>

  return %q : tensor<1x2x6x6xui8>
}
