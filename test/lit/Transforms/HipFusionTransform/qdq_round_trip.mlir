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
// A max pool is taken the same way (the cases at the end of the file): the
// largest code of a window is the code of its largest value. There the
// storage width does matter: the integer pool kernel has 8 and 16 bits.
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

// A max pool picks the element with the largest value of each window, which
// is the element with the largest code, so it runs on the quantized tensor
// (8- or 16-bit storage, which the integer pool kernel has).
// CHECK-LABEL: func.func @qdq_max_pool
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x4x8x8xui8>) -> tensor<1x4x4x4xui8> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x4x4x4xui8>
// CHECK-NEXT:    %[[P:.*]] = hip.pool(%[[CTX]]) ins(%[[X]] : tensor<1x4x8x8xui8>) outs(%[[INIT]] : tensor<1x4x4x4xui8>) {ceil_mode = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xui8>
// CHECK-NEXT:    return %[[P]] : tensor<1x4x4x4xui8>
// CHECK-NEXT:  }
func.func @qdq_max_pool(%ctx: !hip.context,
    %x: tensor<1x4x8x8xui8>) -> tensor<1x4x4x4xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<1x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x4x8x8xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<1x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x4x8x8xf32>

  %e1 = tensor.empty() : tensor<1x4x4x4xf32>
  %p = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf32>)
      outs(%e1 : tensor<1x4x4x4xf32>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], p = 2 : i64, pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xf32>

  %e2 = tensor.empty() : tensor<1x4x4x4xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x4x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<1x4x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xui8>

  return %q : tensor<1x4x4x4xui8>
}

// -----

// The dequantized tensor is f16, which does not hold every code of a wider
// range and overflows at a large scale, so the float chain and the codes can
// differ: the chain stays.
// CHECK-LABEL: func.func @max_pool_through_f16_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[P:.*]] = hip.pool(%{{.*}}) ins(%[[DQ]] : tensor<1x4x8x8xf16>)
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[P]],
// CHECK:         return %[[Q]]
func.func @max_pool_through_f16_stays(%ctx: !hip.context,
    %x: tensor<1x4x8x8xui8>) -> tensor<1x4x4x4xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<1x4x8x8xf16>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x4x8x8xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<1x4x8x8xf16>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x4x8x8xf16>

  %e1 = tensor.empty() : tensor<1x4x4x4xf16>
  %p = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf16>)
      outs(%e1 : tensor<1x4x4x4xf16>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], p = 2 : i64, pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xf16>

  %e2 = tensor.empty() : tensor<1x4x4x4xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x4x4x4xf16>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<1x4x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xui8>

  return %q : tensor<1x4x4x4xui8>
}

// -----

// A packed int4 dequantize reads two codes per byte; an integer pool on that
// buffer would read the bytes as codes.
// CHECK-LABEL: func.func @max_pool_packed_int4_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[P:.*]] = hip.pool(%{{.*}}) ins(%[[DQ]] : tensor<1x4x8x8xf32>)
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[P]],
// CHECK:         return %[[Q]]
func.func @max_pool_packed_int4_stays(%ctx: !hip.context,
    %x: tensor<1x4x8x8xui8>) -> tensor<1x4x4x4xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<1x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x4x8x8xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<1x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64, packed_int4} : tensor<1x4x8x8xf32>

  %e1 = tensor.empty() : tensor<1x4x4x4xf32>
  %p = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf32>)
      outs(%e1 : tensor<1x4x4x4xf32>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], p = 2 : i64, pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xf32>

  %e2 = tensor.empty() : tensor<1x4x4x4xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x4x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<1x4x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xui8>

  return %q : tensor<1x4x4x4xui8>
}

// -----

// Padded: every window still holds an input element (pad 1 < kernel 3, and
// the last window starts at 2 * 3 - 1 = 5 < 8), and the pool reads no pad
// cell, so the codes are the same.
// CHECK-LABEL: func.func @qdq_max_pool_padded_i8
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x4x8x8xi8>) -> tensor<1x4x4x4xi8> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x4x4x4xi8>
// CHECK-NEXT:    %[[P:.*]] = hip.pool(%[[CTX]]) ins(%[[X]] : tensor<1x4x8x8xi8>) outs(%[[INIT]] : tensor<1x4x4x4xi8>) {ceil_mode = 0 : i64, dilations = [1, 1], kernel_shape = [3, 3], pads = [1, 1, 1, 1], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xi8>
// CHECK-NEXT:    return %[[P]] : tensor<1x4x4x4xi8>
// CHECK-NEXT:  }
func.func @qdq_max_pool_padded_i8(%ctx: !hip.context,
    %x: tensor<1x4x8x8xi8>) -> tensor<1x4x4x4xi8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<-3> : tensor<i8>} : tensor<i8>

  %e0 = tensor.empty() : tensor<1x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x4x8x8xi8>, tensor<f32>)
      zero_point(%zp : tensor<i8>)
      outs(%e0 : tensor<1x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x4x8x8xf32>

  %e1 = tensor.empty() : tensor<1x4x4x4xf32>
  %p = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf32>)
      outs(%e1 : tensor<1x4x4x4xf32>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [1, 1], kernel_shape = [3, 3], p = 2 : i64, pads = [1, 1, 1, 1], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xf32>

  %e2 = tensor.empty() : tensor<1x4x4x4xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x4x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<i8>)
      outs(%e2 : tensor<1x4x4x4xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xi8>

  return %q : tensor<1x4x4x4xi8>
}

// -----

// An average is not a code of the input, so the chain stays.
// The round trip leaves the chain as it is; the pool then takes the two as
// the quantized I/O of its float kernel (qdq_kernel_io.mlir).
// CHECK-LABEL: func.func @average_pool_stays
// CHECK-NOT:     hip.dequantize_linear
// CHECK:         %[[P:.*]] = hip.pool(%{{.*}}) ins(%{{.*}} : tensor<1x4x8x8xui8>)
// CHECK-SAME:    qdq_input_scale
// CHECK-NOT:     hip.quantize_linear
// CHECK:         return %[[P]]
func.func @average_pool_stays(%ctx: !hip.context,
    %x: tensor<1x4x8x8xui8>) -> tensor<1x4x4x4xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<1x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x4x8x8xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<1x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x4x8x8xf32>

  %e1 = tensor.empty() : tensor<1x4x4x4xf32>
  %p = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf32>)
      outs(%e1 : tensor<1x4x4x4xf32>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], p = 2 : i64, pads = [0, 0, 0, 0], pool_mode = 0 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xf32>

  %e2 = tensor.empty() : tensor<1x4x4x4xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x4x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<1x4x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xui8>

  return %q : tensor<1x4x4x4xui8>
}

// -----

// 16-bit storage: the integer pool kernel compares in the storage type.
// CHECK-LABEL: func.func @qdq_max_pool_ui16
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x4x8x8xui16>) -> tensor<1x4x4x4xui16> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x4x4x4xui16>
// CHECK-NEXT:    %[[P:.*]] = hip.pool(%[[CTX]]) ins(%[[X]] : tensor<1x4x8x8xui16>) outs(%[[INIT]] : tensor<1x4x4x4xui16>)
// CHECK-SAME:    pool_mode = 1 : i64
// CHECK-NEXT:    return %[[P]] : tensor<1x4x4x4xui16>
// CHECK-NEXT:  }
func.func @qdq_max_pool_ui16(%ctx: !hip.context,
    %x: tensor<1x4x8x8xui16>) -> tensor<1x4x4x4xui16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>

  %e0 = tensor.empty() : tensor<1x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x4x8x8xui16>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e0 : tensor<1x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x4x8x8xf32>

  %e1 = tensor.empty() : tensor<1x4x4x4xf32>
  %p = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf32>)
      outs(%e1 : tensor<1x4x4x4xf32>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], p = 2 : i64, pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xf32>

  %e2 = tensor.empty() : tensor<1x4x4x4xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x4x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui16>)
      outs(%e2 : tensor<1x4x4x4xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xui16>

  return %q : tensor<1x4x4x4xui16>
}

// -----

// ceil_mode with stride 3 on 8 elements: the fourth window starts at
// 3 * 3 = 9, past the input, and holds pad cells only. The float kernel
// writes the lowest float there and the integer kernel 0.
// The round trip leaves the chain as it is; the pool then takes the two as
// the quantized I/O of its float kernel (qdq_kernel_io.mlir).
// CHECK-LABEL: func.func @max_pool_window_of_pads_stays
// CHECK-NOT:     hip.dequantize_linear
// CHECK:         %[[P:.*]] = hip.pool(%{{.*}}) ins(%{{.*}} : tensor<1x4x8x8xui8>)
// CHECK-SAME:    qdq_input_scale
// CHECK-NOT:     hip.quantize_linear
// CHECK:         return %[[P]]
func.func @max_pool_window_of_pads_stays(%ctx: !hip.context,
    %x: tensor<1x4x8x8xui8>) -> tensor<1x4x4x4xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<1x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x4x8x8xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<1x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x4x8x8xf32>

  %e1 = tensor.empty() : tensor<1x4x4x4xf32>
  %p = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf32>)
      outs(%e1 : tensor<1x4x4x4xf32>)
      {ceil_mode = 1 : i64, count_include_pad = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], p = 2 : i64, pads = [0, 0, 1, 1], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [3, 3]} : tensor<1x4x4x4xf32>

  %e2 = tensor.empty() : tensor<1x4x4x4xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x4x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<1x4x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xui8>

  return %q : tensor<1x4x4x4xui8>
}

// -----

// A dilated window whose two taps straddle the one input element (they read
// -1 and 1): it holds pad cells only, like the window past the end above.
// The round trip leaves the chain as it is; the pool then takes the two as
// the quantized I/O of its float kernel (qdq_kernel_io.mlir).
// CHECK-LABEL: func.func @max_pool_dilated_window_of_pads_stays
// CHECK-NOT:     hip.dequantize_linear
// CHECK:         %[[P:.*]] = hip.pool(%{{.*}}) ins(%{{.*}} : tensor<1x1x1x1xi8>)
// CHECK-SAME:    qdq_input_scale
// CHECK-NOT:     hip.quantize_linear
// CHECK:         return %[[P]]
func.func @max_pool_dilated_window_of_pads_stays(%ctx: !hip.context,
    %x: tensor<1x1x1x1xi8>) -> tensor<1x1x1x1xi8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>

  %e0 = tensor.empty() : tensor<1x1x1x1xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x1x1x1xi8>, tensor<f32>)
      zero_point(%zp : tensor<i8>)
      outs(%e0 : tensor<1x1x1x1xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x1x1x1xf32>

  %e1 = tensor.empty() : tensor<1x1x1x1xf32>
  %p = hip.pool(%ctx) ins(%dq : tensor<1x1x1x1xf32>)
      outs(%e1 : tensor<1x1x1x1xf32>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [2, 2], kernel_shape = [2, 2], p = 2 : i64, pads = [1, 1, 1, 1], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [1, 1]} : tensor<1x1x1x1xf32>

  %e2 = tensor.empty() : tensor<1x1x1x1xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale : tensor<1x1x1x1xf32>, tensor<f32>)
      zero_point(%zp : tensor<i8>)
      outs(%e2 : tensor<1x1x1x1xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x1x1x1xi8>

  return %q : tensor<1x1x1x1xi8>
}

// -----

// A different scale on the quantize: the pool could still run on the codes,
// but a requantization would be left, which this elimination does not
// create.
// The round trip leaves the chain as it is; the pool then takes the two as
// the quantized I/O of its float kernel (qdq_kernel_io.mlir).
// CHECK-LABEL: func.func @max_pool_different_scale_stays
// CHECK-NOT:     hip.dequantize_linear
// CHECK:         %[[P:.*]] = hip.pool(%{{.*}}) ins(%{{.*}} : tensor<1x4x8x8xui8>)
// CHECK-SAME:    qdq_input_scale
// CHECK-NOT:     hip.quantize_linear
// CHECK:         return %[[P]]
func.func @max_pool_different_scale_stays(%ctx: !hip.context,
    %x: tensor<1x4x8x8xui8>) -> tensor<1x4x4x4xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %scale2 = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<1x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<1x4x8x8xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<1x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x4x8x8xf32>

  %e1 = tensor.empty() : tensor<1x4x4x4xf32>
  %p = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf32>)
      outs(%e1 : tensor<1x4x4x4xf32>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], p = 2 : i64, pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xf32>

  %e2 = tensor.empty() : tensor<1x4x4x4xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %scale2 : tensor<1x4x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<1x4x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xui8>

  return %q : tensor<1x4x4x4xui8>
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

// -----

// The largest code of a slice is the code of its largest value, so a
// hip.reduce_max runs on the quantized tensor.
// CHECK-LABEL: func.func @qdq_reduce_max
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x4x8x8xui8>) -> tensor<2x4x1x1xui8> {
// CHECK-NEXT:    %[[AXES:.*]] = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<2x4x1x1xui8>
// CHECK-NEXT:    %[[R:.*]] = hip.reduce_max(%[[CTX]]) ins(%[[X]], %[[AXES]] : tensor<2x4x8x8xui8>, tensor<2xi64>) outs(%[[INIT]] : tensor<2x4x1x1xui8>) : tensor<2x4x1x1xui8>
// CHECK-NEXT:    return %[[R]] : tensor<2x4x1x1xui8>
// CHECK-NEXT:  }
func.func @qdq_reduce_max(%ctx: !hip.context,
    %x: tensor<2x4x8x8xui8>) -> tensor<2x4x1x1xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %axes = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>

  %e0 = tensor.empty() : tensor<2x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x4x8x8xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<2x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x4x8x8xf32>

  %e1 = tensor.empty() : tensor<2x4x1x1xf32>
  %r = hip.reduce_max(%ctx) ins(%dq, %axes : tensor<2x4x8x8xf32>, tensor<2xi64>)
      outs(%e1 : tensor<2x4x1x1xf32>) : tensor<2x4x1x1xf32>

  %e2 = tensor.empty() : tensor<2x4x1x1xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x4x1x1xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<2x4x1x1xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x4x1x1xui8>

  return %q : tensor<2x4x1x1xui8>
}

// -----

// The smallest code likewise, here over the last axis without keepdims and
// with 16-bit storage.
// CHECK-LABEL: func.func @qdq_reduce_min_i16
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x8x16xi16>) -> tensor<2x8xi16> {
// CHECK-NEXT:    %[[AXES:.*]] = hip.constant {value = dense<-1> : tensor<1xi64>} : tensor<1xi64>
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<2x8xi16>
// CHECK-NEXT:    %[[R:.*]] = hip.reduce_min(%[[CTX]]) ins(%[[X]], %[[AXES]] : tensor<2x8x16xi16>, tensor<1xi64>) outs(%[[INIT]] : tensor<2x8xi16>) {keepdims = 0 : i64} : tensor<2x8xi16>
// CHECK-NEXT:    return %[[R]] : tensor<2x8xi16>
// CHECK-NEXT:  }
func.func @qdq_reduce_min_i16(%ctx: !hip.context,
    %x: tensor<2x8x16xi16>) -> tensor<2x8xi16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<-9> : tensor<i16>} : tensor<i16>
  %axes = hip.constant {value = dense<[-1]> : tensor<1xi64>} : tensor<1xi64>

  %e0 = tensor.empty() : tensor<2x8x16xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x8x16xi16>, tensor<f32>)
      zero_point(%zp : tensor<i16>)
      outs(%e0 : tensor<2x8x16xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x8x16xf32>

  %e1 = tensor.empty() : tensor<2x8xf32>
  %r = hip.reduce_min(%ctx) ins(%dq, %axes : tensor<2x8x16xf32>, tensor<1xi64>)
      outs(%e1 : tensor<2x8xf32>) {keepdims = 0 : i64} : tensor<2x8xf32>

  %e2 = tensor.empty() : tensor<2x8xi16>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x8xf32>, tensor<f32>)
      zero_point(%zp : tensor<i16>)
      outs(%e2 : tensor<2x8xi16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<2x8xi16>

  return %q : tensor<2x8xi16>
}

// -----

// A sum of codes is not a code of the input, so the sum does not run on the
// quantized tensor as a max or a min does. The sum takes the two as its
// quantized I/O instead (qdq_reduce.mlir).
// CHECK-LABEL: func.func @reduce_sum_stays
// CHECK-NOT:     hip.dequantize_linear
// CHECK:         %[[Q:.*]] = hip.reduce_sum(%{{.*}}) ins(%{{.*}} : tensor<2x4x8x8xui8>, tensor<2xi64>)
// CHECK-SAME:    qdq_input_scale
// CHECK-NOT:     hip.quantize_linear
// CHECK:         return %[[Q]]
func.func @reduce_sum_stays(%ctx: !hip.context,
    %x: tensor<2x4x8x8xui8>) -> tensor<2x4x1x1xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %axes = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>

  %e0 = tensor.empty() : tensor<2x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x4x8x8xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<2x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x4x8x8xf32>

  %e1 = tensor.empty() : tensor<2x4x1x1xf32>
  %r = hip.reduce_sum(%ctx) ins(%dq, %axes : tensor<2x4x8x8xf32>, tensor<2xi64>)
      outs(%e1 : tensor<2x4x1x1xf32>) : tensor<2x4x1x1xf32>

  %e2 = tensor.empty() : tensor<2x4x1x1xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x4x1x1xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e2 : tensor<2x4x1x1xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2x4x1x1xui8>

  return %q : tensor<2x4x1x1xui8>
}

// -----

// A different zero point on the quantize leaves a requantization, which this
// elimination does not create.
// CHECK-LABEL: func.func @reduce_max_different_zp_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.reduce_max(%{{.*}}) ins(%[[DQ]],
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[R]],
// CHECK:         return %[[Q]]
func.func @reduce_max_different_zp_stays(%ctx: !hip.context,
    %x: tensor<2x4x8x8xui8>) -> tensor<2x4x1x1xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %axes = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>
  %zp2 = hip.constant {value = dense<100> : tensor<ui8>} : tensor<ui8>
  %e0 = tensor.empty() : tensor<2x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x4x8x8xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>)
      outs(%e0 : tensor<2x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x4x8x8xf32>

  %e1 = tensor.empty() : tensor<2x4x1x1xf32>
  %r = hip.reduce_max(%ctx) ins(%dq, %axes : tensor<2x4x8x8xf32>, tensor<2xi64>)
      outs(%e1 : tensor<2x4x1x1xf32>) : tensor<2x4x1x1xf32>

  %e2 = tensor.empty() : tensor<2x4x1x1xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x4x1x1xf32>, tensor<f32>)
      zero_point(%zp2 : tensor<ui8>)
      outs(%e2 : tensor<2x4x1x1xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x4x1x1xui8>

  return %q : tensor<2x4x1x1xui8>
}
