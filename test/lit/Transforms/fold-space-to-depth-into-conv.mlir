// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fold-space-to-depth-into-conv turns a convolution of a space-to-depth of
// x into a convolution of x with an r times larger kernel and stride, and the
// filter taps moved to the phase each input channel reads. It follows the
// elements, so a Focus layer (strided slices and a concat) and SpaceToDepth
// (reshape / transpose / reshape) are the same case.

// RUN: hip-mlir-opt %s --hip-fold-space-to-depth-into-conv --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-fold-space-to-depth-into-conv --verify-each -o %t.again
// RUN: diff %t %t.again

// A Focus layer: phases (0, 0), (1, 0), (0, 1), (1, 1) on the channels, and a
// 1x1 conv with weights 1, 2, 3, 4 for them. The 2x2 / 2 conv of x holds tap
// (dy, dx) of each phase: [[1, 3], [2, 4]].
// CHECK-LABEL: func.func @focus
// CHECK-SAME: %[[X:[^:]*]]: tensor<1x1x4x4xf32>
// CHECK: %[[W:.*]] = hip.constant {value = dense<{{\[\[\[\[}}1.000000e+00, 3.000000e+00], [2.000000e+00, 4.000000e+00]]]]> : tensor<1x1x2x2xf32>}
// CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%[[X]], %[[W]] : tensor<1x1x4x4xf32>, tensor<1x1x2x2xf32>)
// CHECK-SAME: kernel_shape = [2, 2]
// CHECK-SAME: pads = [0, 0, 0, 0]
// CHECK-SAME: strides = [2, 2]
// CHECK: return %[[Y]]
func.func @focus(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
    -> tensor<1x1x2x2xf32> {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s1 = tensor.extract_slice %x[0, 0, 1, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s2 = tensor.extract_slice %x[0, 0, 0, 1] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s3 = tensor.extract_slice %x[0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %ec = tensor.empty() : tensor<1x4x2x2xf32>
  %f = hip.concat(%ctx) ins(%s0, %s1, %s2, %s3 : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>)
      outs(%ec : tensor<1x4x2x2xf32>) {axis = 1 : i64} : tensor<1x4x2x2xf32>
  %w = hip.constant {value = dense<[[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]]> : tensor<1x4x1x1xf32>} : tensor<1x4x1x1xf32>
  %e = tensor.empty() : tensor<1x1x2x2xf32>
  %y = hip.conv(%ctx) ins(%f, %w : tensor<1x4x2x2xf32>, tensor<1x4x1x1xf32>) outs(%e : tensor<1x1x2x2xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64}
      : tensor<1x1x2x2xf32>
  return %y : tensor<1x1x2x2xf32>
}

// SpaceToDepth as converted (channel = (dy * 2 + dx) * C + c), a 3x3 conv
// with pads 1 and a bias: kernel 6, stride 2, pads 2; the bias stays.
// CHECK-LABEL: func.func @space_to_depth
// CHECK-SAME: %[[X:[^:]*]]: tensor<2x3x8x8xf16>
// CHECK: %[[W:.*]] = hip.constant {value = dense<{{.*}}> : tensor<16x3x6x6xf16>}
// CHECK: hip.conv(%{{.*}}) ins(%[[X]], %[[W]], %{{.*}} : tensor<2x3x8x8xf16>, tensor<16x3x6x6xf16>, tensor<16xf16>)
// CHECK-SAME: kernel_shape = [6, 6]
// CHECK-SAME: pads = [2, 2, 2, 2]
// CHECK-SAME: strides = [2, 2]
// CHECK-NOT: hip.transpose
func.func @space_to_depth(%ctx: !hip.context, %x: tensor<2x3x8x8xf16>,
                          %b: tensor<16xf16>) -> tensor<2x16x4x4xf16> {
  %ex = tensor.expand_shape %x [[0], [1], [2, 3], [4, 5]] output_shape [2, 3, 4, 2, 4, 2] : tensor<2x3x8x8xf16> into tensor<2x3x4x2x4x2xf16>
  %et = tensor.empty() : tensor<2x2x2x3x4x4xf16>
  %t = hip.transpose(%ctx) ins(%ex : tensor<2x3x4x2x4x2xf16>) outs(%et : tensor<2x2x2x3x4x4xf16>) {perm = [0, 3, 5, 1, 2, 4]} : tensor<2x2x2x3x4x4xf16>
  %s = tensor.collapse_shape %t [[0], [1, 2, 3], [4], [5]] : tensor<2x2x2x3x4x4xf16> into tensor<2x12x4x4xf16>
  %w = hip.constant {value = dense<0.5> : tensor<16x12x3x3xf16>} : tensor<16x12x3x3xf16>
  %e = tensor.empty() : tensor<2x16x4x4xf16>
  %y = hip.conv(%ctx) ins(%s, %w, %b : tensor<2x12x4x4xf16>, tensor<16x12x3x3xf16>, tensor<16xf16>) outs(%e : tensor<2x16x4x4xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64}
      : tensor<2x16x4x4xf16>
  return %y : tensor<2x16x4x4xf16>
}

// A phase read by two channels: their weights add up (1 + 5 at tap (0, 0)).
// CHECK-LABEL: func.func @repeated_phase
// CHECK: hip.constant {value = dense<{{\[\[\[\[}}6.000000e+00, 3.000000e+00], [2.000000e+00, 4.000000e+00]]]]> : tensor<1x1x2x2xf32>}
// CHECK-NOT: hip.concat
func.func @repeated_phase(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
    -> tensor<1x1x2x2xf32> {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s1 = tensor.extract_slice %x[0, 0, 1, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s2 = tensor.extract_slice %x[0, 0, 0, 1] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s3 = tensor.extract_slice %x[0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %ec = tensor.empty() : tensor<1x5x2x2xf32>
  %f = hip.concat(%ctx) ins(%s0, %s1, %s2, %s3, %s0 : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>)
      outs(%ec : tensor<1x5x2x2xf32>) {axis = 1 : i64} : tensor<1x5x2x2xf32>
  %w = hip.constant {value = dense<[[[[1.0]], [[2.0]], [[3.0]], [[4.0]], [[5.0]]]]> : tensor<1x5x1x1xf32>} : tensor<1x5x1x1xf32>
  %e = tensor.empty() : tensor<1x1x2x2xf32>
  %y = hip.conv(%ctx) ins(%f, %w : tensor<1x5x2x2xf32>, tensor<1x5x1x1xf32>) outs(%e : tensor<1x1x2x2xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64}
      : tensor<1x1x2x2xf32>
  return %y : tensor<1x1x2x2xf32>
}

// KEEP: the two f16 weights of the repeated phase add up to 80000, which is
// not finite in f16, although each convolution result is.
// CHECK-LABEL: func.func @repeated_phase_overflow
// CHECK: hip.concat
// CHECK: hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x5x2x2xf16>, tensor<1x5x1x1xf16>)
func.func @repeated_phase_overflow(%ctx: !hip.context, %x: tensor<1x1x4x4xf16>)
    -> tensor<1x1x2x2xf16> {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf16> to tensor<1x1x2x2xf16>
  %s1 = tensor.extract_slice %x[0, 0, 1, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf16> to tensor<1x1x2x2xf16>
  %s2 = tensor.extract_slice %x[0, 0, 0, 1] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf16> to tensor<1x1x2x2xf16>
  %s3 = tensor.extract_slice %x[0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf16> to tensor<1x1x2x2xf16>
  %ec = tensor.empty() : tensor<1x5x2x2xf16>
  %f = hip.concat(%ctx) ins(%s0, %s1, %s2, %s3, %s0 : tensor<1x1x2x2xf16>, tensor<1x1x2x2xf16>, tensor<1x1x2x2xf16>, tensor<1x1x2x2xf16>, tensor<1x1x2x2xf16>)
      outs(%ec : tensor<1x5x2x2xf16>) {axis = 1 : i64} : tensor<1x5x2x2xf16>
  %w = hip.constant {value = dense<[[[[40000.0]], [[2.0]], [[3.0]], [[4.0]], [[40000.0]]]]> : tensor<1x5x1x1xf16>} : tensor<1x5x1x1xf16>
  %e = tensor.empty() : tensor<1x1x2x2xf16>
  %y = hip.conv(%ctx) ins(%f, %w : tensor<1x5x2x2xf16>, tensor<1x5x1x1xf16>) outs(%e : tensor<1x1x2x2xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64}
      : tensor<1x1x2x2xf16>
  return %y : tensor<1x1x2x2xf16>
}

// KEEP: two of the four phases. The folded filter would be half zeros, twice
// the arithmetic of the convolution it replaces.
// CHECK-LABEL: func.func @missing_phases
// CHECK: hip.concat
// CHECK: hip.conv
// CHECK-SAME: kernel_shape = [1, 1]
func.func @missing_phases(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
    -> tensor<1x1x2x2xf32> {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s1 = tensor.extract_slice %x[0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %ec = tensor.empty() : tensor<1x2x2x2xf32>
  %f = hip.concat(%ctx) ins(%s0, %s1 : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>)
      outs(%ec : tensor<1x2x2x2xf32>) {axis = 1 : i64} : tensor<1x2x2x2xf32>
  %w = hip.constant {value = dense<[[[[5.0]], [[7.0]]]]> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %e = tensor.empty() : tensor<1x1x2x2xf32>
  %y = hip.conv(%ctx) ins(%f, %w : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e : tensor<1x1x2x2xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64}
      : tensor<1x1x2x2xf32>
  return %y : tensor<1x1x2x2xf32>
}

// KEEP: one strided slice in front of a convolution is one phase of four.
// CHECK-LABEL: func.func @single_slice
// CHECK: tensor.extract_slice
// CHECK: hip.conv
// CHECK-SAME: kernel_shape = [1, 1]
func.func @single_slice(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
    -> tensor<1x1x2x2xf32> {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %w = hip.constant {value = dense<[[[[5.0]]]]> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %e = tensor.empty() : tensor<1x1x2x2xf32>
  %y = hip.conv(%ctx) ins(%s0, %w : tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) outs(%e : tensor<1x1x2x2xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64}
      : tensor<1x1x2x2xf32>
  return %y : tensor<1x1x2x2xf32>
}

// KEEP: the Focus of the first case with a second reader of the concat, which
// would stay next to the larger convolution.
// CHECK-LABEL: func.func @second_reader
// CHECK: %[[F:.*]] = hip.concat
// CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%[[F]],
// CHECK-SAME: kernel_shape = [1, 1]
// CHECK: return %[[Y]], %[[F]]
func.func @second_reader(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
    -> (tensor<1x1x2x2xf32>, tensor<1x4x2x2xf32>) {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s1 = tensor.extract_slice %x[0, 0, 1, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s2 = tensor.extract_slice %x[0, 0, 0, 1] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s3 = tensor.extract_slice %x[0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %ec = tensor.empty() : tensor<1x4x2x2xf32>
  %f = hip.concat(%ctx) ins(%s0, %s1, %s2, %s3 : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>)
      outs(%ec : tensor<1x4x2x2xf32>) {axis = 1 : i64} : tensor<1x4x2x2xf32>
  %w = hip.constant {value = dense<[[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]]> : tensor<1x4x1x1xf32>} : tensor<1x4x1x1xf32>
  %e = tensor.empty() : tensor<1x1x2x2xf32>
  %y = hip.conv(%ctx) ins(%f, %w : tensor<1x4x2x2xf32>, tensor<1x4x1x1xf32>) outs(%e : tensor<1x1x2x2xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64}
      : tensor<1x1x2x2xf32>
  return %y, %f : tensor<1x1x2x2xf32>, tensor<1x4x2x2xf32>
}

// KEEP: the slices start at 0 and 2 on the rows, which is not one phase of
// a block-2 split (an offset of 2 is a different row of the same phase).
// CHECK-LABEL: func.func @not_a_phase
// CHECK: hip.concat
// CHECK: hip.conv
// CHECK-SAME: kernel_shape = [1, 1]
func.func @not_a_phase(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
    -> tensor<1x1x2x2xf32> {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s1 = tensor.extract_slice %x[0, 0, 2, 0] [1, 1, 2, 2] [1, 1, 1, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %ec = tensor.empty() : tensor<1x2x2x2xf32>
  %f = hip.concat(%ctx) ins(%s0, %s1 : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>)
      outs(%ec : tensor<1x2x2x2xf32>) {axis = 1 : i64} : tensor<1x2x2x2xf32>
  %w = hip.constant {value = dense<1.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %e = tensor.empty() : tensor<1x1x2x2xf32>
  %y = hip.conv(%ctx) ins(%f, %w : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e : tensor<1x1x2x2xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64}
      : tensor<1x1x2x2xf32>
  return %y : tensor<1x1x2x2xf32>
}

// KEEP: a grouped convolution, and one whose filter is an argument.
// CHECK-LABEL: func.func @grouped
// CHECK: hip.concat
// CHECK-LABEL: func.func @filter_argument
// CHECK: hip.concat
func.func @grouped(%ctx: !hip.context, %x: tensor<1x2x4x4xf32>)
    -> tensor<1x2x2x2xf32> {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 2, 2, 2] [1, 1, 2, 2] : tensor<1x2x4x4xf32> to tensor<1x2x2x2xf32>
  %s1 = tensor.extract_slice %x[0, 0, 1, 1] [1, 2, 2, 2] [1, 1, 2, 2] : tensor<1x2x4x4xf32> to tensor<1x2x2x2xf32>
  %ec = tensor.empty() : tensor<1x4x2x2xf32>
  %f = hip.concat(%ctx) ins(%s0, %s1 : tensor<1x2x2x2xf32>, tensor<1x2x2x2xf32>)
      outs(%ec : tensor<1x4x2x2xf32>) {axis = 1 : i64} : tensor<1x4x2x2xf32>
  %w = hip.constant {value = dense<1.0> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
  %e = tensor.empty() : tensor<1x2x2x2xf32>
  %y = hip.conv(%ctx) ins(%f, %w : tensor<1x4x2x2xf32>, tensor<2x2x1x1xf32>) outs(%e : tensor<1x2x2x2xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 2 : i64}
      : tensor<1x2x2x2xf32>
  return %y : tensor<1x2x2x2xf32>
}

func.func @filter_argument(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>,
                           %w: tensor<1x2x1x1xf32>) -> tensor<1x1x2x2xf32> {
  %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %s1 = tensor.extract_slice %x[0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 2, 2] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
  %ec = tensor.empty() : tensor<1x2x2x2xf32>
  %f = hip.concat(%ctx) ins(%s0, %s1 : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>)
      outs(%ec : tensor<1x2x2x2xf32>) {axis = 1 : i64} : tensor<1x2x2x2xf32>
  %e = tensor.empty() : tensor<1x1x2x2xf32>
  %y = hip.conv(%ctx) ins(%f, %w : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>) outs(%e : tensor<1x1x2x2xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64}
      : tensor<1x1x2x2xf32>
  return %y : tensor<1x1x2x2xf32>
}

// KEEP: a batch of zero. There is no element to follow through the moves.
// CHECK-LABEL: func.func @zero_batch
// CHECK: hip.transpose
// CHECK: hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<0x12x4x4xf16>, tensor<16x12x3x3xf16>, tensor<16xf16>)
func.func @zero_batch(%ctx: !hip.context, %x: tensor<0x3x8x8xf16>,
                          %b: tensor<16xf16>) -> tensor<0x16x4x4xf16> {
  %ex = tensor.expand_shape %x [[0], [1], [2, 3], [4, 5]] output_shape [0, 3, 4, 2, 4, 2] : tensor<0x3x8x8xf16> into tensor<0x3x4x2x4x2xf16>
  %et = tensor.empty() : tensor<0x2x2x3x4x4xf16>
  %t = hip.transpose(%ctx) ins(%ex : tensor<0x3x4x2x4x2xf16>) outs(%et : tensor<0x2x2x3x4x4xf16>) {perm = [0, 3, 5, 1, 2, 4]} : tensor<0x2x2x3x4x4xf16>
  %s = tensor.collapse_shape %t [[0], [1, 2, 3], [4], [5]] : tensor<0x2x2x3x4x4xf16> into tensor<0x12x4x4xf16>
  %w = hip.constant {value = dense<0.5> : tensor<16x12x3x3xf16>} : tensor<16x12x3x3xf16>
  %e = tensor.empty() : tensor<0x16x4x4xf16>
  %y = hip.conv(%ctx) ins(%s, %w, %b : tensor<0x12x4x4xf16>, tensor<16x12x3x3xf16>, tensor<16xf16>) outs(%e : tensor<0x16x4x4xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64}
      : tensor<0x16x4x4xf16>
  return %y : tensor<0x16x4x4xf16>
}
