// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify a constant per-channel affine map applied to a convolution's output
// (inference hip.batch_norm, hip.mul / hip.add by a channel-broadcast
// constant) is folded into the filter and bias of the convolution(s)
// producing it, and a constant zero hip.pad of the spatial dims into the
// pads of the convolution reading it, also with a dynamic batch, and that
// the cases where a fold would be wrong or unreadable are left alone.
//
// Every batch-norm case uses scale = [1, 2], B = [0.5, 1], mean = [1, 0],
// var = [3, 0], epsilon = 1, so s = scale / sqrt(var + eps) = [0.5, 2] and
// t = B - mean * s = [0, 1]. The filter is [2, 3] per output channel.
//
// Test cases:
// 1. conv_no_bias        - filter scaled per output channel, t becomes the bias
// 2. conv_with_bias      - existing bias b becomes s * b + t
// 3. add_conv_conv       - both filters scaled, t added to the first conv only
// 4. grouped             - grouped conv folds the same way (per output channel)
// 5. f16                 - folded values are rounded to the filter type
// 6. multi_use           - conv result has a second consumer, BN survives
// 7. dynamic_param       - non-constant BN parameter, BN survives
// 8. memory_filter       - memory-address filter is never read, BN survives
// 9. bn_dynamic_batch    - dynamic batch folds; tensor.dim users of the conv
//                          move to the folded conv
// 10. mul_layer_scale    - conv * [C,1,1] scales filter and bias
// 11. mul_add            - (conv * [1,C,1,1]) + [C,1,1] folds to one conv
// 12. mul_f16_dynamic    - f16, dynamic batch, constant on the lhs, rounding
// 13. mul_scalar         - a scalar scale applies to every channel
// 14. add_memory_filter  - a shift-only fold leaves the filter unread
// 15. mul_add_conv_conv  - a scale through an add of two convs scales both
// 16. mul_multi_use      - conv result has a second consumer, mul survives
// 17. mul_dynamic_scale  - non-constant scale, mul survives
// 18. mul_spatial        - [1,1,H,W] and [W] constants are not per channel
// 19. dynamic_channel    - dynamic channel dim, BN and mul survive
// 20. mul_f16_overflow   - folded filter would round to inf, mul survives
// 21. add_init_alias     - the add writes into a conv result, mul survives
// 22. add_same_conv      - add of one conv result to itself, mul survives
// 23. conv1d             - rank 3: [C,1] folds, [C] (along L) survives
// 24. add_lhs_constant   - t + conv, dynamic batch: t goes into the bias
// 25. mul_identity       - a scale of ones drops the mul, conv unchanged
// 26. bn_add_conv_conv_dynamic - dynamic batch through an add; tensor.dim
//                          users of both convs move to the folded convs
// 27. mul_mixed_type     - an f32 scale on an f16 conv is not folded
// 28. mul_f16_underflow  - every scaled weight of a channel rounds to zero,
//                          mul survives
// 29. mul_f16_subnormal_tail - one small scaled weight turns subnormal next
//                          to a normal one: the channel stays within its
//                          rounding budget and folds
// 30. mul_bf16_underflow - bf16 weights scaled deep into the subnormal range
//                          exceed the rounding budget, mul survives
// 31. add_f16_shift_absorbed - a shift of 2^-12 on a conv bias of 1 is
//                          absorbed by the f16 bias, add survives
// 32. add_f16_shift_on_bias  - a shift the bias represents exactly folds
// 33. add_conv_conv_shift_biasless - through an add, the shift goes to the
//                          conv without a bias, where it is not absorbed
// 34. bn_f16_tiny_shift  - a subnormal shift on a conv without a bias folds:
//                          it rounds, but is not absorbed
// 35. mul_f16_mixed_magnitude - small taps next to a large one round to zero
//                          within the channel's L1 budget: folds (the
//                          documented limit of the normwise bound)
// 36. bn_conv_bias_f32   - BN over a conv with a bias, ordinary magnitudes,
//                          folds although the folded bias rounds
// 37. bn_conv_bias_f16   - the same in f16
// 38. bn_f16_shift_underflow - a shift that rounds to zero in f16 on a conv
//                          without a bias counts as absorbed, BN survives
// 39. mul_f64_underflow_{zero,subnormal} - f64 weights scaled to zero or deep
//                          subnormals are measured against the exact product,
//                          mul survives
// 40. mul_f64            - an f64 scale with normal products folds
// 41. pad_symmetric_bn   - a zero pad becomes the conv's pads, the BN after
//                          the conv folds too
// 42. pad_asymmetric_dynamic_batch - f16 end-only pad, dynamic batch; the
//                          batch query moves to the pad's input
// 43. pad_axes_conv_pads - axes operand, default fill, amounts add to the
//                          conv's pads; a static padded-dim query folds
// 44. pad_*              - non-zero fill, channel pad, crop, second
//                          consumer, reflect mode, dynamic padded-dim query:
//                          the pad stays
// ============================================================================

// RUN: hip-mlir-opt %s --hip-fold-into-conv --canonicalize | FileCheck %s

module {
  // --------------------------------------------------------------------------
  // 1. BN(conv), no conv bias.
  // --------------------------------------------------------------------------
  func.func @conv_no_bias(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i1 : tensor<1x2x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @conv_no_bias
  // CHECK-NOT: hip.batch_norm
  // CHECK-DAG: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]], {{\[}}{{\[}}[6.000000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK-DAG: %[[B:.*]] = hip.constant {value = dense<[0.000000e+00, 1.000000e+00]> : tensor<2xf32>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]], %[[B]] :
  // CHECK-NOT: hip.batch_norm
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 2. BN(conv) with an existing bias b = [1, 1] -> s * b + t = [0.5, 3].
  // --------------------------------------------------------------------------
  func.func @conv_with_bias(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %cb = hip.constant {value = dense<[1.0, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w, %cb : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>, tensor<2xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i1 : tensor<1x2x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @conv_with_bias
  // CHECK-NOT: hip.batch_norm
  // CHECK-DAG: %[[B:.*]] = hip.constant {value = dense<[5.000000e-01, 3.000000e+00]> : tensor<2xf32>}
  // CHECK: hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[B]] :
  // CHECK-NOT: hip.batch_norm

  // --------------------------------------------------------------------------
  // 3. BN(add(conv, conv)): both filters scaled by s; t lands on one bias only.
  // --------------------------------------------------------------------------
  func.func @add_conv_conv(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>,
                           %z: tensor<1x1x4x4xf32>) -> tensor<1x2x4x4xf32> {
    %wa = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %wb = hip.constant {value = dense<[[[[4.0]]], [[[5.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %ca = hip.conv(%ctx) ins(%x, %wa : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %cb = hip.conv(%ctx) ins(%z, %wb : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i2 = tensor.empty() : tensor<1x2x4x4xf32>
    %s = hip.add(%ctx) ins(%ca, %cb : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
        outs(%i2 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %i3 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%s, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i3 : tensor<1x2x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @add_conv_conv
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:.*]]: tensor<1x1x4x4xf32>, %[[Z:.*]]: tensor<1x1x4x4xf32>)
  // CHECK-NOT: hip.batch_norm
  // CHECK-DAG: %[[WA:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]], {{\[}}{{\[}}[6.000000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK-DAG: %[[WB:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[2.000000e+00]]], {{\[}}{{\[}}[1.000000e+01]]]]> : tensor<2x1x1x1xf32>}
  // CHECK-DAG: %[[T:.*]] = hip.constant {value = dense<[0.000000e+00, 1.000000e+00]> : tensor<2xf32>}
  // CHECK-DAG: %[[CA:.*]] = hip.conv(%{{.*}}) ins(%[[X]], %[[WA]], %[[T]] :
  // CHECK-DAG: %[[CB:.*]] = hip.conv(%{{.*}}) ins(%[[Z]], %[[WB]] : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
  // CHECK: %[[S:.*]] = hip.add(%{{.*}}) ins(%[[CA]], %[[CB]] :
  // CHECK-NOT: hip.batch_norm
  // CHECK: return %[[S]]

  // --------------------------------------------------------------------------
  // 4. Grouped conv: the filter is still [M, C/group, ...], scaled per M.
  // --------------------------------------------------------------------------
  func.func @grouped(%ctx: !hip.context, %x: tensor<1x2x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x2x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 2 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i1 : tensor<1x2x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @grouped
  // CHECK-NOT: hip.batch_norm
  // CHECK-DAG: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]], {{\[}}{{\[}}[6.000000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK: hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]], %{{.*}} :{{.*}}group = 2 : i64
  // CHECK-NOT: hip.batch_norm

  // --------------------------------------------------------------------------
  // 5. f16: the folded filter and bias are f16.
  // --------------------------------------------------------------------------
  func.func @f16(%ctx: !hip.context, %x: tensor<1x1x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf16>} : tensor<2xf16>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf16>} : tensor<2xf16>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf16>} : tensor<2xf16>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf16>} : tensor<2xf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf16>, tensor<2x1x1x1xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf16>, tensor<2xf16>, tensor<2xf16>, tensor<2xf16>,
        tensor<2xf16>) outs(%i1 : tensor<1x2x4x4xf16>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @f16
  // CHECK-NOT: hip.batch_norm
  // CHECK-DAG: hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]], {{\[}}{{\[}}[6.000000e+00]]]]> : tensor<2x1x1x1xf16>}
  // CHECK-DAG: hip.constant {value = dense<[0.000000e+00, 1.000000e+00]> : tensor<2xf16>}
  // CHECK: hip.conv
  // CHECK-NOT: hip.batch_norm

  // --------------------------------------------------------------------------
  // 6. The conv result is also returned: rescaling it would change that
  //    consumer, so the batch norm stays.
  // --------------------------------------------------------------------------
  func.func @multi_use(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> (tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>) {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i1 : tensor<1x2x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf32>
    return %y, %c : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @multi_use
  // CHECK: hip.batch_norm

  // --------------------------------------------------------------------------
  // 7. A runtime BN parameter cannot be folded at compile time.
  // --------------------------------------------------------------------------
  func.func @dynamic_param(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>,
                           %scale: tensor<2xf32>) -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i1 : tensor<1x2x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @dynamic_param
  // CHECK: hip.batch_norm

  // --------------------------------------------------------------------------
  // 8. A memory-address filter is process-local; the pass must not
  //    dereference it.
  // --------------------------------------------------------------------------
  func.func @memory_filter(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {memory_address = 4096 : i64, size = 8 : i64} : tensor<2x1x1x1xf32>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i1 : tensor<1x2x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @memory_filter
  // CHECK: hip.constant {memory_address = 4096 : i64
  // CHECK: hip.batch_norm

  // --------------------------------------------------------------------------
  // 9. Dynamic batch: only the channel dim must be static. The conv result is
  //    also read by tensor.dim (for the BN init and as a returned size); the
  //    fold keeps every shape, so those users move to the folded conv.
  // --------------------------------------------------------------------------
  func.func @bn_dynamic_batch(%ctx: !hip.context, %x: tensor<?x1x4x4xf32>)
      -> (tensor<?x2x4x4xf32>, index) {
    %c0 = arith.constant 0 : index
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %n = tensor.dim %x, %c0 : tensor<?x1x4x4xf32>
    %i0 = tensor.empty(%n) : tensor<?x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<?x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<?x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<?x2x4x4xf32>
    %d = tensor.dim %c, %c0 : tensor<?x2x4x4xf32>
    %i1 = tensor.empty(%d) : tensor<?x2x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<?x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i1 : tensor<?x2x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<?x2x4x4xf32>
    return %y, %d : tensor<?x2x4x4xf32>, index
  }

  // CHECK-LABEL: func.func @bn_dynamic_batch
  // CHECK-NOT: hip.batch_norm
  // CHECK-DAG: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]], {{\[}}{{\[}}[6.000000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK-DAG: %[[B:.*]] = hip.constant {value = dense<[0.000000e+00, 1.000000e+00]> : tensor<2xf32>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]], %[[B]] : tensor<?x1x4x4xf32>, tensor<2x1x1x1xf32>, tensor<2xf32>) outs(%{{.*}} : tensor<?x2x4x4xf32>) {{.*}} : tensor<?x2x4x4xf32>
  // CHECK-NOT: hip.batch_norm
  // CHECK: return %[[Y]], %{{.*}} : tensor<?x2x4x4xf32>, index

  // --------------------------------------------------------------------------
  // 10. Layer scale: conv * s with s : [C, 1, 1] = [0.5, 2] scales the filter
  //     and the bias b = [1, 1] -> [0.5, 2].
  // --------------------------------------------------------------------------
  func.func @mul_layer_scale(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %cb = hip.constant {value = dense<[1.0, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %s = hip.constant {value = dense<[[[0.5]], [[2.0]]]> : tensor<2x1x1xf32>} : tensor<2x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w, %cb : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>, tensor<2xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf32>, tensor<2x1x1xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @mul_layer_scale
  // CHECK-NOT: hip.mul
  // CHECK-DAG: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]], {{\[}}{{\[}}[6.000000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK-DAG: %[[B:.*]] = hip.constant {value = dense<[5.000000e-01, 2.000000e+00]> : tensor<2xf32>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]], %[[B]] :
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 11. (conv * s) + t with s : [1, C, 1, 1] = [0.5, 2] and t : [C, 1, 1] =
  //     [1, -1]: the mul folds first, then the add into the same conv.
  // --------------------------------------------------------------------------
  func.func @mul_add(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %s = hip.constant {value = dense<[[[[0.5]], [[2.0]]]]> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
    %t = hip.constant {value = dense<[[[1.0]], [[-1.0]]]> : tensor<2x1x1xf32>} : tensor<2x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %m = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf32>, tensor<1x2x1x1xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %i2 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.add(%ctx) ins(%m, %t : tensor<1x2x4x4xf32>, tensor<2x1x1xf32>)
        outs(%i2 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @mul_add
  // CHECK-NOT: hip.mul
  // CHECK-NOT: hip.add
  // CHECK-DAG: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]], {{\[}}{{\[}}[6.000000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK-DAG: %[[B:.*]] = hip.constant {value = dense<[1.000000e+00, -1.000000e+00]> : tensor<2xf32>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]], %[[B]] :
  // CHECK-NOT: hip.mul
  // CHECK-NOT: hip.add
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 12. f16 with a dynamic batch and the constant as the lhs: s = [3, 0.1]
  //     gives [6, 3 * 0.0999755859375 = 0.2999267578125], which rounds to the
  //     f16 0.2998046875 (ties to even); the bias b = [1, 1] -> [3, 0.1].
  // --------------------------------------------------------------------------
  func.func @mul_f16_dynamic(%ctx: !hip.context, %x: tensor<?x1x4x4xf16>)
      -> tensor<?x2x4x4xf16> {
    %c0 = arith.constant 0 : index
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %cb = hip.constant {value = dense<[1.0, 1.0]> : tensor<2xf16>} : tensor<2xf16>
    %s = hip.constant {value = dense<[[[3.0]], [[0.1]]]> : tensor<2x1x1xf16>} : tensor<2x1x1xf16>
    %n = tensor.dim %x, %c0 : tensor<?x1x4x4xf16>
    %i0 = tensor.empty(%n) : tensor<?x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w, %cb : tensor<?x1x4x4xf16>, tensor<2x1x1x1xf16>, tensor<2xf16>)
        outs(%i0 : tensor<?x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<?x2x4x4xf16>
    %d = tensor.dim %c, %c0 : tensor<?x2x4x4xf16>
    %i1 = tensor.empty(%d) : tensor<?x2x4x4xf16>
    %y = hip.mul(%ctx) ins(%s, %c : tensor<2x1x1xf16>, tensor<?x2x4x4xf16>)
        outs(%i1 : tensor<?x2x4x4xf16>) -> tensor<?x2x4x4xf16>
    return %y : tensor<?x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @mul_f16_dynamic
  // CHECK-NOT: hip.mul
  // CHECK-DAG: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[6.000000e+00]]], {{\[}}{{\[}}[2.998050e-01]]]]> : tensor<2x1x1x1xf16>}
  // CHECK-DAG: %[[B:.*]] = hip.constant {value = dense<[3.000000e+00, 9.997550e-02]> : tensor<2xf16>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]], %[[B]] : tensor<?x1x4x4xf16>, tensor<2x1x1x1xf16>, tensor<2xf16>) outs(%{{.*}} : tensor<?x2x4x4xf16>)
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 13. A scalar scale broadcasts to every channel; with no bias and no shift
  //     the conv gets no bias.
  // --------------------------------------------------------------------------
  func.func @mul_scalar(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %s = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf32>, tensor<f32>)
        outs(%i1 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @mul_scalar
  // CHECK-NOT: hip.mul
  // CHECK: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]], {{\[}}{{\[}}[1.500000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]] : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 14. conv + t only moves t into the bias, so the filter is never read: the
  //     memory-address filter stays as it is.
  // --------------------------------------------------------------------------
  func.func @add_memory_filter(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {memory_address = 4096 : i64, size = 8 : i64} : tensor<2x1x1x1xf32>
    %t = hip.constant {value = dense<[[[[1.0]], [[2.0]]]]> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.add(%ctx) ins(%c, %t : tensor<1x2x4x4xf32>, tensor<1x2x1x1xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @add_memory_filter
  // CHECK-NOT: hip.add
  // CHECK-DAG: %[[W:.*]] = hip.constant {memory_address = 4096 : i64
  // CHECK-DAG: %[[B:.*]] = hip.constant {value = dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]], %[[B]] :
  // CHECK-NOT: hip.add
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 15. (conv_a + conv_b) * s: both filters and conv_b's bias b = [1, 1] are
  //     scaled; with no shift, conv_a gets no bias.
  // --------------------------------------------------------------------------
  func.func @mul_add_conv_conv(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>,
                               %z: tensor<1x1x4x4xf32>) -> tensor<1x2x4x4xf32> {
    %wa = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %wb = hip.constant {value = dense<[[[[4.0]]], [[[5.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %cb = hip.constant {value = dense<[1.0, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %s = hip.constant {value = dense<[[[0.5]], [[2.0]]]> : tensor<2x1x1xf32>} : tensor<2x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %ca = hip.conv(%ctx) ins(%x, %wa : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %cbv = hip.conv(%ctx) ins(%z, %wb, %cb : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>, tensor<2xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i2 = tensor.empty() : tensor<1x2x4x4xf32>
    %sum = hip.add(%ctx) ins(%ca, %cbv : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
        outs(%i2 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %i3 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.mul(%ctx) ins(%sum, %s : tensor<1x2x4x4xf32>, tensor<2x1x1xf32>)
        outs(%i3 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @mul_add_conv_conv
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:.*]]: tensor<1x1x4x4xf32>, %[[Z:.*]]: tensor<1x1x4x4xf32>)
  // CHECK-NOT: hip.mul
  // CHECK-DAG: %[[WA:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]], {{\[}}{{\[}}[6.000000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK-DAG: %[[WB:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[2.000000e+00]]], {{\[}}{{\[}}[1.000000e+01]]]]> : tensor<2x1x1x1xf32>}
  // CHECK-DAG: %[[B:.*]] = hip.constant {value = dense<[5.000000e-01, 2.000000e+00]> : tensor<2xf32>}
  // CHECK-DAG: %[[CA:.*]] = hip.conv(%{{.*}}) ins(%[[X]], %[[WA]] : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
  // CHECK-DAG: %[[CB:.*]] = hip.conv(%{{.*}}) ins(%[[Z]], %[[WB]], %[[B]] :
  // CHECK: %[[S:.*]] = hip.add(%{{.*}}) ins(%[[CA]], %[[CB]] :
  // CHECK-NOT: hip.mul
  // CHECK: return %[[S]]

  // --------------------------------------------------------------------------
  // 16. The conv result is also returned, so the mul stays.
  // --------------------------------------------------------------------------
  func.func @mul_multi_use(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> (tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>) {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %s = hip.constant {value = dense<[[[0.5]], [[2.0]]]> : tensor<2x1x1xf32>} : tensor<2x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf32>, tensor<2x1x1xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %y, %c : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @mul_multi_use
  // CHECK: hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[2.000000e+00]]], {{\[}}{{\[}}[3.000000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK: hip.mul

  // --------------------------------------------------------------------------
  // 17. A runtime scale cannot be folded at compile time.
  // --------------------------------------------------------------------------
  func.func @mul_dynamic_scale(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>,
                               %s: tensor<2x1x1xf32>) -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf32>, tensor<2x1x1xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @mul_dynamic_scale
  // CHECK: hip.mul

  // --------------------------------------------------------------------------
  // 18. Constants that vary along H / W are not per channel: [1, 1, H, W]
  //     and [W] (which broadcasts along W, not C) both stay.
  // --------------------------------------------------------------------------
  func.func @mul_spatial(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> (tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>) {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %hw = hip.constant {value = dense<2.0> : tensor<1x1x4x4xf32>} : tensor<1x1x4x4xf32>
    %wv = hip.constant {value = dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>} : tensor<4xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %ca = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %cb = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i2 = tensor.empty() : tensor<1x2x4x4xf32>
    %ya = hip.mul(%ctx) ins(%ca, %hw : tensor<1x2x4x4xf32>, tensor<1x1x4x4xf32>)
        outs(%i2 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %i3 = tensor.empty() : tensor<1x2x4x4xf32>
    %yb = hip.mul(%ctx) ins(%cb, %wv : tensor<1x2x4x4xf32>, tensor<4xf32>)
        outs(%i3 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %ya, %yb : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @mul_spatial
  // CHECK-COUNT-2: hip.mul
  // CHECK: return

  // --------------------------------------------------------------------------
  // 19. A dynamic channel dim leaves no static per-channel layout to fold
  //     into: the batch norm and the mul both stay.
  // --------------------------------------------------------------------------
  func.func @dynamic_channel(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>,
                             %k: index)
      -> (tensor<1x?x4x4xf32>, tensor<1x?x4x4xf32>) {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %s = hip.constant {value = dense<[[[0.5]], [[2.0]]]> : tensor<2x1x1xf32>} : tensor<2x1x1xf32>
    %i0 = tensor.empty(%k) : tensor<1x?x4x4xf32>
    %ca = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x?x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x?x4x4xf32>
    %i1 = tensor.empty(%k) : tensor<1x?x4x4xf32>
    %cb = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i1 : tensor<1x?x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x?x4x4xf32>
    %i2 = tensor.empty(%k) : tensor<1x?x4x4xf32>
    %ya = hip.batch_norm(%ctx) ins(%ca, %scale, %b, %mean, %var :
        tensor<1x?x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i2 : tensor<1x?x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<1x?x4x4xf32>
    %i3 = tensor.empty(%k) : tensor<1x?x4x4xf32>
    %yb = hip.mul(%ctx) ins(%cb, %s : tensor<1x?x4x4xf32>, tensor<2x1x1xf32>)
        outs(%i3 : tensor<1x?x4x4xf32>) -> tensor<1x?x4x4xf32>
    return %ya, %yb : tensor<1x?x4x4xf32>, tensor<1x?x4x4xf32>
  }

  // CHECK-LABEL: func.func @dynamic_channel
  // CHECK: hip.batch_norm
  // CHECK: hip.mul

  // --------------------------------------------------------------------------
  // 20. 1000 * 100 overflows f16 (max 65504): folding would turn a finite
  //     filter into inf, so the mul stays.
  // --------------------------------------------------------------------------
  func.func @mul_f16_overflow(%ctx: !hip.context, %x: tensor<1x1x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[1000.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %s = hip.constant {value = dense<[[[100.0]], [[1.0]]]> : tensor<2x1x1xf16>} : tensor<2x1x1xf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf16>, tensor<2x1x1x1xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf16>, tensor<2x1x1xf16>)
        outs(%i1 : tensor<1x2x4x4xf16>) -> tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @mul_f16_overflow
  // CHECK: hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+03]]], {{\[}}{{\[}}[3.000000e+00]]]]> : tensor<2x1x1x1xf16>}
  // CHECK: hip.mul

  // --------------------------------------------------------------------------
  // 21. The add writes into conv_a's result (its DPS init): rewriting conv_a
  //     would leave that use on the old value, so the mul stays.
  // --------------------------------------------------------------------------
  func.func @add_init_alias(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %s = hip.constant {value = dense<[[[0.5]], [[2.0]]]> : tensor<2x1x1xf32>} : tensor<2x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %ca = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %cb = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %sum = hip.add(%ctx) ins(%ca, %cb : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
        outs(%ca : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %i2 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.mul(%ctx) ins(%sum, %s : tensor<1x2x4x4xf32>, tensor<2x1x1xf32>)
        outs(%i2 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @add_init_alias
  // CHECK-NOT: dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]]
  // CHECK: hip.mul
  // CHECK: return

  // --------------------------------------------------------------------------
  // 22. conv + conv of one conv result: the add has no second conv to take
  //     the scale, so the mul stays.
  // --------------------------------------------------------------------------
  func.func @add_same_conv(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %s = hip.constant {value = dense<[[[0.5]], [[2.0]]]> : tensor<2x1x1xf32>} : tensor<2x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %sum = hip.add(%ctx) ins(%c, %c : tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %i2 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.mul(%ctx) ins(%sum, %s : tensor<1x2x4x4xf32>, tensor<2x1x1xf32>)
        outs(%i2 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @add_same_conv
  // CHECK: hip.mul
  // CHECK: return

  // --------------------------------------------------------------------------
  // 23. 1-D conv ([N, C, L]): [C, 1] is per channel and folds; [C] lines up
  //     with L, not C, and stays.
  // --------------------------------------------------------------------------
  func.func @conv1d(%ctx: !hip.context, %x: tensor<1x1x2xf32>)
      -> (tensor<1x2x2xf32>, tensor<1x2x2xf32>) {
    %w = hip.constant {value = dense<[[[2.0]], [[3.0]]]> : tensor<2x1x1xf32>} : tensor<2x1x1xf32>
    %sc = hip.constant {value = dense<[[0.5], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
    %sl = hip.constant {value = dense<[0.5, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %i0 = tensor.empty() : tensor<1x2x2xf32>
    %ca = hip.conv(%ctx) ins(%x, %w : tensor<1x1x2xf32>, tensor<2x1x1xf32>)
        outs(%i0 : tensor<1x2x2xf32>)
        {kernel_shape = [1], strides = [1], pads = [0, 0], dilations = [1],
         group = 1 : i64} : tensor<1x2x2xf32>
    %i1 = tensor.empty() : tensor<1x2x2xf32>
    %cb = hip.conv(%ctx) ins(%x, %w : tensor<1x1x2xf32>, tensor<2x1x1xf32>)
        outs(%i1 : tensor<1x2x2xf32>)
        {kernel_shape = [1], strides = [1], pads = [0, 0], dilations = [1],
         group = 1 : i64} : tensor<1x2x2xf32>
    %i2 = tensor.empty() : tensor<1x2x2xf32>
    %ya = hip.mul(%ctx) ins(%ca, %sc : tensor<1x2x2xf32>, tensor<2x1xf32>)
        outs(%i2 : tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %i3 = tensor.empty() : tensor<1x2x2xf32>
    %yb = hip.mul(%ctx) ins(%cb, %sl : tensor<1x2x2xf32>, tensor<2xf32>)
        outs(%i3 : tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    return %ya, %yb : tensor<1x2x2xf32>, tensor<1x2x2xf32>
  }

  // CHECK-LABEL: func.func @conv1d
  // CHECK-DAG: %[[WA:.*]] = hip.constant {value = dense<{{\[}}{{\[}}[1.000000e+00]], {{\[}}[6.000000e+00]]]> : tensor<2x1x1xf32>}
  // CHECK-DAG: %[[YA:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[WA]] : tensor<1x1x2xf32>, tensor<2x1x1xf32>)
  // CHECK-DAG: %[[YB:.*]] = hip.mul
  // CHECK: return %[[YA]], %[[YB]]

  // --------------------------------------------------------------------------
  // 24. t + conv (constant on the lhs) with a dynamic batch: t goes into the
  //     bias; the filter is unchanged.
  // --------------------------------------------------------------------------
  func.func @add_lhs_constant(%ctx: !hip.context, %x: tensor<?x1x4x4xf16>)
      -> tensor<?x2x4x4xf16> {
    %c0 = arith.constant 0 : index
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %cb = hip.constant {value = dense<[1.0, 1.0]> : tensor<2xf16>} : tensor<2xf16>
    %t = hip.constant {value = dense<[[[0.5]], [[-2.0]]]> : tensor<2x1x1xf16>} : tensor<2x1x1xf16>
    %n = tensor.dim %x, %c0 : tensor<?x1x4x4xf16>
    %i0 = tensor.empty(%n) : tensor<?x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w, %cb : tensor<?x1x4x4xf16>, tensor<2x1x1x1xf16>, tensor<2xf16>)
        outs(%i0 : tensor<?x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<?x2x4x4xf16>
    %d = tensor.dim %c, %c0 : tensor<?x2x4x4xf16>
    %i1 = tensor.empty(%d) : tensor<?x2x4x4xf16>
    %y = hip.add(%ctx) ins(%t, %c : tensor<2x1x1xf16>, tensor<?x2x4x4xf16>)
        outs(%i1 : tensor<?x2x4x4xf16>) -> tensor<?x2x4x4xf16>
    return %y : tensor<?x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @add_lhs_constant
  // CHECK-NOT: hip.add
  // CHECK-DAG: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[2.000000e+00]]], {{\[}}{{\[}}[3.000000e+00]]]]> : tensor<2x1x1x1xf16>}
  // CHECK-DAG: %[[B:.*]] = hip.constant {value = dense<[1.500000e+00, -1.000000e+00]> : tensor<2xf16>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]], %[[B]] :
  // CHECK-NOT: hip.add
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 25. A scale of all ones: the mul goes and the conv is left as it is.
  // --------------------------------------------------------------------------
  func.func @mul_identity(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %s = hip.constant {value = dense<1.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf32>, tensor<1x2x1x1xf32>)
        outs(%i1 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @mul_identity
  // CHECK-NOT: hip.mul
  // CHECK: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[2.000000e+00]]], {{\[}}{{\[}}[3.000000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]] : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 26. BN of (conv_a + conv_b) with a dynamic batch, both convs also read by
  //     tensor.dim: those move to the folded convs.
  // --------------------------------------------------------------------------
  func.func @bn_add_conv_conv_dynamic(%ctx: !hip.context, %x: tensor<?x1x4x4xf32>)
      -> (tensor<?x2x4x4xf32>, index, index) {
    %c0 = arith.constant 0 : index
    %wa = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %wb = hip.constant {value = dense<[[[[4.0]]], [[[5.0]]]]> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %n = tensor.dim %x, %c0 : tensor<?x1x4x4xf32>
    %i0 = tensor.empty(%n) : tensor<?x2x4x4xf32>
    %ca = hip.conv(%ctx) ins(%x, %wa : tensor<?x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<?x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<?x2x4x4xf32>
    %i1 = tensor.empty(%n) : tensor<?x2x4x4xf32>
    %cb = hip.conv(%ctx) ins(%x, %wb : tensor<?x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i1 : tensor<?x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<?x2x4x4xf32>
    %da = tensor.dim %ca, %c0 : tensor<?x2x4x4xf32>
    %db = tensor.dim %cb, %c0 : tensor<?x2x4x4xf32>
    %i2 = tensor.empty(%da) : tensor<?x2x4x4xf32>
    %s = hip.add(%ctx) ins(%ca, %cb : tensor<?x2x4x4xf32>, tensor<?x2x4x4xf32>)
        outs(%i2 : tensor<?x2x4x4xf32>) -> tensor<?x2x4x4xf32>
    %ds = tensor.dim %s, %c0 : tensor<?x2x4x4xf32>
    %i3 = tensor.empty(%ds) : tensor<?x2x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%s, %scale, %b, %mean, %var :
        tensor<?x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i3 : tensor<?x2x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<?x2x4x4xf32>
    return %y, %da, %db : tensor<?x2x4x4xf32>, index, index
  }

  // CHECK-LABEL: func.func @bn_add_conv_conv_dynamic
  // CHECK-NOT: hip.batch_norm
  // CHECK-DAG: %[[WA:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[1.000000e+00]]], {{\[}}{{\[}}[6.000000e+00]]]]> : tensor<2x1x1x1xf32>}
  // CHECK-DAG: %[[WB:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[2.000000e+00]]], {{\[}}{{\[}}[1.000000e+01]]]]> : tensor<2x1x1x1xf32>}
  // CHECK-DAG: %[[CA:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[WA]], %{{.*}} : tensor<?x1x4x4xf32>, tensor<2x1x1x1xf32>, tensor<2xf32>)
  // CHECK-DAG: %[[CB:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[WB]] : tensor<?x1x4x4xf32>, tensor<2x1x1x1xf32>)
  // CHECK: %[[S:.*]] = hip.add(%{{.*}}) ins(%[[CA]], %[[CB]] :
  // CHECK-NOT: hip.batch_norm
  // CHECK: return %[[S]], %{{.*}}, %{{.*}} : tensor<?x2x4x4xf32>, index, index

  // --------------------------------------------------------------------------
  // 27. The scale's element type differs from the conv's: the pass does not
  //     guess the mixed-type mul's rounding, so it stays.
  // --------------------------------------------------------------------------
  func.func @mul_mixed_type(%ctx: !hip.context, %x: tensor<1x1x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %s = hip.constant {value = dense<[[[0.5]], [[2.0]]]> : tensor<2x1x1xf32>} : tensor<2x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf16>, tensor<2x1x1x1xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf16>, tensor<2x1x1xf32>)
        outs(%i1 : tensor<1x2x4x4xf16>) -> tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @mul_mixed_type
  // CHECK: hip.mul

  // --------------------------------------------------------------------------
  // 28. f16, channel 0: 0.02 * 1e-6 = 2e-8 is below half the smallest f16
  //     subnormal (2^-24 ~ 6e-8), so every folded weight of the channel would
  //     be zero and its output lost, while conv then mul gives about
  //     2e-8 * x. The mul stays.
  // --------------------------------------------------------------------------
  func.func @mul_f16_underflow(%ctx: !hip.context, %x: tensor<1x1x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[0.02]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %s = hip.constant {value = dense<[[[1.0e-6]], [[1.0]]]> : tensor<2x1x1xf16>} : tensor<2x1x1xf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf16>, tensor<2x1x1x1xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf16>, tensor<2x1x1xf16>)
        outs(%i1 : tensor<1x2x4x4xf16>) -> tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @mul_f16_underflow
  // CHECK: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[2.000430e-02]]], {{\[}}{{\[}}[3.000000e+00]]]]> : tensor<2x1x1x1xf16>}
  // CHECK: hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]] :
  // CHECK: hip.mul

  // --------------------------------------------------------------------------
  // 29. f16, channel 0 = [1, 0.001] scaled by 0.01: 0.001 * 0.01 = 1e-5 is
  //     subnormal in f16 (off by at most 2^-25), next to the normal 0.01, so
  //     the channel's summed error stays within two units of roundoff of its
  //     summed magnitude and the mul folds.
  // --------------------------------------------------------------------------
  func.func @mul_f16_subnormal_tail(%ctx: !hip.context, %x: tensor<1x2x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[1.0]], [[0.001]]], [[[2.0]], [[3.0]]]]> : tensor<2x2x1x1xf16>} : tensor<2x2x1x1xf16>
    %s = hip.constant {value = dense<[[[0.01]], [[1.0]]]> : tensor<2x1x1xf16>} : tensor<2x1x1xf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x2x4x4xf16>, tensor<2x2x1x1xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf16>, tensor<2x1x1xf16>)
        outs(%i1 : tensor<1x2x4x4xf16>) -> tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @mul_f16_subnormal_tail
  // CHECK-NOT: hip.mul
  // CHECK: %[[Y:.*]] = hip.conv
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 30. bf16 has the f32 exponent range but 8 bits of precision: 1e-10 * 1e-30
  //     = 1e-40 is subnormal in bf16 (smallest normal ~1.2e-38) and keeps only
  //     about one significant bit, far beyond two units of roundoff of the
  //     channel's magnitude, so the mul stays.
  // --------------------------------------------------------------------------
  func.func @mul_bf16_underflow(%ctx: !hip.context, %x: tensor<1x1x4x4xbf16>)
      -> tensor<1x2x4x4xbf16> {
    %w = hip.constant {value = dense<[[[[1.0e-10]]], [[[3.0]]]]> : tensor<2x1x1x1xbf16>} : tensor<2x1x1x1xbf16>
    %s = hip.constant {value = dense<[[[1.0e-30]], [[1.0]]]> : tensor<2x1x1xbf16>} : tensor<2x1x1xbf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xbf16>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xbf16>, tensor<2x1x1x1xbf16>)
        outs(%i0 : tensor<1x2x4x4xbf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xbf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xbf16>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xbf16>, tensor<2x1x1xbf16>)
        outs(%i1 : tensor<1x2x4x4xbf16>) -> tensor<1x2x4x4xbf16>
    return %y : tensor<1x2x4x4xbf16>
  }

  // CHECK-LABEL: func.func @mul_bf16_underflow
  // CHECK: hip.conv
  // CHECK: hip.mul

  // --------------------------------------------------------------------------
  // 31. f16 conv with bias 1, then + 2^-12. Where the conv sum is -1, conv
  //     then add gives 2^-12, but the folded bias 1 + 2^-12 rounds to 1 (the
  //     f16 spacing at 1 is 2^-10), the bias without the shift: the shift is
  //     absorbed, and the result would be 0. The add stays.
  // --------------------------------------------------------------------------
  func.func @add_f16_shift_absorbed(%ctx: !hip.context, %x: tensor<1x1x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %cb = hip.constant {value = dense<1.0> : tensor<2xf16>} : tensor<2xf16>
    %t = hip.constant {value = dense<2.44140625e-4> : tensor<1x2x1x1xf16>} : tensor<1x2x1x1xf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w, %cb : tensor<1x1x4x4xf16>, tensor<2x1x1x1xf16>, tensor<2xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.add(%ctx) ins(%c, %t : tensor<1x2x4x4xf16>, tensor<1x2x1x1xf16>)
        outs(%i1 : tensor<1x2x4x4xf16>) -> tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @add_f16_shift_absorbed
  // CHECK: %[[B:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<2xf16>}
  // CHECK: hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[B]] :
  // CHECK: hip.add

  // --------------------------------------------------------------------------
  // 32. The same conv, + 0.5: the folded bias 1.5 is exact, so the add folds.
  // --------------------------------------------------------------------------
  func.func @add_f16_shift_on_bias(%ctx: !hip.context, %x: tensor<1x1x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %cb = hip.constant {value = dense<1.0> : tensor<2xf16>} : tensor<2xf16>
    %t = hip.constant {value = dense<0.5> : tensor<1x2x1x1xf16>} : tensor<1x2x1x1xf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w, %cb : tensor<1x1x4x4xf16>, tensor<2x1x1x1xf16>, tensor<2xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.add(%ctx) ins(%c, %t : tensor<1x2x4x4xf16>, tensor<1x2x1x1xf16>)
        outs(%i1 : tensor<1x2x4x4xf16>) -> tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @add_f16_shift_on_bias
  // CHECK: %[[B:.*]] = hip.constant {value = dense<1.500000e+00> : tensor<2xf16>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[B]] :
  // CHECK-NOT: hip.add
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 33. add(conv_a with bias 1, conv_b without bias) + 2^-12: on conv_a's bias
  //     the shift would round away (case 31); on conv_b it is the whole bias
  //     and exact, so it goes there and the add folds.
  // --------------------------------------------------------------------------
  func.func @add_conv_conv_shift_biasless(%ctx: !hip.context,
                                          %x: tensor<1x1x4x4xf16>,
                                          %z: tensor<1x1x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %cb = hip.constant {value = dense<1.0> : tensor<2xf16>} : tensor<2xf16>
    %t = hip.constant {value = dense<2.44140625e-4> : tensor<2x1x1xf16>} : tensor<2x1x1xf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w, %cb : tensor<1x1x4x4xf16>, tensor<2x1x1x1xf16>, tensor<2xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %d = hip.conv(%ctx) ins(%z, %w : tensor<1x1x4x4xf16>, tensor<2x1x1x1xf16>)
        outs(%i1 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i2 = tensor.empty() : tensor<1x2x4x4xf16>
    %sum = hip.add(%ctx) ins(%c, %d : tensor<1x2x4x4xf16>, tensor<1x2x4x4xf16>)
        outs(%i2 : tensor<1x2x4x4xf16>) -> tensor<1x2x4x4xf16>
    %i3 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.add(%ctx) ins(%sum, %t : tensor<1x2x4x4xf16>, tensor<2x1x1xf16>)
        outs(%i3 : tensor<1x2x4x4xf16>) -> tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @add_conv_conv_shift_biasless
  // CHECK-SAME: %[[X:[^:]*]]: tensor<1x1x4x4xf16>, %[[Z:[^:]*]]: tensor<1x1x4x4xf16>
  // CHECK-DAG: %[[B:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<2xf16>}
  // CHECK-DAG: %[[T:.*]] = hip.constant {value = dense<2.441410e-04> : tensor<2xf16>}
  // CHECK-DAG: %[[C:.*]] = hip.conv(%{{.*}}) ins(%[[X]], %{{.*}}, %[[B]] :
  // CHECK-DAG: %[[D:.*]] = hip.conv(%{{.*}}) ins(%[[Z]], %{{.*}}, %[[T]] :
  // CHECK: %[[S:.*]] = hip.add(%{{.*}}) ins(%[[C]], %[[D]] :
  // CHECK-NEXT: return %[[S]]

  // --------------------------------------------------------------------------
  // 34. f16 BN with s = 1 / sqrt(2 + 1) and mean = 1e-7 (2^-23 in f16), so
  //     t = -2^-23 / sqrt(3) ~ -6.9e-8 rounds to -2^-24 (an error of about
  //     9e-9). The conv has no bias, and the rounded shift is not zero, so it
  //     is not absorbed and the BN folds.
  // --------------------------------------------------------------------------
  func.func @bn_f16_tiny_shift(%ctx: !hip.context, %x: tensor<1x1x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %scale = hip.constant {value = dense<1.0> : tensor<2xf16>} : tensor<2xf16>
    %b = hip.constant {value = dense<0.0> : tensor<2xf16>} : tensor<2xf16>
    %mean = hip.constant {value = dense<1.0e-7> : tensor<2xf16>} : tensor<2xf16>
    %var = hip.constant {value = dense<2.0> : tensor<2xf16>} : tensor<2xf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf16>, tensor<2x1x1x1xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf16>, tensor<2xf16>, tensor<2xf16>, tensor<2xf16>,
        tensor<2xf16>) outs(%i1 : tensor<1x2x4x4xf16>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @bn_f16_tiny_shift
  // CHECK-DAG: %[[T:.*]] = hip.constant {value = dense<-5.960460e-08> : tensor<2xf16>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[T]] :
  // CHECK-NOT: hip.batch_norm
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 35. f16 1x1 conv over 9 input channels, channel 0 = [2, 2^-13 x 8], scaled
  //     by 2^-13: 2 * 2^-13 = 2^-12 is exact, but every 2^-26 rounds to zero
  //     (below half the smallest subnormal, 2^-25). The channel's summed
  //     error 8 * 2^-26 = 2^-23 is within two units of roundoff (2^-10) of its
  //     summed magnitude (about 2^-12), so the mul folds. An input that
  //     excites only the eight small taps gives about 2^-23 * x unfolded and
  //     0 folded: the fold bounds the error by 2u * sum |s * w| * |x| per
  //     channel, not relative to the output.
  // --------------------------------------------------------------------------
  func.func @mul_f16_mixed_magnitude(%ctx: !hip.context, %x: tensor<1x9x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[2.0]], [[1.220703125e-4]], [[1.220703125e-4]], [[1.220703125e-4]], [[1.220703125e-4]], [[1.220703125e-4]], [[1.220703125e-4]], [[1.220703125e-4]], [[1.220703125e-4]]], [[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]]]]> : tensor<2x9x1x1xf16>} : tensor<2x9x1x1xf16>
    %s = hip.constant {value = dense<[[[1.220703125e-4]], [[1.0]]]> : tensor<2x1x1xf16>} : tensor<2x1x1xf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x9x4x4xf16>, tensor<2x9x1x1xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf16>, tensor<2x1x1xf16>)
        outs(%i1 : tensor<1x2x4x4xf16>) -> tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @mul_f16_mixed_magnitude
  // CHECK: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[2.441410e-04]], {{\[}}[0.000000e+00]], {{\[}}[0.000000e+00]], {{\[}}[0.000000e+00]], {{\[}}[0.000000e+00]], {{\[}}[0.000000e+00]], {{\[}}[0.000000e+00]], {{\[}}[0.000000e+00]], {{\[}}[0.000000e+00]]], {{\[}}{{\[}}[1.000000e+00]]
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]] :
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 36. f32 BN over a conv with a bias, all of ordinary magnitude (conv bias in
  //     [-0.5, 0.5], gamma in [0.5, 2], B in [-1, 1], mean in [-0.5, 0.5], var
  //     in [0.1, 2]). The folded bias s * b + t rounds, by more than two units
  //     of roundoff of t in some channels, but every shift shows in it, so the
  //     BN folds.
  // --------------------------------------------------------------------------
  func.func @bn_conv_bias_f32(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x8x4x4xf32> {
    %w = hip.constant {value = dense<[[[[0.012]]], [[[0.450]]], [[[-0.356]]], [[[0.449]]], [[[-0.188]]], [[[-0.077]]], [[[0.328]]], [[[-0.091]]]]> : tensor<8x1x1x1xf32>} : tensor<8x1x1x1xf32>
    %cb = hip.constant {value = dense<[0.050, -0.472, 0.254, 0.038, -0.170, 0.288, -0.197, -0.047]> : tensor<8xf32>} : tensor<8xf32>
    %scale = hip.constant {value = dense<[0.701, 1.105, 0.805, 0.893, 1.626, 0.921, 1.228, 1.971]> : tensor<8xf32>} : tensor<8xf32>
    %b = hip.constant {value = dense<[0.923, 0.450, 0.082, -0.446, -0.679, 0.940, 0.032, -0.768]> : tensor<8xf32>} : tensor<8xf32>
    %mean = hip.constant {value = dense<[0.123, 0.277, 0.113, 0.417, -0.460, 0.029, -0.041, -0.438]> : tensor<8xf32>} : tensor<8xf32>
    %var = hip.constant {value = dense<[1.319, 1.720, 1.227, 0.594, 1.696, 1.068, 1.071, 1.531]> : tensor<8xf32>} : tensor<8xf32>
    %i0 = tensor.empty() : tensor<1x8x4x4xf32>
    %c = hip.conv(%ctx) ins(%x, %w, %cb : tensor<1x1x4x4xf32>, tensor<8x1x1x1xf32>, tensor<8xf32>)
        outs(%i0 : tensor<1x8x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x8x4x4xf32>
    %i1 = tensor.empty() : tensor<1x8x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>,
        tensor<8xf32>) outs(%i1 : tensor<1x8x4x4xf32>)
        {epsilon = 1.0e-5 : f32} : tensor<1x8x4x4xf32>
    return %y : tensor<1x8x4x4xf32>
  }

  // CHECK-LABEL: func.func @bn_conv_bias_f32
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x1x4x4xf32>, tensor<8x1x1x1xf32>, tensor<8xf32>)
  // CHECK-NOT: hip.batch_norm
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 37. f16 BN over a conv with a bias, all of ordinary magnitude (conv bias in
  //     [-0.5, 0.5], gamma in [0.5, 2], B in [-1, 1], mean in [-0.5, 0.5], var
  //     in [0.1, 2]). The folded bias s * b + t rounds, by more than two units
  //     of roundoff of t in some channels, but every shift shows in it, so the
  //     BN folds.
  // --------------------------------------------------------------------------
  func.func @bn_conv_bias_f16(%ctx: !hip.context, %x: tensor<1x1x4x4xf16>)
      -> tensor<1x8x4x4xf16> {
    %w = hip.constant {value = dense<[[[[0.012]]], [[[0.450]]], [[[-0.356]]], [[[0.449]]], [[[-0.188]]], [[[-0.077]]], [[[0.328]]], [[[-0.091]]]]> : tensor<8x1x1x1xf16>} : tensor<8x1x1x1xf16>
    %cb = hip.constant {value = dense<[0.050, -0.472, 0.254, 0.038, -0.170, 0.288, -0.197, -0.047]> : tensor<8xf16>} : tensor<8xf16>
    %scale = hip.constant {value = dense<[0.701, 1.105, 0.805, 0.893, 1.626, 0.921, 1.228, 1.971]> : tensor<8xf16>} : tensor<8xf16>
    %b = hip.constant {value = dense<[0.923, 0.450, 0.082, -0.446, -0.679, 0.940, 0.032, -0.768]> : tensor<8xf16>} : tensor<8xf16>
    %mean = hip.constant {value = dense<[0.123, 0.277, 0.113, 0.417, -0.460, 0.029, -0.041, -0.438]> : tensor<8xf16>} : tensor<8xf16>
    %var = hip.constant {value = dense<[1.319, 1.720, 1.227, 0.594, 1.696, 1.068, 1.071, 1.531]> : tensor<8xf16>} : tensor<8xf16>
    %i0 = tensor.empty() : tensor<1x8x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w, %cb : tensor<1x1x4x4xf16>, tensor<8x1x1x1xf16>, tensor<8xf16>)
        outs(%i0 : tensor<1x8x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x8x4x4xf16>
    %i1 = tensor.empty() : tensor<1x8x4x4xf16>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x8x4x4xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>,
        tensor<8xf16>) outs(%i1 : tensor<1x8x4x4xf16>)
        {epsilon = 1.0e-5 : f32} : tensor<1x8x4x4xf16>
    return %y : tensor<1x8x4x4xf16>
  }

  // CHECK-LABEL: func.func @bn_conv_bias_f16
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x1x4x4xf16>, tensor<8x1x1x1xf16>, tensor<8xf16>)
  // CHECK-NOT: hip.batch_norm
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 38. f16 BN on a conv without a bias, s = 1 / sqrt(63 + 1) = 1/8 and mean =
  //     1e-7 (2^-23 in f16), so t = -2^-26, which rounds to zero in f16 (half
  //     the smallest subnormal is 2^-25). A shift that rounds to zero counts
  //     as absorbed by the (zero) bias, as on any conv, so the BN stays,
  //     although the unfolded BN rounds the same shift away where the conv
  //     output is zero.
  // --------------------------------------------------------------------------
  func.func @bn_f16_shift_underflow(%ctx: !hip.context, %x: tensor<1x1x4x4xf16>)
      -> tensor<1x2x4x4xf16> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf16>} : tensor<2x1x1x1xf16>
    %scale = hip.constant {value = dense<1.0> : tensor<2xf16>} : tensor<2xf16>
    %b = hip.constant {value = dense<0.0> : tensor<2xf16>} : tensor<2xf16>
    %mean = hip.constant {value = dense<1.0e-7> : tensor<2xf16>} : tensor<2xf16>
    %var = hip.constant {value = dense<63.0> : tensor<2xf16>} : tensor<2xf16>
    %i0 = tensor.empty() : tensor<1x2x4x4xf16>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf16>, tensor<2x1x1x1xf16>)
        outs(%i0 : tensor<1x2x4x4xf16>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf16>
    %i1 = tensor.empty() : tensor<1x2x4x4xf16>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf16>, tensor<2xf16>, tensor<2xf16>, tensor<2xf16>,
        tensor<2xf16>) outs(%i1 : tensor<1x2x4x4xf16>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf16>
    return %y : tensor<1x2x4x4xf16>
  }

  // CHECK-LABEL: func.func @bn_f16_shift_underflow
  // CHECK: hip.conv
  // CHECK: hip.batch_norm

  // --------------------------------------------------------------------------
  // 39. f64, channel 0: in mul_f64_underflow_zero 1e-200 * 1e-200 = 1e-400
  //     rounds to 0; in mul_f64_underflow_subnormal 1e-160 * 1e-160 = 1e-320
  //     is a deep subnormal (about 9.99988e-321, off by about 1.2e-5
  //     relative). A product taken in double would be that rounded value and
  //     show no error; against the exact product the channel exceeds two
  //     units of roundoff (2^-52), so the mul stays in both.
  // --------------------------------------------------------------------------
  func.func @mul_f64_underflow_zero(%ctx: !hip.context, %x: tensor<1x1x4x4xf64>)
      -> tensor<1x2x4x4xf64> {
    %w = hip.constant {value = dense<[[[[1.0e-200]]], [[[3.0]]]]> : tensor<2x1x1x1xf64>} : tensor<2x1x1x1xf64>
    %s = hip.constant {value = dense<[[[1.0e-200]], [[1.0]]]> : tensor<2x1x1xf64>} : tensor<2x1x1xf64>
    %i0 = tensor.empty() : tensor<1x2x4x4xf64>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf64>, tensor<2x1x1x1xf64>)
        outs(%i0 : tensor<1x2x4x4xf64>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf64>
    %i1 = tensor.empty() : tensor<1x2x4x4xf64>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf64>, tensor<2x1x1xf64>)
        outs(%i1 : tensor<1x2x4x4xf64>) -> tensor<1x2x4x4xf64>
    return %y : tensor<1x2x4x4xf64>
  }

  // CHECK-LABEL: func.func @mul_f64_underflow_zero
  // CHECK: hip.conv
  // CHECK: hip.mul

  func.func @mul_f64_underflow_subnormal(%ctx: !hip.context, %x: tensor<1x1x4x4xf64>)
      -> tensor<1x2x4x4xf64> {
    %w = hip.constant {value = dense<[[[[1.0e-160]]], [[[3.0]]]]> : tensor<2x1x1x1xf64>} : tensor<2x1x1x1xf64>
    %s = hip.constant {value = dense<[[[1.0e-160]], [[1.0]]]> : tensor<2x1x1xf64>} : tensor<2x1x1xf64>
    %i0 = tensor.empty() : tensor<1x2x4x4xf64>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf64>, tensor<2x1x1x1xf64>)
        outs(%i0 : tensor<1x2x4x4xf64>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf64>
    %i1 = tensor.empty() : tensor<1x2x4x4xf64>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf64>, tensor<2x1x1xf64>)
        outs(%i1 : tensor<1x2x4x4xf64>) -> tensor<1x2x4x4xf64>
    return %y : tensor<1x2x4x4xf64>
  }

  // CHECK-LABEL: func.func @mul_f64_underflow_subnormal
  // CHECK: hip.conv
  // CHECK: hip.mul

  // --------------------------------------------------------------------------
  // 40. f64 with normal products: [2, 3] * [0.1, 1e-10] round within one unit
  //     of roundoff each, so the mul folds.
  // --------------------------------------------------------------------------
  func.func @mul_f64(%ctx: !hip.context, %x: tensor<1x1x4x4xf64>)
      -> tensor<1x2x4x4xf64> {
    %w = hip.constant {value = dense<[[[[2.0]]], [[[3.0]]]]> : tensor<2x1x1x1xf64>} : tensor<2x1x1x1xf64>
    %s = hip.constant {value = dense<[[[0.1]], [[1.0e-10]]]> : tensor<2x1x1xf64>} : tensor<2x1x1xf64>
    %i0 = tensor.empty() : tensor<1x2x4x4xf64>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x1x4x4xf64>, tensor<2x1x1x1xf64>)
        outs(%i0 : tensor<1x2x4x4xf64>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf64>
    %i1 = tensor.empty() : tensor<1x2x4x4xf64>
    %y = hip.mul(%ctx) ins(%c, %s : tensor<1x2x4x4xf64>, tensor<2x1x1xf64>)
        outs(%i1 : tensor<1x2x4x4xf64>) -> tensor<1x2x4x4xf64>
    return %y : tensor<1x2x4x4xf64>
  }

  // CHECK-LABEL: func.func @mul_f64
  // CHECK: %[[W:.*]] = hip.constant {value = dense<{{\[}}{{\[}}{{\[}}[2.000000e-01]]], {{\[}}{{\[}}[3.000000e-10]]]]> : tensor<2x1x1x1xf64>}
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]] :
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 41. A symmetric zero pad before a conv followed by a BN: the pad becomes
  //     the conv's pads and the BN its filter and bias.
  // --------------------------------------------------------------------------
  func.func @pad_symmetric_bn(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
    %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
    %e = tensor.empty() : tensor<1x1x6x6xf32>
    %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x1x4x4xf32>, tensor<8xi64>)
        cval(%zero : tensor<f32>) outs(%e : tensor<1x1x6x6xf32>) : tensor<1x1x6x6xf32>
    %w = hip.constant {value = dense<1.0> : tensor<2x1x3x3xf32>} : tensor<2x1x3x3xf32>
    %scale = hip.constant {value = dense<[1.0, 2.0]> : tensor<2xf32>} : tensor<2xf32>
    %b = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
    %mean = hip.constant {value = dense<[1.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %var = hip.constant {value = dense<[3.0, 0.0]> : tensor<2xf32>} : tensor<2xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%p, %w : tensor<1x1x6x6xf32>, tensor<2x1x3x3xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [3, 3], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    %i1 = tensor.empty() : tensor<1x2x4x4xf32>
    %y = hip.batch_norm(%ctx) ins(%c, %scale, %b, %mean, %var :
        tensor<1x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
        tensor<2xf32>) outs(%i1 : tensor<1x2x4x4xf32>)
        {epsilon = 1.0 : f32} : tensor<1x2x4x4xf32>
    return %y : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @pad_symmetric_bn
  // CHECK-SAME: %[[X:[^:]*]]: tensor<1x1x4x4xf32>
  // CHECK-NOT: hip.pad
  // CHECK-NOT: hip.batch_norm
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%[[X]], %{{.*}}, %{{.*}} : tensor<1x1x4x4xf32>, tensor<2x1x3x3xf32>, tensor<2xf32>)
  // CHECK-SAME: pads = [1, 1, 1, 1]
  // CHECK-NOT: hip.pad
  // CHECK-NOT: hip.batch_norm
  // CHECK: return %[[Y]]

  // --------------------------------------------------------------------------
  // 42. An end-only (asymmetric) f16 pad before a stride-2 conv, dynamic
  //     batch: the batch query moves to the pad's input.
  // --------------------------------------------------------------------------
  func.func @pad_asymmetric_dynamic_batch(%ctx: !hip.context,
      %x: tensor<?x1x4x4xf16>) -> (tensor<?x2x2x2xf16>, index) {
    %c0 = arith.constant 0 : index
    %pads = hip.constant {value = dense<[0, 0, 0, 0, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
    %zero = hip.constant {value = dense<0.0> : tensor<f16>} : tensor<f16>
    %m = tensor.dim %x, %c0 : tensor<?x1x4x4xf16>
    %e = tensor.empty(%m) : tensor<?x1x5x5xf16>
    %p = hip.pad(%ctx) ins(%x, %pads : tensor<?x1x4x4xf16>, tensor<8xi64>)
        cval(%zero : tensor<f16>) outs(%e : tensor<?x1x5x5xf16>) : tensor<?x1x5x5xf16>
    %n = tensor.dim %p, %c0 : tensor<?x1x5x5xf16>
    %w = hip.constant {value = dense<1.0> : tensor<2x1x3x3xf16>} : tensor<2x1x3x3xf16>
    %i0 = tensor.empty(%n) : tensor<?x2x2x2xf16>
    %c = hip.conv(%ctx) ins(%p, %w : tensor<?x1x5x5xf16>, tensor<2x1x3x3xf16>)
        outs(%i0 : tensor<?x2x2x2xf16>)
        {kernel_shape = [3, 3], strides = [2, 2], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<?x2x2x2xf16>
    return %c, %n : tensor<?x2x2x2xf16>, index
  }

  // CHECK-LABEL: func.func @pad_asymmetric_dynamic_batch
  // CHECK-SAME: %[[X:[^:]*]]: tensor<?x1x4x4xf16>
  // CHECK-NOT: hip.pad
  // CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x1x4x4xf16>
  // CHECK: %[[I:.*]] = tensor.empty(%[[N]]) : tensor<?x2x2x2xf16>
  // CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%[[X]], %{{.*}} : tensor<?x1x4x4xf16>, tensor<2x1x3x3xf16>) outs(%[[I]] : tensor<?x2x2x2xf16>)
  // CHECK-SAME: pads = [0, 0, 1, 1]
  // CHECK-NOT: hip.pad
  // CHECK: return %[[Y]], %[[N]]

  // --------------------------------------------------------------------------
  // 43. A pad with an axes operand, arith.constant amounts, the default fill
  //     and a conv that already pads: the amounts add per side
  //     ([1, 0, 1, 0] + begin [0, 2] / end [1, 0] = [1, 2, 2, 0]). A query of
  //     a static padded dim becomes the padded size.
  // --------------------------------------------------------------------------
  func.func @pad_axes_conv_pads(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> (tensor<1x2x7x6xf32>, index) {
    %c2 = arith.constant 2 : index
    %axes = arith.constant dense<[2, -1]> : tensor<2xi64>
    %pads = arith.constant dense<[0, 2, 1, 0]> : tensor<4xi64>
    %e = tensor.empty() : tensor<1x1x5x6xf32>
    %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x1x4x4xf32>, tensor<4xi64>)
        axes(%axes : tensor<2xi64>) outs(%e : tensor<1x1x5x6xf32>) : tensor<1x1x5x6xf32>
    %h = tensor.dim %p, %c2 : tensor<1x1x5x6xf32>
    %w = hip.constant {value = dense<1.0> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x7x6xf32>
    %c = hip.conv(%ctx) ins(%p, %w : tensor<1x1x5x6xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x7x6xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [1, 0, 1, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x7x6xf32>
    return %c, %h : tensor<1x2x7x6xf32>, index
  }

  // CHECK-LABEL: func.func @pad_axes_conv_pads
  // CHECK-SAME: %[[X:[^:]*]]: tensor<1x1x4x4xf32>
  // CHECK-DAG: %[[C5:.*]] = arith.constant 5 : index
  // CHECK-DAG: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%[[X]], %{{.*}} : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>) {{.*}}pads = [1, 2, 2, 0]
  // CHECK-NOT: hip.pad
  // CHECK: return %[[Y]], %[[C5]]

  // --------------------------------------------------------------------------
  // 44. Pads that must not fold: a non-zero fill, a channel pad, a crop, a
  //     second consumer, reflect mode, and a shape query of a dynamic padded
  //     dim.
  // --------------------------------------------------------------------------
  func.func @pad_nonzero_fill(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
    %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
    %e = tensor.empty() : tensor<1x1x6x6xf32>
    %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x1x4x4xf32>, tensor<8xi64>)
        cval(%one : tensor<f32>) outs(%e : tensor<1x1x6x6xf32>) : tensor<1x1x6x6xf32>
    %w = hip.constant {value = dense<1.0> : tensor<2x1x3x3xf32>} : tensor<2x1x3x3xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%p, %w : tensor<1x1x6x6xf32>, tensor<2x1x3x3xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [3, 3], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    return %c : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @pad_nonzero_fill
  // CHECK: hip.pad
  // CHECK: hip.conv{{.*}}pads = [0, 0, 0, 0]

  func.func @pad_channel(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %pads = hip.constant {value = dense<[0, 1, 0, 0, 0, 0, 0, 0]> : tensor<8xi64>} : tensor<8xi64>
    %e = tensor.empty() : tensor<1x2x4x4xf32>
    %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x1x4x4xf32>, tensor<8xi64>)
        outs(%e : tensor<1x2x4x4xf32>) : tensor<1x2x4x4xf32>
    %w = hip.constant {value = dense<1.0> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%p, %w : tensor<1x2x4x4xf32>, tensor<2x2x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    return %c : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @pad_channel
  // CHECK: hip.pad
  // CHECK: hip.conv{{.*}}pads = [0, 0, 0, 0]

  func.func @pad_crop(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %pads = hip.constant {value = dense<[0, 0, -1, 1, 0, 0, 1, -1]> : tensor<8xi64>} : tensor<8xi64>
    %e = tensor.empty() : tensor<1x1x4x4xf32>
    %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x1x4x4xf32>, tensor<8xi64>)
        outs(%e : tensor<1x1x4x4xf32>) : tensor<1x1x4x4xf32>
    %w = hip.constant {value = dense<1.0> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%p, %w : tensor<1x1x4x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    return %c : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @pad_crop
  // CHECK: hip.pad
  // CHECK: hip.conv{{.*}}pads = [0, 0, 0, 0]

  func.func @pad_multi_use(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> (tensor<1x2x4x4xf32>, tensor<1x1x6x6xf32>) {
    %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
    %e = tensor.empty() : tensor<1x1x6x6xf32>
    %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x1x4x4xf32>, tensor<8xi64>)
        outs(%e : tensor<1x1x6x6xf32>) : tensor<1x1x6x6xf32>
    %w = hip.constant {value = dense<1.0> : tensor<2x1x3x3xf32>} : tensor<2x1x3x3xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%p, %w : tensor<1x1x6x6xf32>, tensor<2x1x3x3xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [3, 3], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    return %c, %p : tensor<1x2x4x4xf32>, tensor<1x1x6x6xf32>
  }

  // CHECK-LABEL: func.func @pad_multi_use
  // CHECK: hip.pad
  // CHECK: hip.conv{{.*}}pads = [0, 0, 0, 0]

  func.func @pad_reflect(%ctx: !hip.context, %x: tensor<1x1x4x4xf32>)
      -> tensor<1x2x4x4xf32> {
    %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
    %e = tensor.empty() : tensor<1x1x6x6xf32>
    %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x1x4x4xf32>, tensor<8xi64>)
        outs(%e : tensor<1x1x6x6xf32>) {mode = "reflect"} : tensor<1x1x6x6xf32>
    %w = hip.constant {value = dense<1.0> : tensor<2x1x3x3xf32>} : tensor<2x1x3x3xf32>
    %i0 = tensor.empty() : tensor<1x2x4x4xf32>
    %c = hip.conv(%ctx) ins(%p, %w : tensor<1x1x6x6xf32>, tensor<2x1x3x3xf32>)
        outs(%i0 : tensor<1x2x4x4xf32>)
        {kernel_shape = [3, 3], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x4x4xf32>
    return %c : tensor<1x2x4x4xf32>
  }

  // CHECK-LABEL: func.func @pad_reflect
  // CHECK: hip.pad
  // CHECK: hip.conv{{.*}}pads = [0, 0, 0, 0]

  func.func @pad_dynamic_padded_dim_query(%ctx: !hip.context,
      %x: tensor<1x1x?x4xf32>) -> tensor<1x2x?x4xf32> {
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %pads = hip.constant {value = dense<[0, 0, 0, 0, 0, 0, 1, 0]> : tensor<8xi64>} : tensor<8xi64>
    %h0 = tensor.dim %x, %c2 : tensor<1x1x?x4xf32>
    %h1 = arith.addi %h0, %c1 : index
    %e = tensor.empty(%h1) : tensor<1x1x?x4xf32>
    %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x1x?x4xf32>, tensor<8xi64>)
        outs(%e : tensor<1x1x?x4xf32>) : tensor<1x1x?x4xf32>
    %h = tensor.dim %p, %c2 : tensor<1x1x?x4xf32>
    %w = hip.constant {value = dense<1.0> : tensor<2x1x1x1xf32>} : tensor<2x1x1x1xf32>
    %i0 = tensor.empty(%h) : tensor<1x2x?x4xf32>
    %c = hip.conv(%ctx) ins(%p, %w : tensor<1x1x?x4xf32>, tensor<2x1x1x1xf32>)
        outs(%i0 : tensor<1x2x?x4xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
         dilations = [1, 1], group = 1 : i64} : tensor<1x2x?x4xf32>
    return %c : tensor<1x2x?x4xf32>
  }

  // CHECK-LABEL: func.func @pad_dynamic_padded_dim_query
  // CHECK: hip.pad
  // CHECK: hip.conv{{.*}}pads = [0, 0, 0, 0]
}
