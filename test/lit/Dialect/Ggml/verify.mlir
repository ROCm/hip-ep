// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s

// A view reads a buffer through different extents or strides. How many strides
// it has and whether they match its shape is the encoding's business; what is
// left for the operation is that reading bytes differently does not reinterpret
// what they hold.

func.func @view_element_type(%arg0: tensor<1x1x2x3xf32, #ggml.layout<
    ne = [3, 2, 1, 1], nb = [4, 12, 24, 24], offset = 0>>) {
  // expected-error @below {{requires input and result tensor element types to match}}
  %0 = "ggml.view"(%arg0) : (tensor<1x1x2x3xf32, #ggml.layout<
      ne = [3, 2, 1, 1], nb = [4, 12, 24, 24], offset = 0>>)
    -> tensor<1x1x2x3xf16, #ggml.layout<
      ne = [3, 2, 1, 1], nb = [2, 6, 12, 12], offset = 0>>
  return
}

// -----

func.func @permute_axes(%arg0: tensor<1x2x3x4xf32>) {
  // expected-error @below {{requires `axes` to be a permutation of [0, 4); duplicate axis 2}}
  %0 = "ggml.permute"(%arg0) <{axes = [0, 2, 2, 3]}>
    : (tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
  return
}

// -----

func.func @permute_result_shape(%arg0: tensor<1x2x3x4xf32>) {
  // expected-error @below {{requires result shape to match the requested permutation}}
  %0 = "ggml.permute"(%arg0) <{axes = [0, 2, 1, 3]}>
    : (tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
  return
}

// -----

func.func @permute_valid(%arg0: tensor<1x2x3x4xf32>)
    -> tensor<1x3x2x4xf32> {
  %0 = "ggml.permute"(%arg0) <{axes = [0, 2, 1, 3]}>
    : (tensor<1x2x3x4xf32>) -> tensor<1x3x2x4xf32>
  return %0 : tensor<1x3x2x4xf32>
}

// -----

func.func @set_rows_result(
    %updates: tensor<1x1x2x4xf32>, %indices: tensor<1x1x1x2xi64>,
    %destination: tensor<1x1x8x4xf16>) {
  // expected-error @below {{requires the result shape and element type to equal the destination}}
  %0 = "ggml.set_rows"(%updates, %indices, %destination)
    : (tensor<1x1x2x4xf32>, tensor<1x1x1x2xi64>, tensor<1x1x8x4xf16>)
      -> tensor<1x1x8x4xf32>
  return
}

// -----

func.func @glu_split_without_up(%gate: tensor<1x1x2x8xf32>) {
  // expected-error @below {{requires `split` to match the presence of the `up` operand}}
  %0 = "ggml.glu"(%gate) <{
    alpha = 0.000000e+00 : f32, glu_kind = #ggml.glu_kind<swiglu>,
    limit = 0.000000e+00 : f32, split = true, swapped = false
  }> : (tensor<1x1x2x8xf32>) -> tensor<1x1x2x8xf32>
  return
}

// -----

func.func @rope_dimensions(
    %input: tensor<1x2x4x8xf32>, %positions: tensor<1x1x1x2xi32>) {
  // expected-error @below {{requires positive, even `dimensions`}}
  %0 = "ggml.rope"(%input, %positions) <{
    attention_factor = 1.000000e+00 : f32,
    beta_fast = 3.200000e+01 : f32,
    beta_slow = 1.000000e+00 : f32,
    dimensions = 7 : i64,
    extension_factor = 0.000000e+00 : f32,
    frequency_base = 1.000000e+04 : f32,
    frequency_scale = 1.000000e+00 : f32,
    legacy_context = 0 : i64,
    mode = #ggml.rope_mode<normal>,
    n_offs = 0 : i64,
    n_past = 0 : i64,
    original_context = 4096 : i64,
    sections = [0, 0, 0, 0]
  }> : (tensor<1x2x4x8xf32>, tensor<1x1x1x2xi32>)
    -> tensor<1x2x4x8xf32>
  return
}

// -----

func.func @attention_bias_without_mask(
    %query: tensor<1x2x4x8xf32>, %key: tensor<1x2x4x8xf32>,
    %value: tensor<1x2x4x8xf32>) {
  // expected-error @below {{positive `max_bias` requires a mask operand}}
  %0 = "ggml.flash_attention_ext"(%query, %key, %value) <{
    logit_softcap = 0.000000e+00 : f32,
    max_bias = 1.000000e+00 : f32,
    operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>,
    precision = #ggml.compute_precision<f32>,
    scale = 1.000000e+00 : f32
  }> : (tensor<1x2x4x8xf32>, tensor<1x2x4x8xf32>,
        tensor<1x2x4x8xf32>) -> tensor<1x2x4x8xf32>
  return
}

// -----

func.func @get_rows_indices(
    %data: tensor<1x1x8x4xf32>, %indices: tensor<1x1x1x2xf32>) {
  // expected-error @below {{requires i32 indices}}
  %0 = "ggml.get_rows"(%data, %indices)
    : (tensor<1x1x8x4xf32>, tensor<1x1x1x2xf32>)
      -> tensor<1x1x2x4xf32>
  return
}

// -----

func.func @rms_norm_type(%input: tensor<1x1x2x4xf16>) {
  // expected-error @below {{requires f32 input and result tensors}}
  %0 = "ggml.rms_norm"(%input) <{epsilon = 1.000000e-5 : f32}>
    : (tensor<1x1x2x4xf16>) -> tensor<1x1x2x4xf16>
  return
}

// -----

func.func @mul_mat_hint(
    %weight: tensor<1x1x3x4xf32>, %input: tensor<1x1x2x4xf32>) {
  // expected-error @below {{requires `hint` to be 0 or 1}}
  %0 = "ggml.mul_mat"(%weight, %input) <{
    hint = 99 : i64, precision = #ggml.compute_precision<default>
  }> : (tensor<1x1x3x4xf32>, tensor<1x1x2x4xf32>)
    -> tensor<1x1x2x3xf32>
  return
}

// -----

func.func @binary_result_type(
    %lhs: tensor<1x1x2x4xf32>, %rhs: tensor<1x1x1x4xf32>) {
  // expected-error @below {{requires the result shape and element type to match the lhs}}
  %0 = "ggml.add"(%lhs, %rhs)
    : (tensor<1x1x2x4xf32>, tensor<1x1x1x4xf32>)
      -> tensor<1x1x2x4xf64>
  return
}

// -----

// The layout says the count even where the shape says only `?`, so a reshape
// that changes it is refused whether or not the extents are known.

func.func @reshape_cardinality(%input: tensor<1x1x?x4xf32, #ggml.layout<
    ne = [4, 1*token_count, 1, 1],
    nb = [4, 16, 16*token_count, 16*token_count], offset = 0>>) {
  // expected-error @below {{requires equal input and result element counts, but holds #ggml.affine<4*token_count> and #ggml.affine<12*token_count>}}
  %0 = "ggml.reshape"(%input) : (tensor<1x1x?x4xf32, #ggml.layout<
      ne = [4, 1*token_count, 1, 1],
      nb = [4, 16, 16*token_count, 16*token_count], offset = 0>>)
    -> tensor<1x1x?x12xf32, #ggml.layout<
      ne = [12, 1*token_count, 1, 1],
      nb = [4, 48, 48*token_count, 48*token_count], offset = 0>>
  return
}

// -----

// GGML lays a reshape out contiguously, so strides it did not choose are not a
// reshape's -- and unlike the extents, nothing else would notice.

func.func @reshape_dense(%input: tensor<1x1x2x4xf32, #ggml.layout<
    ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>>) {
  // expected-error @below {{requires a dense result}}
  %0 = "ggml.reshape"(%input) : (tensor<1x1x2x4xf32, #ggml.layout<
      ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>>)
    -> tensor<1x1x4x2xf32, #ggml.layout<
      ne = [2, 4, 1, 1], nb = [4, 16, 64, 64], offset = 0>>
  return
}

// -----

// A count that does not fit in an int64 is a graph no target can run, and it is
// the extents that overflow -- the strides below are beside the point.

func.func @reshape_cardinality_overflow(
    %input: tensor<1x1x4294967296x4294967296xf32, #ggml.layout<
      ne = [4294967296, 4294967296, 1, 1], nb = [4, 4, 4, 4], offset = 0>>) {
  // expected-error @below {{has an element count that extent product overflows int64}}
  %0 = "ggml.reshape"(%input)
    : (tensor<1x1x4294967296x4294967296xf32, #ggml.layout<
        ne = [4294967296, 4294967296, 1, 1], nb = [4, 4, 4, 4], offset = 0>>)
      -> tensor<1x1x4294967296x4294967296xf32, #ggml.layout<
        ne = [4294967296, 4294967296, 1, 1], nb = [4, 4, 4, 4], offset = 0>>
  return
}

// -----

// A sort yields indices, one per element.

func.func @argsort_indices(%input: tensor<1x1x4x8xf32>) {
  // expected-error @below {{requires an i32 result}}
  %0 = "ggml.argsort"(%input) <{order = #ggml.sort_order<descending>}>
    : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  return
}

// -----

func.func @top_k_wider_than_row(%input: tensor<1x1x4x8xf32>) {
  // expected-error @below {{requires a static k of at most the row's length}}
  %0 = "ggml.top_k"(%input) : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x9xi32>
  return
}

// -----

// A k that varies is the row's length, which a static row is not.

func.func @top_k_varying_of_static_row(%input: tensor<1x1x4x8xf32>) {
  // expected-error @below {{requires a static k of at most the row's length, or the row's length}}
  %0 = "ggml.top_k"(%input) : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x?xi32>
  return
}

// -----

func.func @sum_rows_keeps_rows(%input: tensor<1x1x4x8xf32>) {
  // expected-error @below {{requires result innermost dimension to be one}}
  %0 = "ggml.sum_rows"(%input) : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x2xf32>
  return
}

// -----

// ALiBi's slopes bias a mask; without one there is nothing to bias.

func.func @soft_max_bias_without_mask(%input: tensor<1x1x4x8xf32>) {
  // expected-error @below {{positive `max_bias` requires a mask operand}}
  %0 = "ggml.soft_max"(%input) <{operandSegmentSizes = array<i32: 1, 0, 0>,
      scale = 1.0 : f32, max_bias = 8.0 : f32}>
    : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  return
}

// -----

func.func @clamp_nan(%input: tensor<1x1x4x8xf32>) {
  // expected-error @below {{requires non-NaN `minimum` and `maximum`}}
  %0 = "ggml.clamp"(%input) <{minimum = 0x7FC00000 : f32, maximum = 1.0 : f32}>
    : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  return
}

// -----

// A pad grows each dimension by the zeros before and after it.

func.func @pad_growth(%input: tensor<1x1x3x6xf32>) {
  // expected-error @below {{requires GGML dimension 1 to grow by its two paddings}}
  %0 = ggml.pad %input {padding = [0, 0, 0, 1, 0, 0, 0, 0]}
    : (tensor<1x1x3x6xf32>) -> tensor<1x1x5x6xf32>
  return
}

// -----

func.func @pad_negative(%input: tensor<1x1x3x6xf32>) {
  // expected-error @below {{requires non-negative paddings}}
  %0 = ggml.pad %input {padding = [0, 0, 2, -1, 0, 0, 0, 0]}
    : (tensor<1x1x3x6xf32>) -> tensor<1x1x4x6xf32>
  return
}

// -----

func.func @pad_circular(%input: tensor<1x1x3x6xf32>) {
  // expected-error @below {{requires zeroes: a circular pad is not supported}}
  %0 = ggml.pad %input {padding = [0, 0, 0, 1, 0, 0, 0, 0], circular = true}
    : (tensor<1x1x3x6xf32>) -> tensor<1x1x4x6xf32>
  return
}

// -----

// The mask is a key's for each token.

func.func @indexer_mask(%q: tensor<1x3x2x4xf32>, %k: tensor<1x5x1x4xf32>,
                        %w: tensor<1x1x3x2xf32>, %mask: tensor<1x1x3x6xf16>) {
  // expected-error @below {{requires q [D, H, T], k [D, 1, N], weights [H, T] and mask [N, T]}}
  %0 = ggml.lightning_indexer %q, %k, %w, %mask
    : (tensor<1x3x2x4xf32>, tensor<1x5x1x4xf32>, tensor<1x1x3x2xf32>,
       tensor<1x1x3x6xf16>) -> tensor<1x1x3x5xf32>
  return
}

// -----

func.func @top_k_mask_cells(%mask: tensor<1x1x1x8xf16>,
                            %picks: tensor<1x1x2x3xi32>) {
  // expected-error @below {{requires a row of the mask's cells}}
  %0 = ggml.top_k_mask %mask, %picks
    : (tensor<1x1x1x8xf16>, tensor<1x1x2x3xi32>) -> tensor<1x1x2x9xf16>
  return
}

// -----

// Ungated, a weight a stream and token.

func.func @hc_pre_weights(%x: tensor<1x2x4x8xf32>, %w: tensor<1x1x2x3xf32>) {
  // expected-error @below {{requires streams [E, C, T] and weights [C, T], or [E, C, T] gated}}
  %0 = ggml.dsv4_hc_pre %x, %w {gated = false, scale = 1.0 : f32}
    : (tensor<1x2x4x8xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x2x8xf32>
  return
}

// -----

func.func @hc_post_streams(%x: tensor<1x1x2x8xf32>, %res: tensor<1x2x4x8xf32>,
                           %post: tensor<1x1x2x3xf32>) {
  // expected-error @below {{requires x [E, T], residual [E, C, T], post [C, T] and the residual's shape as the result's}}
  %0 = ggml.dsv4_hc_post %x, %res, %post
    : (tensor<1x1x2x8xf32>, tensor<1x2x4x8xf32>, tensor<1x1x2x3xf32>)
      -> tensor<1x2x4x8xf32>
  return
}

// -----

// A concatenation keeps every dimension but the one it joins along, and that
// one is as long as the two operands together.

func.func @concat_length(%lhs: tensor<1x1x2x3xf32>, %rhs: tensor<1x1x2x5xf32>) {
  // expected-error @below {{requires the result to join the operands along dimension 0}}
  %0 = ggml.concat %lhs, %rhs {dimension = 0 : i64}
    : (tensor<1x1x2x3xf32>, tensor<1x1x2x5xf32>) -> tensor<1x1x2x7xf32>
  return
}

// -----

func.func @concat_other_dimension(%lhs: tensor<1x1x2x3xf32>, %rhs: tensor<1x1x4x3xf32>) {
  // expected-error @below {{requires the result to join the operands along dimension 0}}
  %0 = ggml.concat %lhs, %rhs {dimension = 0 : i64}
    : (tensor<1x1x2x3xf32>, tensor<1x1x4x3xf32>) -> tensor<1x1x2x6xf32>
  return
}

// -----

func.func @concat_dimension(%lhs: tensor<1x1x2x3xf32>, %rhs: tensor<1x1x2x3xf32>) {
  // expected-error @below {{requires a GGML dimension in [0, 4)}}
  %0 = ggml.concat %lhs, %rhs {dimension = 4 : i64}
    : (tensor<1x1x2x3xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x2x6xf32>
  return
}

// -----

func.func @concat_element_type(%lhs: tensor<1x1x2x3xf32>, %rhs: tensor<1x1x2x3xf16>) {
  // expected-error @below {{requires one element type}}
  %0 = ggml.concat %lhs, %rhs {dimension = 0 : i64}
    : (tensor<1x1x2x3xf32>, tensor<1x1x2x3xf16>) -> tensor<1x1x2x6xf32>
  return
}

// -----

// A copy into a destination is the destination, shape and type.

func.func @cpy_destination(%source: tensor<1x1x2x3xf32>,
                           %destination: tensor<1x1x2x3xf16>) {
  // expected-error @below {{requires the result shape and element type to equal the explicit destination}}
  %0 = ggml.cpy %source, %destination
    : (tensor<1x1x2x3xf32>, tensor<1x1x2x3xf16>) -> tensor<1x1x2x3xf32>
  return
}

// -----

func.func @cpy_one_destination(%source: tensor<1x1x2x3xf32>) {
  // expected-error @below {{requires exactly one of an explicit destination or `implicit_destination = true`}}
  %0 = ggml.cpy %source : (tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf16>
  return
}

// -----

func.func @cont_count(%input: tensor<1x1x2x3xf32>) {
  // expected-error @below {{requires equal input and result element counts}}
  %0 = ggml.cont %input : (tensor<1x1x2x3xf32>) -> tensor<1x1x1x5xf32>
  return
}

// -----

func.func @fill_value(%input: tensor<1x1x2x3xf32>) {
  // expected-error @below {{requires `value` to be a number}}
  %0 = ggml.fill %input {value = 0x7FC00000 : f32}
    : (tensor<1x1x2x3xf32>) -> tensor<1x1x2x3xf32>
  return
}

// -----

// A varying extent is repeated once: to a fixed extent it is not.

func.func @repeat_varying_to_fixed(%input: tensor<1x1x?x4xf32>) {
  // expected-error @below {{repeats a varying extent to a fixed one, or the other way}}
  %0 = ggml.repeat %input : (tensor<1x1x?x4xf32>) -> tensor<1x1x8x4xf32>
  return
}

// -----

func.func @repeat_multiple(%input: tensor<1x1x2x3xf32>) {
  // expected-error @below {{requires each result extent a multiple of the input's}}
  %0 = ggml.repeat %input : (tensor<1x1x2x3xf32>) -> tensor<1x1x2x4xf32>
  return
}

// -----

func.func @arange_count() {
  // expected-error @below {{requires ceil((stop - start) / step) values}}
  %0 = ggml.arange {start = 0.0 : f32, stop = 4.0 : f32, step = 1.5 : f32}
    : () -> tensor<1x1x1x2xf32>
  return
}

// -----

// [L, C, B, 1] by [K, C, 1, 1] is [C, L - K + 1, B, 1].

func.func @ssm_conv_tokens(%input: tensor<1x1x8x6xf32>,
                           %kernel: tensor<1x1x8x4xf32>) {
  // expected-error @below {{requires result token count to equal input length - kernel size + 1}}
  %0 = ggml.ssm_conv %input, %kernel
    : (tensor<1x1x8x6xf32>, tensor<1x1x8x4xf32>) -> tensor<1x1x2x8xf32>
  return
}

// -----

func.func @gated_delta_net_beta(%q: tensor<1x2x1x32xf32>,
                                %v: tensor<1x2x2x32xf32>,
                                %g: tensor<1x2x2x1xf32>,
                                %b: tensor<1x2x2x2xf32>,
                                %s: tensor<1x2x32x32xf32>) {
  // expected-error @below {{requires one beta per value head and token}}
  %0 = ggml.gated_delta_net %q, %q, %v, %g, %b, %s
    {state_snapshot_count = 1 : i64}
    : (tensor<1x2x1x32xf32>, tensor<1x2x1x32xf32>, tensor<1x2x2x32xf32>,
       tensor<1x2x2x1xf32>, tensor<1x2x2x2xf32>, tensor<1x2x32x32xf32>)
      -> tensor<1x1x34x64xf32>
  return
}

// -----

func.func @store_type(%storage: tensor<1x1x4x8xf32>,
                      %value: tensor<1x1x1x8xf16>) {
  // expected-error @below {{requires the value of the storage's element type}}
  %0 = ggml.store %storage, %value
    : (tensor<1x1x4x8xf32>, tensor<1x1x1x8xf16>) -> tensor<1x1x4x8xf32>
  return
}

// -----

func.func @norm_type(%x: tensor<1x1x2x8xf16>) {
  // expected-error @below {{requires f32 input and result tensors}}
  %0 = ggml.norm %x {epsilon = 1.0e-6 : f32}
    : (tensor<1x1x2x8xf16>) -> tensor<1x1x2x8xf16>
  return
}

// -----

func.func @im2col_stride(%kernel: tensor<2x3x2x2xf16>,
                         %image: tensor<1x3x4x6xf32>) {
  // expected-error @below {{requires positive strides and dilations and non-negative paddings}}
  %0 = ggml.im2col %kernel, %image {stride0 = 0 : i64, stride1 = 2 : i64,
                                    padding0 = 0 : i64, padding1 = 0 : i64,
                                    dilation0 = 1 : i64, dilation1 = 1 : i64,
                                    two_dimensional = 1 : i64}
    : (tensor<2x3x2x2xf16>, tensor<1x3x4x6xf32>) -> tensor<1x2x3x12xf16>
  return
}

// -----

func.func @im2col_channels(%kernel: tensor<2x4x2x2xf16>,
                           %image: tensor<1x3x4x6xf32>) {
  // expected-error @below {{requires the kernel's and the input's channels to match}}
  %0 = ggml.im2col %kernel, %image {stride0 = 2 : i64, stride1 = 2 : i64,
                                    padding0 = 0 : i64, padding1 = 0 : i64,
                                    dilation0 = 1 : i64, dilation1 = 1 : i64,
                                    two_dimensional = 1 : i64}
    : (tensor<2x4x2x2xf16>, tensor<1x3x4x6xf32>) -> tensor<1x2x3x16xf16>
  return
}

// -----

func.func @upscale_mode(%t: tensor<1x4x3x3xf32>) {
  // expected-error @below {{requires a GGML scale mode}}
  %0 = ggml.upscale %t {mode = 3 : i64}
    : (tensor<1x4x3x3xf32>) -> tensor<1x4x5x6xf32>
  return
}
