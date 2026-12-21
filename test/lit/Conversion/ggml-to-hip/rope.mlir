// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/single.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=LOWERED
// RUN: hip-mlir-opt %t/shared.mlir --hip-add-context-arg --convert-ggml-to-hip --cse | FileCheck %s --check-prefix=SHARED
// RUN: hip-mlir-opt %t/shared.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SHARED
// RUN: hip-mlir-opt %t/unshared.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=UNSHARED
// RUN: hip-mlir-opt %t/yarn.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=YARN
// RUN: hip-mlir-opt %t/imrope.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=IMROPE
// RUN: hip-mlir-opt %t/partial.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=PARTIAL

// A rotation's angles are computed in the step from its positions, as
// llama.cpp's GPU RoPE computes them: the position times powf(theta_scale,
// pair), with theta_scale = powf(base, -2 / dimension); the amplitude is the
// attention factor. The rotation (hip.head_norm_rope) reads the cosines and
// sines by row. Nothing says how far the positions reach, because nothing
// has to.
// LOWERED-LABEL: func.func @single
// LOWERED: %[[POWERS:.*]] = hip.constant {source_name = "ggml.rope.powers", value = dense<{{\[\[\[}}1.000000e+00, 0.00999999977]]]> : tensor<1x1x2xf32>}
// LOWERED: %[[POSITIONS:.*]] = hip.cast
// LOWERED-SAME: : tensor<1x2x1xf32>
// LOWERED: %[[ANGLES:.*]] = hip.mul(%{{.*}}) ins(%[[POSITIONS]], %[[POWERS]]
// LOWERED: %[[COS:.*]] = hip.cos(%{{.*}}) ins(%[[ANGLES]]
// LOWERED: %[[SIN:.*]] = hip.sin(%{{.*}}) ins(%[[ANGLES]]
// LOWERED-NOT: position_ids
// LOWERED: hip.head_norm_rope(%{{.*}}) ins(%{{.*}} : tensor<2x4xf32>) cos(%[[COS]] : tensor<1x2x2xf32>) sin(%[[SIN]] : tensor<1x2x2xf32>) outs
// LOWERED-SAME: interleaved = 1 : i64
// LOWERED-NOT: ggml.rope

// Rotations by the same positions and parameters share one computation of
// the cosines and sines, made as the first is converted.
// SHARED-LABEL: func.func @shared
// SHARED: %[[COS:.*]] = hip.cos
// SHARED: %[[SIN:.*]] = hip.sin
// SHARED-NOT: hip.cos
// SHARED: hip.head_norm_rope({{.*}} cos(%[[COS]] : {{.*}}) sin(%[[SIN]] :
// SHARED-NOT: hip.cos
// SHARED: hip.head_norm_rope({{.*}} cos(%[[COS]] : {{.*}}) sin(%[[SIN]] :

// Rotations by other parameters (here the base) make their own.
// UNSHARED-LABEL: func.func @unshared
// UNSHARED-COUNT-2: hip.cos

// A rotation of a head's first dimensions only, with frequency factors given
// for the whole head (Step-3.5's): the factors of the rotated pairs, the first.
// PARTIAL-LABEL: func.func @partial
// PARTIAL: tensor.extract_slice %{{.*}}[0, 0, 0] [1, 1, 2] [1, 1, 1] : tensor<1x1x4xf32> to tensor<1x1x2xf32>
// PARTIAL: hip.div
// PARTIAL: hip.head_norm_rope
// PARTIAL-SAME: rotary_dim = 4 : i64
// PARTIAL-NOT: ggml.rope

//--- partial.mlir
module {
  func.func @partial(%input: tensor<1x2x1x8xf32>,
                     %positions: tensor<1x1x1x2xi32>,
                     %factors: tensor<1x1x1x4xf32>) -> tensor<1x2x1x8xf32> {
    %result = "ggml.rope"(%input, %positions, %factors) <{
      attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
      beta_slow = 1.0 : f32, dimensions = 4 : i64,
      extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
      frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<neox>,
      original_context = 8 : i64
    }> : (tensor<1x2x1x8xf32>, tensor<1x1x1x2xi32>, tensor<1x1x1x4xf32>)
      -> tensor<1x2x1x8xf32>
    return %result : tensor<1x2x1x8xf32>
  }
}

// A rotation of a head's first dimensions only, with frequency factors given
// for the whole head (Step-3.5's): the factors of the rotated pairs, the first.
// PARTIAL-LABEL: func.func @partial
// PARTIAL: tensor.extract_slice %{{.*}}[0, 0, 0] [1, 1, 2] [1, 1, 1] : tensor<1x1x4xf32> to tensor<1x1x2xf32>
// PARTIAL: hip.div
// PARTIAL: hip.rope
// PARTIAL-SAME: rotary_embedding_dim = 4 : i64
// PARTIAL-NOT: ggml.rope

//--- partial.mlir
module {
  func.func @partial(%input: tensor<1x2x1x8xf32>,
                     %positions: tensor<1x1x1x2xi32>,
                     %factors: tensor<1x1x1x4xf32>) -> tensor<1x2x1x8xf32> {
    %result = "ggml.rope"(%input, %positions, %factors) <{
      attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
      beta_slow = 1.0 : f32, dimensions = 4 : i64,
      extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
      frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<neox>,
      original_context = 8 : i64
    }> : (tensor<1x2x1x8xf32>, tensor<1x1x1x2xi32>, tensor<1x1x1x4xf32>)
      -> tensor<1x2x1x8xf32>
    return %result : tensor<1x2x1x8xf32>
  }
}

//--- single.mlir
module {
  func.func @single(%input: tensor<1x2x1x4xf32>,
                    %positions: tensor<1x1x1x2xi32>) -> tensor<1x2x1x4xf32> {
    %result = "ggml.rope"(%input, %positions) <{
      attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
      beta_slow = 1.0 : f32, dimensions = 4 : i64,
      extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
      frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<normal>,
      original_context = 8 : i64
    }> : (tensor<1x2x1x4xf32>, tensor<1x1x1x2xi32>)
      -> tensor<1x2x1x4xf32>
    return %result : tensor<1x2x1x4xf32>
  }
}

//--- shared.mlir
module {
  func.func @shared(%query: tensor<1x2x2x4xf32>, %key: tensor<1x2x1x4xf32>,
                    %positions: tensor<1x1x1x2xi32>)
      -> (tensor<1x2x2x4xf32>, tensor<1x2x1x4xf32>) {
    %q = "ggml.rope"(%query, %positions) <{
      attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
      beta_slow = 1.0 : f32, dimensions = 4 : i64,
      extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
      frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<neox>,
      original_context = 8 : i64
    }> : (tensor<1x2x2x4xf32>, tensor<1x1x1x2xi32>)
      -> tensor<1x2x2x4xf32>
    %k = "ggml.rope"(%key, %positions) <{
      attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
      beta_slow = 1.0 : f32, dimensions = 4 : i64,
      extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
      frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<neox>,
      original_context = 8 : i64
    }> : (tensor<1x2x1x4xf32>, tensor<1x1x1x2xi32>)
      -> tensor<1x2x1x4xf32>
    return %q, %k : tensor<1x2x2x4xf32>, tensor<1x2x1x4xf32>
  }
}

//--- unshared.mlir
module {
  func.func @unshared(%query: tensor<1x2x2x4xf32>, %key: tensor<1x2x1x4xf32>,
                      %positions: tensor<1x1x1x2xi32>)
      -> (tensor<1x2x2x4xf32>, tensor<1x2x1x4xf32>) {
    %q = "ggml.rope"(%query, %positions) <{
      attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
      beta_slow = 1.0 : f32, dimensions = 4 : i64,
      extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
      frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<neox>,
      original_context = 8 : i64
    }> : (tensor<1x2x2x4xf32>, tensor<1x1x1x2xi32>)
      -> tensor<1x2x2x4xf32>
    %k = "ggml.rope"(%key, %positions) <{
      attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
      beta_slow = 1.0 : f32, dimensions = 4 : i64,
      extension_factor = 0.0 : f32, frequency_base = 500000.0 : f32,
      frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<neox>,
      original_context = 8 : i64
    }> : (tensor<1x2x1x4xf32>, tensor<1x1x1x2xi32>)
      -> tensor<1x2x1x4xf32>
    return %q, %k : tensor<1x2x2x4xf32>, tensor<1x2x1x4xf32>
  }
}

// YaRN (gpt-oss's): pair i turns by its interpolated angle (the frequency
// scale's) times 1 - mix_i plus its extrapolated angle times mix_i, mix_i the
// ramp between the truncated correction dimensions (here 0 and 1) times the
// extension factor; the amplitude grows by 0.1 * ln(1 / frequency scale).
// YARN-LABEL: func.func @yarn
// YARN-DAG: hip.constant {source_name = "ggml.rope.yarn_interpolation", value = dense<{{\[\[\[}}0.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00]]]>
// YARN-DAG: hip.constant {source_name = "ggml.rope.yarn_extrapolation", value = dense<{{\[\[\[}}1.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00]]]>
// YARN-DAG: hip.constant {source_name = "ggml.rope.amplitude", value = dense<1.13862944> : tensor<1x1x1xf32>}
// YARN: hip.add
// YARN: hip.cos
// YARN: hip.head_norm_rope
// YARN-NOT: ggml.rope

//--- yarn.mlir
module {
  func.func @yarn(%input: tensor<1x2x1x8xf32>,
                  %positions: tensor<1x1x1x2xi32>) -> tensor<1x2x1x8xf32> {
    %result = "ggml.rope"(%input, %positions) <{
      attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
      beta_slow = 1.0 : f32, dimensions = 8 : i64,
      extension_factor = 1.0 : f32, frequency_base = 10000.0 : f32,
      frequency_scale = 0.25 : f32, mode = #ggml.rope_mode<neox>,
      original_context = 8 : i64
    }> : (tensor<1x2x1x8xf32>, tensor<1x1x1x2xi32>)
      -> tensor<1x2x1x8xf32>
    return %result : tensor<1x2x1x8xf32>
  }
}

// Multi-section RoPE (IMROPE, Qwen3.5's): four position rows, one a section;
// each rotary pair turns by its section's position, the sections
// interleaved - pairs 0, 3 by time (t), 1 by height (h), 2 by width (w) -
// and the halves rotated as NEOX's.
// IMROPE-LABEL: func.func @imrope
// IMROPE: hip.constant {value = dense<{{\[\[\[}}1.000000e+00, 0.000000e+00, 0.000000e+00, 1.000000e+00]]]> : tensor<1x1x4xf32>}
// IMROPE: hip.constant {value = dense<{{\[\[\[}}0.000000e+00, 1.000000e+00, 0.000000e+00, 0.000000e+00]]]> : tensor<1x1x4xf32>}
// IMROPE: hip.constant {value = dense<{{\[\[\[}}0.000000e+00, 0.000000e+00, 1.000000e+00, 0.000000e+00]]]> : tensor<1x1x4xf32>}
// IMROPE: hip.head_norm_rope
// IMROPE-NOT: interleaved = 1
// IMROPE-NOT: ggml.rope

//--- imrope.mlir
module {
  func.func @imrope(%input: tensor<1x2x1x8xf32>,
                    %positions: tensor<1x1x1x8xi32>) -> tensor<1x2x1x8xf32> {
    %result = "ggml.rope"(%input, %positions) <{
      attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
      beta_slow = 1.0 : f32, dimensions = 8 : i64,
      extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
      frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<imrope>,
      original_context = 8 : i64, sections = [2, 1, 1, 0]
    }> : (tensor<1x2x1x8xf32>, tensor<1x1x1x8xi32>)
      -> tensor<1x2x1x8xf32>
    return %result : tensor<1x2x1x8xf32>
  }
}
