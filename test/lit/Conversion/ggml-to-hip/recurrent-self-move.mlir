// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// llama.cpp moves the gathered state of a one-row cache into the cache before
// it reads it (a copy of the cache onto itself). The convolution still reads
// and writes its columns in the cache.

#cache = #ggml.layout<ne = [30720, 1, 1, 1], nb = [4, 122880, 122880, 122880], offset = 0>
#ids = #ggml.layout<ne = [1, 1, 1, 1], nb = [4, 4, 4, 4], offset = 0>
#state = #ggml.layout<ne = [3, 10240, 1, 1], nb = [4, 12, 122880, 122880], offset = 0>
#x = #ggml.layout<ne = [10240, 1, 1, 1], nb = [4, 40960, 40960, 40960], offset = 0>
#xt = #ggml.layout<ne = [1, 10240, 1, 1], nb = [40960, 4, 40960, 40960], offset = 0>
#cat = #ggml.layout<ne = [4, 10240, 1, 1], nb = [4, 16, 163840, 163840], offset = 0>
#tail = #ggml.layout<ne = [3, 10240, 1, 1], nb = [4, 16, 163840, 163840], offset = 4>
#w = #ggml.layout<ne = [4, 10240, 1, 1], nb = [4, 16, 163840, 163840], offset = 0>

// CHECK-LABEL: func.func @conv_state_moved(
// CHECK-NOT: hip.gather
// CHECK: hip.ssm_conv_ggml_cache
// CHECK-SAME: activation = "silu"
// CHECK-NOT: hip.gather
func.func @conv_state_moved(%cache: tensor<1x1x1x30720xf32, #cache>,
                            %ids: tensor<1x1x1x1xi32, #ids>,
                            %x: tensor<1x1x1x10240xf32, #x>,
                            %w: tensor<1x1x10240x4xf32, #w>)
    -> (tensor<1x1x1x10240xf32, #x>, tensor<1x1x1x30720xf32, #cache>) {
  %c = ggml.reshape %cache : (tensor<1x1x1x30720xf32, #cache>) -> tensor<1x1x1x30720xf32, #cache>
  %g = ggml.get_rows %c, %ids : (tensor<1x1x1x30720xf32, #cache>, tensor<1x1x1x1xi32, #ids>) -> tensor<1x1x1x30720xf32, #cache>
  %row = ggml.view %g : (tensor<1x1x1x30720xf32, #cache>) -> tensor<1x1x1x30720xf32, #cache>
  %slot = ggml.view %c : (tensor<1x1x1x30720xf32, #cache>) -> tensor<1x1x1x30720xf32, #cache>
  %moved = ggml.cpy %row, %slot : (tensor<1x1x1x30720xf32, #cache>, tensor<1x1x1x30720xf32, #cache>) -> tensor<1x1x1x30720xf32, #cache>
  %s = ggml.reshape %moved : (tensor<1x1x1x30720xf32, #cache>) -> tensor<1x1x10240x3xf32, #state>
  %xt = ggml.permute %x {axes = [1, 0, 2, 3]} : (tensor<1x1x1x10240xf32, #x>) -> tensor<1x1x10240x1xf32, #xt>
  %cat = ggml.concat %s, %xt {dimension = 0 : i64} : (tensor<1x1x10240x3xf32, #state>, tensor<1x1x10240x1xf32, #xt>) -> tensor<1x1x10240x4xf32, #cat>
  %tail = ggml.view %cat : (tensor<1x1x10240x4xf32, #cat>) -> tensor<1x1x10240x3xf32, #tail>
  %written = ggml.cpy %tail, %moved : (tensor<1x1x10240x3xf32, #tail>, tensor<1x1x1x30720xf32, #cache>) -> tensor<1x1x1x30720xf32, #cache>
  %y = ggml.ssm_conv %cat, %w : (tensor<1x1x10240x4xf32, #cat>, tensor<1x1x10240x4xf32, #w>) -> tensor<1x1x1x10240xf32, #x>
  %a = ggml.unary %y {unary_kind = #ggml.unary_kind<silu>} : (tensor<1x1x1x10240xf32, #x>) -> tensor<1x1x1x10240xf32, #x>
  return %a, %written : tensor<1x1x1x10240xf32, #x>, tensor<1x1x1x30720xf32, #cache>
}
