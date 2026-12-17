// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main_graph(%ctx: !hip.context, %input: tensor<1x2x8x8xf32>,
                        %weight: tensor<3x2x3x3xf32>) -> tensor<1x3x6x6xf32> {
    %c1 = arith.constant 1 : index
    %out = tensor.empty(%c1) : tensor<?x3x6x6xf32>
    %init = tensor.cast %out : tensor<?x3x6x6xf32> to tensor<1x3x6x6xf32>
    %result = hip.conv(%ctx) ins(%input, %weight : tensor<1x2x8x8xf32>, tensor<3x2x3x3xf32>)
        outs(%init : tensor<1x3x6x6xf32>)
        {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
         pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x3x6x6xf32>
    return %result : tensor<1x3x6x6xf32>
  }
}
