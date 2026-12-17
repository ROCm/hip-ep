##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_executable(test-pytorch-target-dialects TargetDialectsTest.cpp)
target_compile_features(test-pytorch-target-dialects PRIVATE cxx_std_17)
target_link_libraries(test-pytorch-target-dialects PRIVATE
  HipTorchToHip
  HipDialectIR
  MLIRParser
  MLIRPass
)
add_test(NAME HipPyTorch.TargetDialects
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/conv-target.mlir"
)
add_test(NAME HipPyTorch.ParseConv2d
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-conv2d.mlir"
)
add_test(NAME HipPyTorch.ParseDecode
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-decode.mlir"
)
add_test(NAME HipPyTorch.RejectInvalidTorchIR
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-invalid.mlir" "type of return operand"
)
add_test(NAME HipPyTorch.LowerConv2d
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-conv2d.mlir" --lower hip.conv
)
add_test(NAME HipPyTorch.RejectUnsupportedOperation
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-unsupported.mlir" --reject-lowering
    "failed to legalize operation 'torch.aten.expm1'"
)
add_test(NAME HipPyTorch.LowerMatmul
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-matmul.mlir" --lower hip.matmul
)
add_test(NAME HipPyTorch.LowerTensorCastsAndLayout
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-tensor.mlir" --lower hip.cast
)
add_test(NAME HipPyTorch.LowerBoolMask
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-bool-mask.mlir" --lower hip.not
)
add_test(NAME HipPyTorch.LowerSpecialTokenMask
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-special-token-mask.mlir" --lower hip.equal
)
add_test(NAME HipPyTorch.LowerConstantRangeAndComparisons
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-constant-range-comparison.mlir" --lower hip.range
)
add_test(NAME HipPyTorch.LowerEmbedding
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-embedding.mlir" --lower hip.gather
)
add_test(NAME HipPyTorch.LowerArithmetic
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-arithmetic.mlir" --lower hip.add
)
add_test(NAME HipPyTorch.LowerLayerNorm
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-layer-norm.mlir" --lower hip.layer_norm
)
add_test(NAME HipPyTorch.LowerMaskedAttention
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-sdpa.mlir" --lower hip.where
)
add_test(NAME HipPyTorch.LowerStaticLayouts
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-static-layouts.mlir" --lower hip.concat
)
add_test(NAME HipPyTorch.LowerIndexing
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-indexing.mlir" --lower hip.gather
)
add_test(NAME HipPyTorch.RejectUnsupportedFloat64Cast
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-fp64-reduction.mlir" --reject-lowering
    "FP64 tensor casts are unsupported by the existing HIP runtime"
)
add_test(NAME HipPyTorch.LowerElementwiseMath
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-elementwise-math.mlir" --lower hip.gelu
)
add_test(NAME HipPyTorch.LowerPositionalMath
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-positional-math.mlir" --lower hip.arg_max
)
add_test(NAME HipPyTorch.LowerActivations
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-activations.mlir" --lower hip.sigmoid
)
add_test(NAME HipPyTorch.LowerSort
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-sort.mlir" --lower hip.reverse
)
set_tests_properties(
  HipPyTorch.LowerActivations
  HipPyTorch.LowerSort
  HipPyTorch.LowerElementwiseMath
  HipPyTorch.LowerPositionalMath
  HipPyTorch.LowerStaticLayouts
  HipPyTorch.LowerIndexing
  HipPyTorch.RejectUnsupportedFloat64Cast
  HipPyTorch.LowerArithmetic
  HipPyTorch.LowerLayerNorm
  HipPyTorch.LowerMaskedAttention
  HipPyTorch.LowerEmbedding
  HipPyTorch.LowerMatmul
  HipPyTorch.LowerTensorCastsAndLayout
  HipPyTorch.LowerBoolMask
  HipPyTorch.LowerSpecialTokenMask
  HipPyTorch.LowerConstantRangeAndComparisons
  HipPyTorch.LowerConv2d
  HipPyTorch.RejectUnsupportedOperation
  HipPyTorch.TargetDialects
  HipPyTorch.ParseConv2d
  HipPyTorch.ParseDecode
  HipPyTorch.RejectInvalidTorchIR
  PROPERTIES LABELS pytorch
)

add_test(NAME HipPyTorch.RejectUncheckedMultiIndex
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-gather-nd.mlir" --reject-lowering
    "multiple advanced indices require constant in-bounds Cartesian coordinates"
)
add_test(NAME HipPyTorch.LowerGatherElements
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-gather-elements.mlir" --lower hip.gather_elements
)
set_tests_properties(HipPyTorch.RejectUncheckedMultiIndex HipPyTorch.LowerGatherElements
  PROPERTIES LABELS pytorch
)


add_test(NAME HipPyTorch.LowerBroadcastArithmetic
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-broadcast-arithmetic.mlir" --lower hip.add
)
add_test(NAME HipPyTorch.LowerInputBoundsAndMaskCount
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-input-bounds.mlir" --lower hip.reduce_sum
)
set_tests_properties(HipPyTorch.LowerBroadcastArithmetic
  HipPyTorch.LowerInputBoundsAndMaskCount
  PROPERTIES LABELS pytorch
)


add_test(NAME HipPyTorch.LowerMaxPool2d
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-max-pool2d.mlir" --lower hip.pool
)
set_tests_properties(HipPyTorch.LowerMaxPool2d PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerStaticCartesianIndex
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-cartesian-index.mlir" --lower hip.gather
)
set_tests_properties(HipPyTorch.LowerStaticCartesianIndex PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.Capabilities
  COMMAND test-pytorch-target-dialects --capabilities
)
add_test(NAME HipPyTorch.RejectStaleImporterPolicy
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-stale-import-policy.mlir" --reject-lowering
    "Torch importer keep-whole digest does not match this frontend"
)
add_test(NAME HipPyTorch.LowerCopyAndCompare
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-copy-compare.mlir" --lower hip.expand
)
add_test(NAME HipPyTorch.LowerMinAll
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-min-all.mlir" --lower hip.reduce_min
)
add_test(NAME HipPyTorch.LowerNoncontiguousReduction
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-noncontiguous-reduction.mlir" --lower hip.reduce_sum
)
set_tests_properties(HipPyTorch.Capabilities HipPyTorch.RejectStaleImporterPolicy
  HipPyTorch.LowerCopyAndCompare HipPyTorch.LowerMinAll HipPyTorch.LowerNoncontiguousReduction PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerBoolRepeatCat
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-bool-repeat-cat.mlir" --lower hip.expand
)
add_test(NAME HipPyTorch.LowerMinDim
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-min-dim.mlir" --lower hip.neg
)
set_tests_properties(HipPyTorch.LowerBoolRepeatCat HipPyTorch.LowerMinDim PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerSoftmaxHalfToFloat
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-softmax-half-to-float.mlir" --lower hip.miopen.softmax
)
add_test(NAME HipPyTorch.LowerSiLU
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-silu.mlir" --lower hip.sigmoid
)
set_tests_properties(HipPyTorch.LowerSoftmaxHalfToFloat HipPyTorch.LowerSiLU PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerReshapeStack
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-reshape-stack.mlir" --lower hip.concat
)
add_test(NAME HipPyTorch.LowerUnaryMath
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-unary-math.mlir" --lower hip.sqrt
)
set_tests_properties(HipPyTorch.LowerReshapeStack HipPyTorch.LowerUnaryMath PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerHighRankBroadcast
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-highrank-broadcast.mlir" --lower hip.expand
)
set_tests_properties(HipPyTorch.LowerHighRankBroadcast PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerLinear
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-linear.mlir" --lower hip.gemm
)
add_test(NAME HipPyTorch.LowerSoftmaxInt
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-softmax-int.mlir" --lower hip.miopen.softmax
)
set_tests_properties(HipPyTorch.LowerLinear HipPyTorch.LowerSoftmaxInt PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerOtherPooling
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-other-pooling.mlir" --lower hip.pool
)
add_test(NAME HipPyTorch.LowerGroupNorm
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-group-norm.mlir" --lower hip.group_norm
)
set_tests_properties(HipPyTorch.LowerOtherPooling HipPyTorch.LowerGroupNorm PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerMeanDim
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-mean-dim.mlir" --lower hip.reduce_mean
)
set_tests_properties(HipPyTorch.LowerMeanDim PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerBilinearResize
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-bilinear-resize.mlir" --lower hip.resize
)
add_test(NAME HipPyTorch.LowerDirectMatmul
  COMMAND test-pytorch-target-dialects
    "${CMAKE_CURRENT_SOURCE_DIR}/torch-matmul-direct.mlir" --lower hip.matmul
)
set_tests_properties(HipPyTorch.LowerBilinearResize HipPyTorch.LowerDirectMatmul PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerRemainingStaticShapes COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-port-static-shape.mlir" --lower hip.reverse)
set_tests_properties(HipPyTorch.LowerRemainingStaticShapes PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerRemainingCreation COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-port-creation.mlir" --lower hip.constant)
set_tests_properties(HipPyTorch.LowerRemainingCreation PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerAxisExtrema COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-axis-extrema.mlir" --lower hip.reduce_max)
set_tests_properties(HipPyTorch.LowerAxisExtrema PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerArgmaxStatic COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-argmax-static.mlir" --lower hip.arg_max)
set_tests_properties(HipPyTorch.LowerArgmaxStatic PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerRmsNormStatic COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-rmsnorm-static.mlir" --lower hip.rms_norm)
set_tests_properties(HipPyTorch.LowerRmsNormStatic PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerStaticIndexOps COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-static-index-ops.mlir" --lower hip.scatter_elements)
set_tests_properties(HipPyTorch.LowerStaticIndexOps PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerTensorComparisonActivations COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-tensor-comparison-activations.mlir" --lower hip.less)
set_tests_properties(HipPyTorch.LowerTensorComparisonActivations PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerStaticBatchNorm COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-batchnorm-static.mlir" --lower hip.batch_norm)
set_tests_properties(HipPyTorch.LowerStaticBatchNorm PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerStaticAll COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-all-static.mlir" --lower hip.reduce_sum)
set_tests_properties(HipPyTorch.LowerStaticAll PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerKnownResampling COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-port-resampling.mlir" --lower hip.grid_sample)
set_tests_properties(HipPyTorch.LowerKnownResampling PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerStaticL2Norm COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-l2norm-static.mlir" --lower hip.reduce_l2)
set_tests_properties(HipPyTorch.LowerStaticL2Norm PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerMaxPoolUnusedIndices COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-maxpool-indices-dead.mlir" --lower hip.pool)
set_tests_properties(HipPyTorch.LowerMaxPoolUnusedIndices PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerAdaptivePoolUnusedIndices COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-adaptive-maxpool-dead-indices.mlir" --lower hip.pool)
set_tests_properties(HipPyTorch.LowerAdaptivePoolUnusedIndices PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerTopkFullAxis COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-topk-full-static.mlir" --lower hip.top_k)
set_tests_properties(HipPyTorch.LowerTopkFullAxis PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.LowerStableMath COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-port-stable-math.mlir" --lower hip.log)
set_tests_properties(HipPyTorch.LowerStableMath PROPERTIES LABELS pytorch)
add_test(NAME HipPyTorch.RejectInvalidIndexSelect COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-invalid-index-select.mlir" --reject-lowering "torch.aten.index_select")
add_test(NAME HipPyTorch.RejectInvalidIndexPut COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-invalid-index-put.mlir" --reject-lowering "torch.aten.index_put")
set_tests_properties(HipPyTorch.RejectInvalidIndexSelect HipPyTorch.RejectInvalidIndexPut PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerVarianceSplat COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-variance-splat.mlir" --lower hip.constant)
set_tests_properties(HipPyTorch.LowerVarianceSplat PROPERTIES LABELS pytorch)

add_test(NAME HipPyTorch.LowerRemainingArithmetic COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-port-arithmetic.mlir" --lower hip.mod)
set_tests_properties(HipPyTorch.LowerRemainingArithmetic PROPERTIES LABELS pytorch)

# Adds a test-pytorch-target-dialects test labelled pytorch. MODE is one of
# --lower, --expect-ir, --reject-ir or --reject-lowering; ARGUMENT is the op
# name, the IR text or the diagnostic the mode checks.
function(add_pytorch_target_dialects_test name fixture mode argument)
  add_test(NAME ${name}
    COMMAND test-pytorch-target-dialects
      "${CMAKE_CURRENT_SOURCE_DIR}/${fixture}" ${mode} "${argument}"
  )
  set_tests_properties(${name} PROPERTIES LABELS pytorch)
endfunction()

add_pytorch_target_dialects_test(HipPyTorch.LowerSplitDim
  torch-split-dim.mlir --lower "tensor.expand_shape")
add_pytorch_target_dialects_test(HipPyTorch.LowerSplitDimGroups
  torch-split-dim.mlir --expect-ir "[[0], [1, 2], [3]]")
add_pytorch_target_dialects_test(HipPyTorch.LowerPixelShuffle
  torch-pixel-shuffle.mlir --lower "hip.transpose")
add_pytorch_target_dialects_test(HipPyTorch.LowerPixelShuffleRank3
  torch-pixel-shuffle.mlir --expect-ir "perm = [0, 3, 1, 4, 2]")
add_pytorch_target_dialects_test(HipPyTorch.LowerPixelShuffleRank4
  torch-pixel-shuffle.mlir --expect-ir "perm = [0, 1, 4, 2, 5, 3]")
add_pytorch_target_dialects_test(HipPyTorch.LowerPixelShuffleLeadingDims
  torch-pixel-shuffle.mlir --expect-ir "perm = [0, 1, 2, 5, 3, 6, 4]")
add_pytorch_target_dialects_test(HipPyTorch.LowerPixelShuffleCollapse
  torch-pixel-shuffle.mlir --expect-ir "[[0], [1], [2, 3], [4, 5]]")
add_pytorch_target_dialects_test(HipPyTorch.LowerPixelShuffleExpandOrder
  torch-pixel-shuffle.mlir --expect-ir "output_shape [1, 3, 2, 2, 3, 5]")
add_pytorch_target_dialects_test(HipPyTorch.LowerPixelShuffleFactorOne
  torch-pixel-shuffle-factor-one.mlir --reject-ir "hip.transpose")
add_pytorch_target_dialects_test(HipPyTorch.LowerDecomposedPixelShuffle
  torch-pixel-shuffle-decomposed.mlir --lower "hip.transpose")
add_pytorch_target_dialects_test(HipPyTorch.RejectPixelShuffleChannels
  torch-invalid-pixel-shuffle-channels.mlir --reject-lowering
  "failed to legalize operation 'torch.aten.pixel_shuffle'")
add_pytorch_target_dialects_test(HipPyTorch.RejectSplitDimExtent
  torch-invalid-split-dim-extent.mlir --reject-lowering
  "failed to legalize operation 'torch.prims.split_dim'")
add_pytorch_target_dialects_test(HipPyTorch.RejectPixelShuffleShape
  torch-invalid-pixel-shuffle-shape.mlir --reject-lowering
  "failed to legalize operation 'torch.aten.pixel_shuffle'")
add_pytorch_target_dialects_test(HipPyTorch.RejectSplitDimShape
  torch-invalid-split-dim-shape.mlir --reject-lowering
  "failed to legalize operation 'torch.prims.split_dim'")

add_pytorch_target_dialects_test(HipPyTorch.LowerConcat
  torch-concat.mlir --lower "hip.concat")
add_pytorch_target_dialects_test(HipPyTorch.LowerWeightNormReduceSum
  torch-weight-norm.mlir --lower "hip.reduce_sum")
add_pytorch_target_dialects_test(HipPyTorch.LowerWeightNormSqrt
  torch-weight-norm.mlir --lower "hip.sqrt")
add_pytorch_target_dialects_test(HipPyTorch.LowerWeightNormDiv
  torch-weight-norm.mlir --lower "hip.div")
add_pytorch_target_dialects_test(HipPyTorch.LowerWeightNormMul
  torch-weight-norm.mlir --lower "hip.mul")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffSub
  torch-diff.mlir --lower "hip.sub")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffNarrow
  torch-diff.mlir --lower "tensor.extract_slice")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffPadding
  torch-diff.mlir --lower "hip.concat")
add_pytorch_target_dialects_test(HipPyTorch.LowerWeightNormDim0Axes
  torch-weight-norm.mlir --expect-ir "reduced_axes = array<i64: 1, 2>} : tensor<4x1x1xf32>")
add_pytorch_target_dialects_test(HipPyTorch.LowerWeightNormMiddleFirstAxis
  torch-weight-norm.mlir --expect-ir "reduced_axes = array<i64: 0>} : tensor<1x3x4xf32>")
add_pytorch_target_dialects_test(HipPyTorch.LowerWeightNormMiddleSecondAxis
  torch-weight-norm.mlir --expect-ir "reduced_axes = array<i64: 2>} : tensor<1x3x1xf32>")
add_pytorch_target_dialects_test(HipPyTorch.LowerWeightNormWholeTensorAxes
  torch-weight-norm.mlir --expect-ir "reduced_axes = array<i64: 0, 1>} : tensor<1x1xf32>")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffUpperSlice
  torch-diff.mlir --expect-ir "%extracted_slice = tensor.extract_slice %arg1[0, 1] [4, 4] [1, 1]")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffLowerSlice
  torch-diff.mlir --expect-ir "%extracted_slice_5 = tensor.extract_slice %arg1[0, 0] [4, 4] [1, 1]")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffSubOperandOrder
  torch-diff.mlir --expect-ir "hip.sub(%arg0) ins(%extracted_slice, %extracted_slice_5 :")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffPaddedUpperSlice
  torch-diff.mlir --expect-ir "%extracted_slice = tensor.extract_slice %1[1] [8] [1]")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffPaddedSubOperandOrder
  torch-diff.mlir --expect-ir "%3 = hip.sub(%arg0) ins(%extracted_slice, %extracted_slice_6 :")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffEmptyOrderExceedsExtent
  torch-diff-empty.mlir --expect-ir "tensor.extract_slice %arg1[0, 0] [4, 0] [1, 1] : tensor<4x3xf32> to tensor<4x0xf32>")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffEmptyPaddedExtent
  torch-diff-empty.mlir --expect-ir "tensor.extract_slice %arg1[0, 0] [2, 0] [1, 1] : tensor<2x2xf32> to tensor<2x0xf32>")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffEmptyHasNoSub
  torch-diff-empty.mlir --reject-ir "hip.sub")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffEmptyHasNoConcat
  torch-diff-empty.mlir --reject-ir "hip.concat")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffZeroOrder
  torch-diff-zero-order.mlir --reject-ir "hip.concat")
add_pytorch_target_dialects_test(HipPyTorch.LowerBooleanXor
  torch-diff-bool.mlir --lower "hip.not")
add_pytorch_target_dialects_test(HipPyTorch.LowerDiffInteger
  torch-diff-integer.mlir --lower "hip.sub")
add_pytorch_target_dialects_test(HipPyTorch.LowerIntegerSub
  torch-integer-sub.mlir --lower "hip.sub")
add_pytorch_target_dialects_test(HipPyTorch.LowerBroadcastIntegerSub
  torch-integer-sub-broadcast.mlir --lower "hip.sub")
add_pytorch_target_dialects_test(HipPyTorch.LowerImporterLinear1d
  torch-upsample-linear1d-importer.mlir --lower "hip.resize")
add_pytorch_target_dialects_test(HipPyTorch.RejectDiffDynamicOrder
  torch-unmapped-diff-dynamic-order.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectUnlistedOperator
  torch-unmapped-operator-overload.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectIntegerXor
  torch-unmapped-integer-xor.mlir --reject-lowering
  "failed to legalize operation 'torch.aten.bitwise_xor.Tensor'")
add_pytorch_target_dialects_test(HipPyTorch.LowerFloatList
  torch-float-list.mlir --expect-ir "tensor<3xf64>")
add_pytorch_target_dialects_test(HipPyTorch.LowerIntListWithFloatList
  torch-float-list.mlir --expect-ir "tensor<2xi64>")
add_pytorch_target_dialects_test(HipPyTorch.RejectBilinearScaleFactors
  torch-unmapped-bilinear-scale-factors.mlir --reject-lowering
  "failed to legalize operation 'torch.aten.upsample_bilinear2d.vec'")
add_pytorch_target_dialects_test(HipPyTorch.RejectInterpolateScaleFactor
  torch-unmapped-interpolate-scale-factor.mlir --reject-lowering
  "failed to legalize operation 'torch.aten.__interpolate.size_list_scale_list'")
add_pytorch_target_dialects_test(HipPyTorch.RejectNearestScaleFactors
  torch-unmapped-nearest-scale-factors.mlir --reject-lowering
  "failed to legalize operation 'torch.aten.upsample_nearest2d.vec'")
add_pytorch_target_dialects_test(HipPyTorch.LowerLinear1dElementTypes
  torch-upsample-linear1d-element-types.mlir --lower "hip.resize")
add_pytorch_target_dialects_test(HipPyTorch.Linear1dElementTypesLinearMode
  torch-upsample-linear1d-element-types.mlir --expect-ir "mode = 1 : i64")
add_pytorch_target_dialects_test(HipPyTorch.Linear1dElementTypesHalfPixel
  torch-upsample-linear1d-element-types.mlir --expect-ir "coord_transform = 0 : i64")
add_pytorch_target_dialects_test(HipPyTorch.Linear1dElementTypesNoScales
  torch-upsample-linear1d-element-types.mlir --reject-ir "scales =")
add_pytorch_target_dialects_test(HipPyTorch.LowerLinear1dAlignCorners
  torch-upsample-linear1d-align-corners.mlir --expect-ir "coord_transform = 2 : i64")
add_pytorch_target_dialects_test(HipPyTorch.Linear1dAlignCornersOnly
  torch-upsample-linear1d-align-corners.mlir --reject-ir "coord_transform = 0")
add_pytorch_target_dialects_test(HipPyTorch.Linear1dAlignCornersNoScales
  torch-upsample-linear1d-align-corners.mlir --reject-ir "scales =")
add_pytorch_target_dialects_test(HipPyTorch.LowerLinear1dUnscaled
  torch-upsample-linear1d-unscaled.mlir --expect-ir "coord_transform = 0 : i64")
add_pytorch_target_dialects_test(HipPyTorch.Linear1dUnscaledNoScales
  torch-upsample-linear1d-unscaled.mlir --reject-ir "scales =")
add_pytorch_target_dialects_test(HipPyTorch.LowerLinear1dScaleFactors
  torch-upsample-linear1d-scaled.mlir --expect-ir "scales = [1.000000e+00, 1.000000e+00, 1.500000e+00]")
add_pytorch_target_dialects_test(HipPyTorch.LowerLinear1dScales
  torch-upsample-linear1d-scaled.mlir --expect-ir "scales = [1.000000e+00, 1.000000e+00, 1.750000e+00]")
add_pytorch_target_dialects_test(HipPyTorch.Linear1dScaledHalfPixel
  torch-upsample-linear1d-scaled.mlir --reject-ir "coord_transform = 2")
add_pytorch_target_dialects_test(HipPyTorch.RejectLinear1dAlignArgument
  torch-unmapped-linear1d-align-argument.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectLinear1dScaleArgument
  torch-unmapped-linear1d-scale-argument.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectLinear1dScaleFactorArgument
  torch-unmapped-linear1d-scale-factor-argument.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectLinear1dDynamic
  torch-unmapped-linear1d-dynamic.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectLinear1dSizeAndScale
  torch-invalid-linear1d-size-and-scale.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectLinear1dNoSizeOrScale
  torch-invalid-linear1d-no-size-or-scale.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectLinear1dScaleCount
  torch-invalid-linear1d-scale-count.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectLinear1dScaledLength
  torch-invalid-linear1d-scaled-length.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.LowerBicubic2d
  torch-upsample-bicubic2d.mlir --lower "hip.resize")
add_pytorch_target_dialects_test(HipPyTorch.Bicubic2dCubicMode
  torch-upsample-bicubic2d.mlir --expect-ir "mode = 2 : i64")
add_pytorch_target_dialects_test(HipPyTorch.Bicubic2dHalfPixel
  torch-upsample-bicubic2d.mlir --expect-ir "coord_transform = 0 : i64")
add_pytorch_target_dialects_test(HipPyTorch.Bicubic2dAlignCorners
  torch-upsample-bicubic2d.mlir --expect-ir "coord_transform = 2 : i64")
add_pytorch_target_dialects_test(HipPyTorch.Bicubic2dSizeNoScales
  torch-upsample-bicubic2d.mlir --reject-ir "scales =")
add_pytorch_target_dialects_test(HipPyTorch.Bicubic2dNoCoeff
  torch-upsample-bicubic2d.mlir --reject-ir "cubic_coeff_a")
add_pytorch_target_dialects_test(HipPyTorch.Bicubic2dNoExcludeOutside
  torch-upsample-bicubic2d.mlir --reject-ir "exclude_outside")
add_pytorch_target_dialects_test(HipPyTorch.LowerBicubic2dElementTypes
  torch-upsample-bicubic2d-element-types.mlir --lower "hip.resize")
add_pytorch_target_dialects_test(HipPyTorch.LowerBicubic2dScaleFactors
  torch-upsample-bicubic2d-scale-factors.mlir --expect-ir "scales = [1.000000e+00, 1.000000e+00, 1.500000e+00, 1.500000e+00]")
add_pytorch_target_dialects_test(HipPyTorch.LowerBicubic2dScales
  torch-upsample-bicubic2d-scales.mlir --expect-ir "scales = [1.000000e+00, 1.000000e+00, 1.500000e+00, 1.500000e+00]")
add_pytorch_target_dialects_test(HipPyTorch.LowerBicubic2dPerAxisFactors
  torch-upsample-bicubic2d-per-axis-factors.mlir --expect-ir "scales = [1.000000e+00, 1.000000e+00, 2.000000e+00, 1.500000e+00]")
add_pytorch_target_dialects_test(HipPyTorch.LowerBicubic2dExtentRatioFill
  torch-upsample-bicubic2d-extent-ratio-fill.mlir --expect-ir "scales = [1.000000e+00, 1.000000e+00, 1.3333333333333333, 1.500000e+00]")
add_pytorch_target_dialects_test(HipPyTorch.LowerBicubic2dKeptAxis
  torch-upsample-bicubic2d-kept-axis.mlir --expect-ir "scales = [1.000000e+00, 1.000000e+00, 1.000000e+00, 1.500000e+00]")
add_pytorch_target_dialects_test(HipPyTorch.LowerBicubic2dUnscaled
  torch-upsample-bicubic2d-unscaled.mlir --lower "hip.resize")
add_pytorch_target_dialects_test(HipPyTorch.Bicubic2dUnscaledNoScales
  torch-upsample-bicubic2d-unscaled.mlir --reject-ir "scales =")
add_pytorch_target_dialects_test(HipPyTorch.RejectBicubic2dAlignArgument
  torch-unmapped-bicubic2d-align-argument.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectBicubic2dScaleArgument
  torch-unmapped-bicubic2d-scale-argument.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectBicubic2dDynamic
  torch-unmapped-bicubic2d-dynamic.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectBicubic2dSizeAndScale
  torch-invalid-bicubic2d-size-and-scale.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectBicubic2dNoSizeOrScale
  torch-invalid-bicubic2d-no-size-or-scale.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectBicubic2dScaleCount
  torch-invalid-bicubic2d-scale-count.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectBicubic2dScaledLength
  torch-invalid-bicubic2d-scaled-length.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectBicubic2dScalesNoSize
  torch-invalid-bicubic2d-scales-no-size.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
add_pytorch_target_dialects_test(HipPyTorch.RejectBicubic2dRank
  torch-invalid-bicubic2d-rank.mlir --reject-lowering
  "failed to legalize operation 'torch.operator'")
