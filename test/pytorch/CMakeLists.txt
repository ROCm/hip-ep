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

add_test(NAME HipPyTorch.LowerSplitDim COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-split-dim.mlir" --lower "tensor.expand_shape")
add_test(NAME HipPyTorch.LowerSplitDimGroups COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-split-dim.mlir" --expect-ir "[[0], [1, 2], [3]]")
add_test(NAME HipPyTorch.LowerPixelShuffle COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-pixel-shuffle.mlir" --lower "hip.transpose")
add_test(NAME HipPyTorch.LowerPixelShuffleRank3 COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-pixel-shuffle.mlir" --expect-ir "perm = [0, 3, 1, 4, 2]")
add_test(NAME HipPyTorch.LowerPixelShuffleRank4 COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-pixel-shuffle.mlir" --expect-ir "perm = [0, 1, 4, 2, 5, 3]")
add_test(NAME HipPyTorch.LowerPixelShuffleLeadingDims COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-pixel-shuffle.mlir" --expect-ir "perm = [0, 1, 2, 5, 3, 6, 4]")
add_test(NAME HipPyTorch.LowerPixelShuffleCollapse COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-pixel-shuffle.mlir" --expect-ir "[[0], [1], [2, 3], [4, 5]]")
add_test(NAME HipPyTorch.LowerDecomposedPixelShuffle COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-pixel-shuffle-decomposed.mlir" --lower "hip.transpose")
add_test(NAME HipPyTorch.RejectPixelShuffleChannels COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-pixel-shuffle-invalid.mlir" --reject-lowering "failed to legalize operation 'torch.aten.pixel_shuffle'")
add_test(NAME HipPyTorch.RejectSplitDimExtent COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-split-dim-invalid.mlir" --reject-lowering "failed to legalize operation 'torch.prims.split_dim'")
add_test(NAME HipPyTorch.RejectPixelShuffleShape COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-pixel-shuffle-shape-invalid.mlir" --reject-lowering "failed to legalize operation 'torch.aten.pixel_shuffle'")
add_test(NAME HipPyTorch.RejectSplitDimShape COMMAND test-pytorch-target-dialects
  "${CMAKE_CURRENT_SOURCE_DIR}/torch-split-dim-shape-invalid.mlir" --reject-lowering "failed to legalize operation 'torch.prims.split_dim'")
set_tests_properties(HipPyTorch.LowerSplitDim
  HipPyTorch.LowerSplitDimGroups
  HipPyTorch.LowerPixelShuffle
  HipPyTorch.LowerPixelShuffleRank3
  HipPyTorch.LowerPixelShuffleRank4
  HipPyTorch.LowerPixelShuffleLeadingDims
  HipPyTorch.LowerPixelShuffleCollapse
  HipPyTorch.LowerDecomposedPixelShuffle
  HipPyTorch.RejectPixelShuffleChannels
  HipPyTorch.RejectSplitDimExtent
  HipPyTorch.RejectPixelShuffleShape
  HipPyTorch.RejectSplitDimShape
  PROPERTIES LABELS pytorch)
