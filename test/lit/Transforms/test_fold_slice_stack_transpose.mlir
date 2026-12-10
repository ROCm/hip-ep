// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-fold-slice-stack-transpose --canonicalize | FileCheck %s --check-prefix=FOLD
// RUN: hip-mlir-opt %s --hip-fold-slice-stack-transpose | FileCheck %s --check-prefix=KEEP

// What this file tests
// --------------------
// hip-fold-slice-stack-transpose: a hip.transpose of an insert_slice stack of
// unit-expanded chunks of one source becomes one hip.transpose of the source,
// with the chunk axis split into {count, chunk} and the permutation composed.
// See lib/Dialect/Hip/Transforms/FoldSliceStackTranspose.cpp.

module {
  // --------------------------------------------------------------------------
  // Positive: two chunks of 3 channels taken from a 6-channel source, stacked
  // at dim 2. The stacked tensor is [1,3,2,4,5]. Permutation [0,3,4,2,1] gives
  // [1,4,5,2,3]. Splitting the channel axis into {2,3} and composing the
  // permutation gives [0,3,4,1,2] on [1,2,3,4,5]. The slices, expansions and
  // inserts are dead afterwards.
  // --------------------------------------------------------------------------
  // FOLD-LABEL: func.func @fold_channel_stack
  // FOLD-NOT:     tensor.insert_slice
  // FOLD-NOT:     tensor.extract_slice
  // FOLD:         %[[X:.*]] = tensor.expand_shape %arg1 {{\[\[0\], \[1, 2\], \[3\], \[4\]\]}} output_shape [1, 2, 3, 4, 5] : tensor<1x6x4x5xf32> into tensor<1x2x3x4x5xf32>
  // FOLD:         hip.transpose(%arg0) ins(%[[X]] : tensor<1x2x3x4x5xf32>)
  // FOLD-SAME:    {perm = [0, 3, 4, 1, 2]}
  // FOLD-NOT:     hip.transpose
  // FOLD:         return
  func.func @fold_channel_stack(%ctx: !hip.context,
                                %y: tensor<1x6x4x5xf32>)
      -> tensor<1x4x5x2x3xf32> {
    %p0 = tensor.extract_slice %y[0, 0, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %p1 = tensor.extract_slice %y[0, 3, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %stack = tensor.empty() : tensor<1x3x2x4x5xf32>
    %s0 = tensor.insert_slice %e0 into %stack[0, 0, 0, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %out = tensor.empty() : tensor<1x4x5x2x3xf32>
    %t = hip.transpose(%ctx) ins(%s1 : tensor<1x3x2x4x5xf32>)
                             outs(%out : tensor<1x4x5x2x3xf32>)
                             {perm = [0, 3, 4, 2, 1]} : tensor<1x4x5x2x3xf32>
    return %t : tensor<1x4x5x2x3xf32>
  }

  // --------------------------------------------------------------------------
  // Negative: the two pieces come from different tensors. The stack is not a
  // view of one source, so the pattern must not fire.
  // --------------------------------------------------------------------------
  // KEEP-LABEL: func.func @keep_two_sources
  // KEEP:         tensor.insert_slice
  // KEEP:         hip.transpose
  func.func @keep_two_sources(%ctx: !hip.context,
                              %y: tensor<1x6x4x5xf32>,
                              %z: tensor<1x6x4x5xf32>)
      -> tensor<1x4x5x2x3xf32> {
    %p0 = tensor.extract_slice %y[0, 0, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %p1 = tensor.extract_slice %z[0, 3, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %stack = tensor.empty() : tensor<1x3x2x4x5xf32>
    %s0 = tensor.insert_slice %e0 into %stack[0, 0, 0, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %out = tensor.empty() : tensor<1x4x5x2x3xf32>
    %t = hip.transpose(%ctx) ins(%s1 : tensor<1x3x2x4x5xf32>)
                             outs(%out : tensor<1x4x5x2x3xf32>)
                             {perm = [0, 3, 4, 2, 1]} : tensor<1x4x5x2x3xf32>
    return %t : tensor<1x4x5x2x3xf32>
  }

  // --------------------------------------------------------------------------
  // Positive: the context is produced by a call between the stack's inserts and
  // the transpose. The folded transpose must come after that call, so the
  // replacement is placed at the consumer rather than at the stack.
  // --------------------------------------------------------------------------
  // FOLD-LABEL: func.func @fold_ctx_defined_after_stack
  // FOLD:         %[[C:.*]] = call @make_ctx
  // FOLD:         tensor.expand_shape
  // FOLD:         hip.transpose(%[[C]])
  func.func private @make_ctx() -> !hip.context
  func.func @fold_ctx_defined_after_stack(%y: tensor<1x6x4x5xf32>)
      -> tensor<1x4x5x2x3xf32> {
    %p0 = tensor.extract_slice %y[0, 0, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %p1 = tensor.extract_slice %y[0, 3, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %stack = tensor.empty() : tensor<1x3x2x4x5xf32>
    %s0 = tensor.insert_slice %e0 into %stack[0, 0, 0, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %ctx = func.call @make_ctx() : () -> !hip.context
    %out = tensor.empty() : tensor<1x4x5x2x3xf32>
    %t = hip.transpose(%ctx) ins(%s1 : tensor<1x3x2x4x5xf32>)
                             outs(%out : tensor<1x4x5x2x3xf32>)
                             {perm = [0, 3, 4, 2, 1]} : tensor<1x4x5x2x3xf32>
    return %t : tensor<1x4x5x2x3xf32>
  }

  // --------------------------------------------------------------------------
  // Negative: the stack is only the destination (outs) of the transpose. Its
  // input is another value, so the stack is not something the transpose reads
  // and the pattern must not fire.
  // --------------------------------------------------------------------------
  // KEEP-LABEL: func.func @keep_stack_as_destination
  // KEEP:         tensor.insert_slice
  // KEEP:         hip.transpose({{.*}}) ins(%arg2
  func.func @keep_stack_as_destination(%ctx: !hip.context,
                                       %y: tensor<1x6x4x5xf32>,
                                       %other: tensor<1x2x3x4x5xf32>)
      -> tensor<1x3x2x4x5xf32> {
    %p0 = tensor.extract_slice %y[0, 0, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %p1 = tensor.extract_slice %y[0, 3, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %stack = tensor.empty() : tensor<1x3x2x4x5xf32>
    %s0 = tensor.insert_slice %e0 into %stack[0, 0, 0, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %t = hip.transpose(%ctx) ins(%other : tensor<1x2x3x4x5xf32>)
                             outs(%s1 : tensor<1x3x2x4x5xf32>)
                             {perm = [0, 2, 1, 3, 4]} : tensor<1x3x2x4x5xf32>
    return %t : tensor<1x3x2x4x5xf32>
  }

  // --------------------------------------------------------------------------
  // Negative: piece 0 reads the second chunk and piece 1 reads the first. The
  // slices do not tile the source in piece order, so the stack is not a view.
  // --------------------------------------------------------------------------
  // KEEP-LABEL: func.func @keep_reordered_chunks
  // KEEP:         tensor.insert_slice
  // KEEP:         hip.transpose
  func.func @keep_reordered_chunks(%ctx: !hip.context,
                                   %y: tensor<1x6x4x5xf32>)
      -> tensor<1x4x5x2x3xf32> {
    %p0 = tensor.extract_slice %y[0, 3, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %p1 = tensor.extract_slice %y[0, 0, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %stack = tensor.empty() : tensor<1x3x2x4x5xf32>
    %s0 = tensor.insert_slice %e0 into %stack[0, 0, 0, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %out = tensor.empty() : tensor<1x4x5x2x3xf32>
    %t = hip.transpose(%ctx) ins(%s1 : tensor<1x3x2x4x5xf32>)
                             outs(%out : tensor<1x4x5x2x3xf32>)
                             {perm = [0, 3, 4, 2, 1]} : tensor<1x4x5x2x3xf32>
    return %t : tensor<1x4x5x2x3xf32>
  }

  // --------------------------------------------------------------------------
  // Positive: no transpose reads the stack. It is returned directly, so the
  // rewrite places the new transpose at the return, using the function's
  // context argument. The permutation is the split permutation alone.
  // --------------------------------------------------------------------------
  // FOLD-LABEL: func.func @fold_stack_returned
  // FOLD-NOT:     tensor.insert_slice
  // FOLD:         %[[X:.*]] = tensor.expand_shape %arg1 {{\[\[0\], \[1, 2\], \[3\], \[4\]\]}} output_shape [1, 2, 3, 4, 5] : tensor<1x6x4x5xf32> into tensor<1x2x3x4x5xf32>
  // FOLD:         %[[T:.*]] = hip.transpose(%arg0) ins(%[[X]] : tensor<1x2x3x4x5xf32>)
  // FOLD-SAME:    {perm = [0, 2, 1, 3, 4]}
  // FOLD:         return %[[T]] : tensor<1x3x2x4x5xf32>
  func.func @fold_stack_returned(%ctx: !hip.context,
                                 %y: tensor<1x6x4x5xf32>)
      -> tensor<1x3x2x4x5xf32> {
    %p0 = tensor.extract_slice %y[0, 0, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %p1 = tensor.extract_slice %y[0, 3, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %stack = tensor.empty() : tensor<1x3x2x4x5xf32>
    %s0 = tensor.insert_slice %e0 into %stack[0, 0, 0, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    return %s1 : tensor<1x3x2x4x5xf32>
  }

  // --------------------------------------------------------------------------
  // Negative: the stack has two users (a transpose and the return). Rewriting
  // would have to keep the insert chain for the second user, so the pattern
  // requires a single use and leaves the stack alone.
  // --------------------------------------------------------------------------
  // KEEP-LABEL: func.func @keep_stack_with_two_users
  // KEEP:         tensor.insert_slice
  // KEEP:         hip.transpose
  // KEEP:         return
  func.func @keep_stack_with_two_users(%ctx: !hip.context,
                                       %y: tensor<1x6x4x5xf32>)
      -> (tensor<1x4x5x2x3xf32>, tensor<1x3x2x4x5xf32>) {
    %p0 = tensor.extract_slice %y[0, 0, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %p1 = tensor.extract_slice %y[0, 3, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %stack = tensor.empty() : tensor<1x3x2x4x5xf32>
    %s0 = tensor.insert_slice %e0 into %stack[0, 0, 0, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %out = tensor.empty() : tensor<1x4x5x2x3xf32>
    %t = hip.transpose(%ctx) ins(%s1 : tensor<1x3x2x4x5xf32>)
                             outs(%out : tensor<1x4x5x2x3xf32>)
                             {perm = [0, 3, 4, 2, 1]} : tensor<1x4x5x2x3xf32>
    return %t, %s1 : tensor<1x4x5x2x3xf32>, tensor<1x3x2x4x5xf32>
  }

  // --------------------------------------------------------------------------
  // Negative: the stack has rank 9. The transpose runtime accepts rank 8 at
  // most, and its generated call discards the status, so an out-of-range
  // transpose would leave its output unwritten. The insert chain is kept.
  // --------------------------------------------------------------------------
  // KEEP-LABEL: func.func @keep_rank9_returned_stack
  // KEEP:         tensor.insert_slice
  // KEEP-NOT:     hip.transpose
  func.func @keep_rank9_returned_stack(%ctx: !hip.context,
                                       %y: tensor<1x6x2x2x2x2x2x2xf32>)
      -> tensor<1x3x2x2x2x2x2x2x2xf32> {
    %p0 = tensor.extract_slice %y[0, 0, 0, 0, 0, 0, 0, 0] [1, 3, 2, 2, 2, 2, 2, 2] [1, 1, 1, 1, 1, 1, 1, 1]
        : tensor<1x6x2x2x2x2x2x2xf32> to tensor<1x3x2x2x2x2x2x2xf32>
    %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4], [5], [6], [7], [8]] output_shape [1, 3, 1, 2, 2, 2, 2, 2, 2]
        : tensor<1x3x2x2x2x2x2x2xf32> into tensor<1x3x1x2x2x2x2x2x2xf32>
    %p1 = tensor.extract_slice %y[0, 3, 0, 0, 0, 0, 0, 0] [1, 3, 2, 2, 2, 2, 2, 2] [1, 1, 1, 1, 1, 1, 1, 1]
        : tensor<1x6x2x2x2x2x2x2xf32> to tensor<1x3x2x2x2x2x2x2xf32>
    %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4], [5], [6], [7], [8]] output_shape [1, 3, 1, 2, 2, 2, 2, 2, 2]
        : tensor<1x3x2x2x2x2x2x2xf32> into tensor<1x3x1x2x2x2x2x2x2xf32>
    %stack = tensor.empty() : tensor<1x3x2x2x2x2x2x2x2xf32>
    %s0 = tensor.insert_slice %e0 into %stack[0, 0, 0, 0, 0, 0, 0, 0, 0] [1, 3, 1, 2, 2, 2, 2, 2, 2] [1, 1, 1, 1, 1, 1, 1, 1, 1]
        : tensor<1x3x1x2x2x2x2x2x2xf32> into tensor<1x3x2x2x2x2x2x2x2xf32>
    %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0, 0, 0, 0, 0] [1, 3, 1, 2, 2, 2, 2, 2, 2] [1, 1, 1, 1, 1, 1, 1, 1, 1]
        : tensor<1x3x1x2x2x2x2x2x2xf32> into tensor<1x3x2x2x2x2x2x2x2xf32>
    return %s1 : tensor<1x3x2x2x2x2x2x2x2xf32>
  }

  // --------------------------------------------------------------------------
  // Negative: the elements are i1. The transpose runtime has copy kernels only
  // for 8, 16, 32 and 64-bit elements, and an i1 transpose fails lowering, so
  // the insert chain is kept.
  // --------------------------------------------------------------------------
  // KEEP-LABEL: func.func @keep_i1_returned_stack
  // KEEP:         tensor.insert_slice
  // KEEP-NOT:     hip.transpose
  func.func @keep_i1_returned_stack(%ctx: !hip.context,
                                    %y: tensor<1x6x4x5xi1>)
      -> tensor<1x3x2x4x5xi1> {
    %p0 = tensor.extract_slice %y[0, 0, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xi1> to tensor<1x3x4x5xi1>
    %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xi1> into tensor<1x3x1x4x5xi1>
    %p1 = tensor.extract_slice %y[0, 3, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xi1> to tensor<1x3x4x5xi1>
    %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xi1> into tensor<1x3x1x4x5xi1>
    %stack = tensor.empty() : tensor<1x3x2x4x5xi1>
    %s0 = tensor.insert_slice %e0 into %stack[0, 0, 0, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xi1> into tensor<1x3x2x4x5xi1>
    %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xi1> into tensor<1x3x2x4x5xi1>
    return %s1 : tensor<1x3x2x4x5xi1>
  }

  // --------------------------------------------------------------------------
  // Negative: the stack is built once, outside an scf.for, and its only user is
  // inside the loop body. Replacing the stack at that user would run the
  // transpose on every iteration, so the insert chain is kept.
  // --------------------------------------------------------------------------
  func.func private @consume_stack(tensor<1x3x2x4x5xf32>)
  // KEEP-LABEL: func.func @keep_stack_used_in_loop
  // KEEP:         tensor.insert_slice
  // KEEP:         scf.for
  // KEEP-NOT:     hip.transpose
  func.func @keep_stack_used_in_loop(%ctx: !hip.context,
                                     %y: tensor<1x6x4x5xf32>) {
    %p0 = tensor.extract_slice %y[0, 0, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %p1 = tensor.extract_slice %y[0, 3, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
        : tensor<1x6x4x5xf32> to tensor<1x3x4x5xf32>
    %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4]] output_shape [1, 3, 1, 4, 5]
        : tensor<1x3x4x5xf32> into tensor<1x3x1x4x5xf32>
    %stack = tensor.empty() : tensor<1x3x2x4x5xf32>
    %s0 = tensor.insert_slice %e0 into %stack[0, 0, 0, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0] [1, 3, 1, 4, 5] [1, 1, 1, 1, 1]
        : tensor<1x3x1x4x5xf32> into tensor<1x3x2x4x5xf32>
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    scf.for %i = %c0 to %c4 step %c1 {
      func.call @consume_stack(%s1) : (tensor<1x3x2x4x5xf32>) -> ()
    }
    return
  }
}
