// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --assign-op-state-slots --convert-hip-to-llvm %s | FileCheck %s
//
// The trailing i32 on each wrap_multi_head_attention call is op_state_slot,
// threaded by --assign-op-state-slots. It selects this MHA instance's
// per-instance MhaState (hipBLASLt GEMM descriptor cache), replacing the
// former shared RuntimeState::mha_gemm_cache.

module {
  func.func @test_multi_head_attention_lowering(
      %ctx: !hip.context,
      %query: memref<1x128x4096xf16, 1>,
      %key: memref<1x128x4096xf16, 1>,
      %value: memref<1x128x4096xf16, 1>,
      %output: memref<1x128x4096xf16, 1>) {
    hip.multi_head_attention(%ctx)
        ins(%query, %key, %value :
            memref<1x128x4096xf16, 1>, memref<1x128x4096xf16, 1>,
            memref<1x128x4096xf16, 1>)
        outs(%output : memref<1x128x4096xf16, 1>)
        {num_heads = 32 : i64,
         mask_filter_value = -1.000000e+04 : f32,
         scale = 0.0883883461 : f32,
         unidirectional = 0 : i64}
    return
  }
}

// CHECK-LABEL: llvm.func @test_multi_head_attention_lowering
// CHECK: llvm.call @wrap_multi_head_attention
// CHECK-SAME: -> i32

// Verify signature:
// - 17 pointers: state, query, key, value, bias(NULL), key_padding_mask(NULL),
//                attention_bias(NULL), past_key(NULL), past_value(NULL),
//                past_sequence_length(NULL), cache_indirection(NULL),
//                row_ids(NULL), col_ids(NULL),
//                output, present_key(NULL), present_value(NULL), qk(NULL)
// - 4 attributes: num_heads=32, mask_filter_value=-10000.0, scale=0.0883883461,
//                 unidirectional=0
// - 22 shape params: batch_size=1, seq_len_q=128, seq_len_kv=128,
//                   query_hidden=4096, v_hidden=4096, head_size=0,
//                   query_rank=3, element_size_bytes=2, then the mask rank,
//                   mask dims 0-2 and bias_len (all 0 here: no mask, no bias),
//                   then key batch and hidden, value batch and sequence, and
//                   output dims 0-2 (1, 4096, 1, 128, 1, 128, 4096), then the
//                   row and col id lengths (0 here: no id mask)
// - 1 i32: op_state_slot (per-instance MhaState; threaded by
//          --assign-op-state-slots, replaces shared RuntimeState::mha_gemm_cache)

// =============================================================================
// Dynamic shape: batch_size, seq_len, hidden_dim are all dynamic.
// Shape values fed to the runtime must come from the MemRef descriptor
// (llvm.extractvalue %md[3, N]) rather than compile-time constants.
// =============================================================================
module {
  func.func @test_multi_head_attention_dynamic(
      %ctx: !hip.context,
      %query: memref<?x?x?xf16, 1>,
      %key: memref<?x?x?xf16, 1>,
      %value: memref<?x?x?xf16, 1>,
      %output: memref<?x?x?xf16, 1>) {
    hip.multi_head_attention(%ctx)
        ins(%query, %key, %value :
            memref<?x?x?xf16, 1>, memref<?x?x?xf16, 1>, memref<?x?x?xf16, 1>)
        outs(%output : memref<?x?x?xf16, 1>)
        {num_heads = 32 : i64,
         mask_filter_value = -1.000000e+04 : f32,
         scale = 0.0883883461 : f32,
         unidirectional = 0 : i64}
    return
  }
}

// CHECK-LABEL: llvm.func @test_multi_head_attention_dynamic
// CHECK: llvm.extractvalue {{.*}}[3, 0]
// CHECK: llvm.extractvalue {{.*}}[3, 1]
// CHECK: llvm.extractvalue {{.*}}[3, 2]
// CHECK: llvm.call @wrap_multi_head_attention
// CHECK-SAME: -> i32

// =============================================================================
// bias + 1-D key_padding_mask ([B] valid key lengths). The call carries twelve
// i64 args after the first eight shape values: the mask rank, mask dims 0-2
// (extents past the rank are 0), the bias length, the key batch and hidden,
// the value batch and sequence, and the output dims 0-2. The two id lengths
// follow them.
// =============================================================================
module {
  func.func @test_multi_head_attention_bias_padding_mask(
      %ctx: !hip.context,
      %query: memref<2x16x768xf16, 1>,
      %key: memref<2x16x768xf16, 1>,
      %value: memref<2x16x768xf16, 1>,
      %bias: memref<2304xf16, 1>,
      %mask: memref<2xi32, 1>,
      %output: memref<2x16x768xf16, 1>) {
    hip.multi_head_attention(%ctx)
        ins(%query, %key, %value, %bias, %mask :
            memref<2x16x768xf16, 1>, memref<2x16x768xf16, 1>,
            memref<2x16x768xf16, 1>, memref<2304xf16, 1>, memref<2xi32, 1>)
        outs(%output : memref<2x16x768xf16, 1>)
        {num_heads = 12 : i64,
         mask_filter_value = -3.40282347E+38 : f32,
         scale = 0.000000e+00 : f32,
         unidirectional = 0 : i64}
    return
  }
}

// CHECK-LABEL: llvm.func @test_multi_head_attention_bias_padding_mask
// CHECK: llvm.call @wrap_multi_head_attention
// CHECK-SAME: f32, f32, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32

// =============================================================================
// Id mask: the row/col id pointers follow cache_indirection and their lengths
// trail the shape info; the dynamic row length comes from the descriptor.
// =============================================================================
module {
  func.func @test_multi_head_attention_ids(
      %ctx: !hip.context,
      %query: memref<1x?x1152xf16, 1>,
      %key: memref<1x?x1152xf16, 1>,
      %value: memref<1x?x1152xf16, 1>,
      %row_ids: memref<?xi64, 1>,
      %col_ids: memref<1xi64, 1>,
      %output: memref<1x?x1152xf16, 1>) {
    hip.multi_head_attention(%ctx)
        ins(%query, %key, %value :
            memref<1x?x1152xf16, 1>, memref<1x?x1152xf16, 1>,
            memref<1x?x1152xf16, 1>)
        ids(%row_ids, %col_ids : memref<?xi64, 1>, memref<1xi64, 1>)
        outs(%output : memref<1x?x1152xf16, 1>)
        {num_heads = 16 : i64,
         mask_filter_value = -1.000000e+04 : f32,
         scale = 0.117851131 : f32,
         unidirectional = 0 : i64}
    return
  }
}

// CHECK-LABEL: llvm.func @test_multi_head_attention_ids
// CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK: %[[RIDG:.*]] = llvm.extractvalue %{{.*}}[1] : !llvm.struct<(ptr<1>, ptr<1>, i64, array<1 x i64>, array<1 x i64>)>
// CHECK: %[[RID:.*]] = llvm.addrspacecast %[[RIDG]]
// CHECK: %[[CIDG:.*]] = llvm.extractvalue %{{.*}}[1] : !llvm.struct<(ptr<1>, ptr<1>, i64, array<1 x i64>, array<1 x i64>)>
// CHECK: %[[CID:.*]] = llvm.addrspacecast %[[CIDG]]
// CHECK: %[[RLEN:.*]] = llvm.extractvalue %{{.*}}[3, 0] : !llvm.struct<(ptr<1>, ptr<1>, i64, array<1 x i64>, array<1 x i64>)>
// CHECK: %[[CLEN:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: llvm.call @wrap_multi_head_attention(
// CHECK-SAME: %[[NULL]], %[[NULL]], %[[NULL]], %[[NULL]], %[[NULL]], %[[NULL]], %[[NULL]], %[[RID]], %[[CID]], %{{[^,]*}}, %[[NULL]], %[[NULL]], %[[NULL]],
// CHECK-SAME: %[[RLEN]], %[[CLEN]]) :

// =============================================================================
// Heads-major Q, K and V [B, N, S, H]: the sequence lengths come from dim 2,
// every hidden size is dim 1 * dim 3, head_size is dim 3 and query_rank is 4.
// =============================================================================
module {
  func.func @test_multi_head_attention_heads_major(
      %ctx: !hip.context,
      %query: memref<1x2x64x16xf16, 1>,
      %key: memref<1x2x48x16xf16, 1>,
      %value: memref<1x2x48x16xf16, 1>,
      %output: memref<1x64x32xf16, 1>) {
    hip.multi_head_attention(%ctx)
        ins(%query, %key, %value :
            memref<1x2x64x16xf16, 1>, memref<1x2x48x16xf16, 1>,
            memref<1x2x48x16xf16, 1>)
        outs(%output : memref<1x64x32xf16, 1>)
        {num_heads = 2 : i64,
         mask_filter_value = -1.000000e+04 : f32,
         scale = 2.500000e-01 : f32,
         unidirectional = 0 : i64}
    return
  }
}

// CHECK-LABEL: llvm.func @test_multi_head_attention_heads_major
// CHECK: %[[SQ:.+]] = llvm.mlir.constant(64 : i64) : i64
// CHECK: %[[QH:.+]] = llvm.mul
// CHECK: %[[HEAD:.+]] = llvm.mlir.constant(16 : i64) : i64
// CHECK: %[[SKV:.+]] = llvm.mlir.constant(48 : i64) : i64
// CHECK: %[[KH:.+]] = llvm.mul
// CHECK: %[[VSEQ:.+]] = llvm.mlir.constant(48 : i64) : i64
// CHECK: %[[VH:.+]] = llvm.mul
// CHECK: %[[RANK:.+]] = llvm.mlir.constant(4 : i64) : i64
// CHECK: llvm.call @wrap_multi_head_attention(
// CHECK-SAME: %[[SQ]], %[[SKV]], %[[QH]], %[[VH]], %[[HEAD]], %[[RANK]],
// CHECK-SAME: %[[KH]], %{{[^,]*}}, %[[VSEQ]],
