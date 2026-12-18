/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The step from TOSA to rock for the attention op of TosaAttention.h. TOSA
// has no attention operator, and rocMLIR's own TOSA-to-rock conversion finds
// an attention by matching the pattern of its matmuls and softmax. A kernel
// from convert-hip-to-tosa states its attention in one tosa.custom op
// instead, and this step, which runs in front of rocMLIR's high-level
// pipeline, turns that op into the rock.attention it describes:
//
//   %r = tosa.custom %q, %k, %v, %bias, %mask, %last
//          operator_name("attention") domain_name("hip")
//          implementation_attrs("v1;scale=0.25;keys=rows;causal=1;factor=none;
//                                terms=1x4x8x8,2x4x8x8;last_valid_key=1")
// becomes
//   %b = rock.transform %bias by <broadcast to [1, 4, 8, 8]>, viewed [G, S, T]
//   %m = rock.transform %mask by <broadcast to [2, 4, 8, 8]>, viewed [G, S, T]
//   %r = rock.attention {
//          qk = %q * tr %k
//          lastValidKVIndex = (%last)
//          causal
//          qk = elementwise otherIns(%b, %m) {
//            ^bb0(%qk, %b, %m):              scale * qk + bias + mask,
//              ...                           computed in f32
//          }
//          softmax(qk) * %v
//        } {softmaxType = f32, ...}
//
// The op and its implementation_attrs are the whole input of the step: it
// reads no hip op and no description of one, only the codec of
// TosaAttention.h.

#ifndef HIP_COMPILER_ROCMLIR_TOSAATTENTIONTOROCK_H
#define HIP_COMPILER_ROCMLIR_TOSAATTENTIONTOROCK_H

#include "mlir/Pass/Pass.h"

#include <memory>

namespace mlir {
namespace hip {

/// A function pass that replaces every attention tosa.custom op
/// (TosaAttention.h) with one rock.attention. An op whose attributes do not
/// decode, or whose inputs do not fit them, gets a diagnostic and fails the
/// pass. Pass argument: `tosa-attention-to-rock`.
std::unique_ptr<Pass> createTosaAttentionToRockPass();

/// Registers the pass by its argument, for hip-mlir-opt and a textual
/// pipeline.
void registerTosaAttentionToRockPass();

} // namespace hip
} // namespace mlir

#endif // HIP_COMPILER_ROCMLIR_TOSAATTENTIONTOROCK_H
