/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Whether a rocMLIR attention kernel pays for a described attention on a
// target. This is not the support rule: describeRockAttention
// (HipToTosaLegality.h) says which attentions a kernel can compute, and this
// file says for which of those the kernel is the faster of two alternatives
// that both work. Only an attention in pieces (hip.rocmlir_attention) has
// two: its ops run as they are without the kernel. Every
// hip.multi_head_attention the support rule accepts is taken.
//
// The measurements behind the rule, and what in it is measured and what is
// extrapolated, are in docs/design/rocmlir-fusion.md ("When an attention
// kernel pays").

#ifndef HIP_DIALECT_TRANSFORMS_ROCMLIRATTENTIONPROFIT_H
#define HIP_DIALECT_TRANSFORMS_ROCMLIRATTENTIONPROFIT_H

#include "hip/Dialect/Hip/IR/AttentionDesc.h"

#include <cstdint>
#include <string>

namespace mlir::hip {

/// The facts of the target that the rule reads. 0 means "not known" (no
/// device answers, or the compile is for another chip than the device). A
/// condition whose fact is not known does not decline a kernel: the rule
/// declines only on evidence that the alternative is faster on this target.
struct AttentionTarget {
  /// The compute units of the device (rock.num_cu).
  int64_t computeUnits = 0;
  /// The bytes of the last-level cache of the GPU.
  int64_t lastLevelCacheBytes = 0;
  /// The widest head for which an f32 kernel is the faster alternative on the
  /// arch. Also 0 where f32 has matrix instructions: not measured there.
  int64_t maxF32HeadDim = 0;
};

/// The queries one workgroup of an attention kernel computes. A kernel runs
/// one workgroup for each tile of queries of each group (batch entry and
/// head), and each workgroup walks every key.
inline constexpr int64_t kAttentionQueryTile = 32;

/// The largest f32 scores, in bytes, that a wide head stores instead of taking
/// the kernel. The alternative holds them twice, before and after the
/// softmax, so this bounds its extra memory at 2 GiB. It is also the largest
/// size measured.
inline constexpr int64_t kMaxStoredScoreBytes = int64_t(1) << 30;

/// The quantities the rule compares with the target, and its answer.
struct AttentionKernelProfit {
  /// G * ceil(S / kAttentionQueryTile), G = batch entries times heads.
  int64_t workgroups = 0;
  /// The bytes of the scores [G, S, T] in f32, which the kernel never
  /// stores and the alternative does: G * S * T * 4, or the largest int64_t
  /// when that does not fit.
  int64_t scoreBytes = 0;
  /// The wider of the head dimensions of Q and K, and of V.
  int64_t headDim = 0;
  /// Why the kernel does not pay, in one line; empty when it pays.
  std::string reason;

  bool pays() const { return reason.empty(); }
};

/// The profitability rule. `desc` has static sizes (every attention the
/// support rule accepts has). The kernel pays when all hold:
///
///   1. Its workgroups fill the device, one for each compute unit at least:
///        workgroups >= computeUnits.
///      With fewer, compute units idle while each workgroup walks all T
///      keys, and the alternative (two products that tile over S and T, and
///      a softmax) uses the whole device.
///   2. The element type is f16 or bf16, or the f32 scores do not fit the
///      last-level cache: scoreBytes > lastLevelCacheBytes. What the kernel
///      saves is the memory traffic of the scores; f32 scores that stay in
///      the cache cost the alternative little, and its f32 products are the
///      faster ones.
///   3. The element type is f16 or bf16, or the head is narrow:
///        headDim <= maxF32HeadDim,
///      or the scores are too large to store (kMaxStoredScoreBytes). Both
///      alternatives multiply G * S * T * headDim elements twice; the kernel
///      does it with a query tile of 32, the products with larger tiles that
///      load each element fewer times. That loss grows with the head, and the
///      scores the kernel saves do not.
AttentionKernelProfit attentionKernelProfit(const AttentionDesc &desc,
                                            const AttentionTarget &target);

/// The choice for one attention that a rocMLIR kernel can take.
struct AttentionKernelChoice {
  bool take = false;
  /// One line: why the kernel is taken or declined.
  std::string reason;
  AttentionKernelProfit profit;
};

/// Whether the described attention, which the support rule accepts, becomes
/// a rocMLIR kernel:
///
///   - A hip.multi_head_attention is taken (reason "supported"). Which forms
///     the HIP runtime kernel runs plays no part in the choice.
///   - An attention in pieces is taken when `force` is set or the kernel
///     pays. A declined one runs as its ops (two products and a softmax), as
///     without attention kernels.
///
/// `profit` holds the answer of attentionKernelProfit in every case, for the
/// fusion report.
AttentionKernelChoice chooseAttentionKernel(const AttentionDesc &desc,
                                            const AttentionTarget &target,
                                            bool force);

} // namespace mlir::hip

#endif // HIP_DIALECT_TRANSFORMS_ROCMLIRATTENTIONPROFIT_H
