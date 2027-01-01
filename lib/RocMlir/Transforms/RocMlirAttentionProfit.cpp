/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/RocMlir/Transforms/RocMlirAttentionProfit.h"

#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <initializer_list>
#include <limits>

namespace mlir::hip {

namespace {

/// The product of `factors`, or the largest int64_t when it does not fit.
/// The element count of a tensor fits, but the bytes of its scores need not:
/// G = 1 and S = T = 2^31 are 2^64 bytes.
int64_t saturatingProduct(std::initializer_list<int64_t> factors) {
  int64_t product = 1;
  for (int64_t factor : factors)
    if (llvm::MulOverflow(product, factor, product))
      return std::numeric_limits<int64_t>::max();
  return product;
}

} // namespace

AttentionKernelProfit attentionKernelProfit(const AttentionDesc &desc,
                                            const AttentionTarget &target) {
  AttentionKernelProfit profit;
  const int64_t groups = saturatingProduct({desc.batch, desc.numHeads});
  profit.workgroups = saturatingProduct(
      {groups,
       static_cast<int64_t>(llvm::divideCeil(desc.seqQ, kAttentionQueryTile))});
  profit.scoreBytes =
      saturatingProduct({groups, desc.seqQ, desc.seqKV(), int64_t(4)});
  profit.headDim = std::max(desc.headDimQK, desc.headDimV);

  if (target.computeUnits > 0 && profit.workgroups < target.computeUnits) {
    profit.reason = "its " + std::to_string(profit.workgroups) +
                    " workgroups do not fill " +
                    std::to_string(target.computeUnits) + " compute units";
    return profit;
  }
  if (desc.elementType.isF32() && target.lastLevelCacheBytes > 0 &&
      profit.scoreBytes <= target.lastLevelCacheBytes) {
    profit.reason = "its f32 scores (" + std::to_string(profit.scoreBytes) +
                    " bytes) fit the last-level cache (" +
                    std::to_string(target.lastLevelCacheBytes) + " bytes)";
    return profit;
  }
  if (desc.elementType.isF32() && target.maxF32HeadDim > 0 &&
      profit.headDim > target.maxF32HeadDim &&
      profit.scoreBytes <= kMaxStoredScoreBytes) {
    profit.reason = "its f32 head (" + std::to_string(profit.headDim) +
                    ") is wider than " + std::to_string(target.maxF32HeadDim);
    return profit;
  }
  return profit;
}

AttentionKernelChoice chooseAttentionKernel(const AttentionDesc &desc,
                                            const AttentionTarget &target,
                                            bool force) {
  AttentionKernelChoice choice;
  choice.profit = attentionKernelProfit(desc, target);
  if (isa_and_nonnull<MultiHeadAttentionOp>(desc.source)) {
    choice.take = true;
    choice.reason = "supported";
    return choice;
  }
  if (force) {
    choice.take = true;
    choice.reason = "forced";
    return choice;
  }
  choice.take = choice.profit.pays();
  choice.reason = choice.take ? "pays" : choice.profit.reason;
  return choice;
}

} // namespace mlir::hip
