/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/Transforms/RocMlirAttentionProfit.h"

#include "llvm/Support/MathExtras.h"

namespace mlir::hip {

AttentionKernelProfit attentionKernelProfit(const AttentionDesc &desc,
                                            const AttentionTarget &target) {
  AttentionKernelProfit profit;
  const int64_t groups = desc.batch * desc.numHeads;
  profit.workgroups = groups * llvm::divideCeil(desc.seqQ, kAttentionQueryTile);
  profit.scoreBytes = groups * desc.seqQ * desc.seqKV() * 4;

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
