/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/Dialect/Hip/Transforms/WinogradOpConfig.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/artifact_abi.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/Support/FormatVariadic.h>
#include <mlir/IR/BuiltinAttributes.h>

#include <string>

namespace mlir::hip {

void configureWinogradOp(WinogradConvOp op, int64_t eightWaveWork,
                         bool oddClass, llvm::raw_ostream *log,
                         llvm::StringSet<> &logged) {
  MLIRContext *ctx = op.getContext();
  Type i64 = IntegerType::get(ctx, 64);
  // [N, C, H, W] of the input, however it is stored.
  SmallVector<int64_t, 4> x = op.getConvInputShape();
  const int64_t k = cast<ShapedType>(op.getWeights().getType()).getDimSize(0);
  // A configuration already on the op (waves != 0) stays; the rest take
  // the rule's.
  WinogradConfig config;
  if (op.getWaves() != 0) {
    config.waves = op.getWaves();
    config.foldAtEnd = op.getFoldAtEnd();
    config.fullTransform = op.getFullTransform();
  } else {
    config = selectWinogradConfig(x[0], x[1], k, eightWaveWork);
  }
  // A residual conv runs a residual instance. The channels-last store and
  // load and the odd class have instances for the same configurations.
  const bool odd = x[2] % 2 != 0 || x[3] % 2 != 0;
  const bool oddInstance =
      oddClass && odd && !op.getResidual() &&
      WinogradConvOp::isLayoutClass(static_cast<bool>(op.getBias()), k);
  // Without one, use 4,1,0, which has a residual instance for any C. Only a
  // residual conv and the odd class get here: callers set a layout or view
  // form only when the op's own configuration has a residual instance.
  if ((op.getResidual() || op.getOutputNhwc() || op.getInputNhwc() ||
       op.getInputView() != "none" || oddInstance) &&
      !hasResidualClassInstance(config.waves, config.foldAtEnd,
                                config.fullTransform, x[1]))
    config = WinogradConfig{};
  if (oddInstance)
    op.setOddClassAttr(BoolAttr::get(ctx, true));
  op.setShapeClassAttr(BoolAttr::get(ctx, true));
  op.setWavesAttr(IntegerAttr::get(i64, config.waves));
  op.setFoldAtEndAttr(BoolAttr::get(ctx, config.foldAtEnd));
  op.setFullTransformAttr(BoolAttr::get(ctx, config.fullTransform));
  op.setInputGuardBytesAttr(
      IntegerAttr::get(i64, hipdnn::abi::kWinogradInputGuardBytes));
  if (!log)
    return;
  std::string line = llvm::formatv(
      "[winograd] config {0}x{1}x{2}x{3}->{4} {5} {6} {7:f2}: nw={8} "
      "fe={9} ft={10}",
      x[0], x[1], x[2], x[3], k, op.getBias() ? "true" : "false",
      op.getActivation(), op.getAlpha().convertToDouble(), config.waves,
      config.foldAtEnd ? 1 : 0, config.fullTransform ? 1 : 0);
  if (logged.insert(line).second)
    *log << line << "\n";
}

} // namespace mlir::hip
