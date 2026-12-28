/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GGML MUL_MAT with a packed model weight -> hip.matmul_packed, for the
// encodings a compiler backend lowers (ConvertGgmlToHipPass's
// `packed-encodings` option). See docs/design/packed-matmul-loom-backend.md.

#include "PackedMatmulConversion.h"
#include "GgmlToHipUtils.h"

#include "hip/Conversion/GgmlToHip/PackedMatmulAdmission.h"
#include "hip/Dialect/Hip/IR/BlockEncodings.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::hip {

int32_t ggmlPrecision(ggml::ComputePrecision precision) {
  switch (precision) {
  case ggml::ComputePrecision::Default:
    return kGgmlPrecUndefined;
  case ggml::ComputePrecision::F32:
    return kGgmlPrecF32;
  case ggml::ComputePrecision::BF16:
    return kGgmlPrecBF16;
  case ggml::ComputePrecision::F16:
    return kGgmlPrecF16;
  case ggml::ComputePrecision::Q8:
    return kGgmlPrecQ8;
  case ggml::ComputePrecision::Q4:
    return kGgmlPrecQ4;
  }
  return kGgmlPrecUndefined;
}

int32_t ggmlPrecision(ggml::SourcePrecision precision) {
  switch (precision) {
  case ggml::SourcePrecision::Default:
    return kGgmlPrecUndefined;
  case ggml::SourcePrecision::F32:
    return kGgmlPrecF32;
  case ggml::SourcePrecision::BF16:
    return kGgmlPrecBF16;
  case ggml::SourcePrecision::F16:
    return kGgmlPrecF16;
  case ggml::SourcePrecision::Q8:
    return kGgmlPrecQ8;
  case ggml::SourcePrecision::Q4:
    return kGgmlPrecQ4;
  }
  return kGgmlPrecUndefined;
}

std::optional<llvm::StringRef> mulMatRefusal(ggml::MulMatOp op,
                                             MulMatWeight weight) {
  return mulMatRefusal(weight, ggmlPrecision(op.getPrecision()),
                       ggmlPrecision(op.getSourcePrecision()), op.getHint());
}

std::optional<llvm::StringRef> mulMatRefusal(ggml::MulMatIdOp op,
                                             MulMatWeight weight) {
  return mulMatRefusal(weight, ggmlPrecision(op.getPrecision()),
                       ggmlPrecision(op.getSourcePrecision()), /*hint=*/0);
}

std::optional<MulMatProduct>
selectMulMatProduct(ggml::MulMatOp op, MulMatWeight weight, bool halfRows) {
  return selectMulMatProduct(weight, halfRows, ggmlPrecision(op.getPrecision()),
                             ggmlPrecision(op.getSourcePrecision()));
}

LogicalResult tryLowerPackedMatmul(ggml::MulMatOp op, PatternRewriter &rewriter,
                                   Value context,
                                   UnrealizedConversionCastOp source,
                                   const llvm::StringSet<> &encodings) {
  if (encodings.empty())
    return rewriter.notifyMatchFailure(op, "no compiler backend lowers "
                                           "packed matmuls");
  auto module = op->getParentOfType<ModuleOp>();
  auto entry = dyn_cast<func::FuncOp>(op->getParentOp());
  if (!entry || entry != module.lookupSymbol<func::FuncOp>("main_graph") ||
      entry.isPrivate() || !SymbolTable::symbolKnownUseEmpty(entry, module))
    return rewriter.notifyMatchFailure(op, "not in the public main_graph");
  auto bytes = dyn_cast<BlockArgument>(source.getInputs().front());
  if (!bytes || bytes.getOwner() != &entry.getBody().front())
    return rewriter.notifyMatchFailure(op, "the packed bytes are not an "
                                           "argument of main_graph");
  auto layout =
      source->getAttrOfType<ggml::LayoutAttr>("ggml.packed_source_layout");
  if (!layout || !layout.getStorage() ||
      source->getAttrOfType<StringAttr>("ggml.source_encoding") !=
          layout.getStorage())
    return rewriter.notifyMatchFailure(op, "no packed source layout for its "
                                           "encoding");
  if (ggml::getShapeExprConstant(layout.getOffset()) != 0)
    return rewriter.notifyMatchFailure(op, "the weight does not start at its "
                                           "argument's first byte");
  StringRef encoding = layout.getStorage().getValue();
  auto block = getBlockEncoding(encoding);
  auto inputType = cast<RankedTensorType>(op.getInput().getType());
  auto outType = cast<RankedTensorType>(op.getResult().getType());
  auto weightType = cast<RankedTensorType>(op.getWeight().getType());
  // The same checks the ggml backend admits the node with
  // (PackedMatmulAdmission.h). Tensor dimensions are GGML's extents reversed.
  PackedMatmulOperands operands;
  operands.encoding = encoding;
  operands.accumulation = ggmlPrecision(op.getPrecision());
  operands.activationPrecision = ggmlPrecision(op.getSourcePrecision());
  operands.hint = op.getHint();
  llvm::copy(llvm::reverse(weightType.getShape()), operands.weight.begin());
  llvm::copy(llvm::reverse(inputType.getShape()), operands.activations.begin());
  // GGML captures model weights as constants bound by the caller at run time.
  // A cache or an ordinary mutable input with the same byte layout stays
  // native.
  operands.weightIsModelConstant =
      entry.getArgAttr(bytes.getArgNumber(), "ggml.io_kind") ==
          rewriter.getStringAttr("runtime") &&
      entry.getArgAttr(bytes.getArgNumber(), "ggml.source_kind") ==
          rewriter.getStringAttr("constant");
  operands.weightRowsDense =
      block && ggml::deriveContiguity(
                   layout.getExtents(), layout.getStrides(),
                   ggml::BlockLayout{block->blockBytes, block->blockElements},
                   ggml::getScope(bytes)) == ggml::Contiguity::Dense;
  // MulMatToHip has already required F32 activations and result.
  operands.activationsDenseF32 =
      hasDenseInputEvidence(op.getInput()) && hasDenseOutputEvidence(op);
  if (std::optional<StringRef> reason = packedMatmulRefusal(
          operands, [&](StringRef e) { return encodings.contains(e); }))
    return rewriter.notifyMatchFailure(op, *reason);
  const int64_t k = operands.weight[0], n = operands.weight[1];
  const int64_t m = operands.activations[1];

  Location loc = op.getLoc();
  SmallVector<ReassociationIndices> groups{{0, 1, 2}, {3}};
  Value input =
      tensor::CollapseShapeOp::create(rewriter, loc, op.getInput(), groups);
  Value weights = tensor::CollapseShapeOp::create(rewriter, loc, bytes, groups);
  SmallVector<Value> dynamic;
  if (ShapedType::isDynamic(m))
    dynamic.push_back(tensor::DimOp::create(rewriter, loc, input, 0));
  Value output = tensor::EmptyOp::create(rewriter, loc, ArrayRef<int64_t>{m, n},
                                         outType.getElementType(), dynamic);
  // GGML's own backends round operands and reorder sums for quantized
  // matmuls (docs/design/packed-matmul-loom-backend.md, Numerics).
  auto product = PackedMatmulOp::create(
      rewriter, loc, context, input, weights, output, encoding, 1, k, n,
      block->blockElements,
      ArithmeticAttr::get(rewriter.getContext(),
                          Arithmetic::F16OperandsF32AccumulateReassoc));
  auto result = tensor::ExpandShapeOp::create(
      rewriter, loc, outType, product.getResultTensors().front(), groups);
  copyGgmlResultProvenanceAttrs(op, result);
  rewriter.replaceOp(op, result.getResult());
  return success();
}

} // namespace mlir::hip
