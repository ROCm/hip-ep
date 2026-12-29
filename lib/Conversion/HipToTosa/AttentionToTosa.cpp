/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip.multi_head_attention and hip.rocmlir_attention inside a rocMLIR kernel
// become TOSA views and pointwise ops around one tosa.custom attention op
// (TosaAttention.h). Both are read into an AttentionDesc and converted from
// it.
//
// The custom op holds what one attention kernel computes on groups of
// G = B * N: the two products, the score arithmetic and the softmax.
// Everything that only prepares its inputs or shapes its result is ordinary
// TOSA around it:
//
//   %q = views of query (+ projection bias)             -> [G, S, H]
//   %k = views of key (+ projection bias)               -> [G, T, H]
//   %v = views of value (+ projection bias)             -> [G, T, Hv]
//   %m = select(keep, 0, mask_filter_value)             the mask as a term
//   %f = the byte flags of a hip.where                  a term with a fill
//   %l = max(lengths, 1) - 1, once per head             -> [G] i32
//   %r = tosa.custom %q, %k, %v, %bias, %f, %m, %l
//          operator_name("attention") domain_name("hip")
//          implementation_attrs("v1;scale=...;...")     -> [G, S, Hv]
//   %o = views of %r                                    -> [B, S, N * Hv]
//
// The dimension names are those of AttentionDesc.h.

#include "AttentionToTosa.h"

#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"
#include "hip/Conversion/HipToTosa/TosaAttention.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#include <cmath>

namespace mlir::hip {

std::optional<std::string>
rockAttentionUnsupportedReason(const AttentionDesc &desc) {
  for (Value operand : desc.source->getOperands()) {
    auto type = dyn_cast<ShapedType>(operand.getType());
    if (!type)
      continue;
    // The kernel body is tensor IR: the operation is outlined before
    // bufferization.
    if (!isa<RankedTensorType>(type))
      return "an operand is not a ranked tensor";
    if (!type.hasStaticShape())
      return "an operand has a dynamic shape";
    if (type.getNumElements() == 0)
      return "an operand is empty";
  }
  if (desc.wantsPresent)
    return "present_key and present_value are not produced";
  if (desc.wantsQK)
    return "the qk result is not produced";
  if (desc.pastKey)
    return "a key/value cache (past_key, past_value) is not supported";
  if (desc.cacheIndirection)
    return "cache_indirection is not supported";
  if (desc.rowIds)
    return "an id mask (row_ids, col_ids) is not supported";
  if (!std::isfinite(desc.scale))
    return "the scale is not finite";
  if (desc.keyPadding == AttentionDesc::KeyPadding::LengthsAndOffsets)
    return "a key_padding_mask of lengths and offsets is not supported";
  if (desc.keyPaddingMask) {
    // Lengths are arithmetic in i32. Flags are only compared with 0, which a
    // byte mask allows as well.
    Type maskType =
        cast<ShapedType>(desc.keyPaddingMask.getType()).getElementType();
    bool flags = desc.keyPadding == AttentionDesc::KeyPadding::PerKey ||
                 desc.keyPadding == AttentionDesc::KeyPadding::PerQueryKey;
    if (!maskType.isSignlessInteger(32) && !(flags && maskType.isInteger(8)))
      return "key_padding_mask must be a signless i32, or flags in bytes";
  }
  if (desc.masksFuture() && desc.seqQ != desc.seqKV())
    return "a unidirectional mask needs as many queries as keys";
  return std::nullopt;
}

FailureOr<AttentionDesc> describeRockAttention(Operation *op,
                                               std::string *reason) {
  FailureOr<AttentionDesc> desc = failure();
  if (auto attention = dyn_cast<MultiHeadAttentionOp>(op)) {
    desc = describeAttention(attention, reason);
  } else if (auto region = dyn_cast<RocMlirAttentionOp>(op)) {
    desc = describeAttention(region, reason);
  } else if (reason) {
    *reason = "not an attention operation";
  }
  if (failed(desc))
    return failure();
  if (std::optional<std::string> unsupported =
          rockAttentionUnsupportedReason(*desc)) {
    if (reason)
      *reason = std::move(*unsupported);
    return failure();
  }
  return desc;
}

namespace {

using Packing = AttentionDesc::Packing;
using Layout = AttentionDesc::Layout;
using ScoreInput = AttentionDesc::ScoreInput;
using KeyPadding = AttentionDesc::KeyPadding;
using ScoreShape = TosaAttentionAttrs::ScoreShape;

/// The largest magnitude of a finite mask value in the kernel, 2^127.
///
/// The kernel multiplies each score by log2(e) before it subtracts the row
/// maximum, so a score beyond FLT_MAX / log2(e) becomes infinite there and a
/// row that holds only such scores is no longer a softmax of equal scores. A
/// finite mask value beyond the limit is therefore given to the kernel as the
/// limit, with its sign. The result is the one of the operation for every
/// row whose scores without the mask are below 2^102 in magnitude: f32
/// absorbs such a score in the mask value and in the limit alike (both are
/// in the top binade, whose spacing is 2^104 above and 2^103 below 2^127),
/// so the masked scores of a row are equal with both, and they are more than
/// 2^126 away from every score without a mask, which is a weight of zero
/// with both.
constexpr float kMaskLimit = 0x1p127f;

/// A mask value as the kernel reads it: `value`, or the limit with its sign
/// for a finite value beyond the limit.
float kernelMaskValue(float value) {
  if (std::isfinite(value) && std::fabs(value) > kMaskLimit)
    return std::copysign(kMaskLimit, value);
  return value;
}

/// `maskFilterValue` as the kernel adds it.
float kernelFilterValue(const AttentionDesc &desc) {
  return kernelMaskValue(desc.maskFilterValue);
}

// Masks and rows without a key.
//
// The kernel masks by dropping a key: the causal mask drops the keys behind
// the query and skips their tiles, and the index of the last valid key ends
// the loop over the keys. The operation masks by arithmetic: it writes the
// lowest float in place of the mask value of a key behind the query, and it
// adds `maskFilterValue` to the score of a padded key. The two are the same
// attention in every row that keeps a key, that is, a key the query sees
// whose score stays above the masked ones. Real inputs have such a key in
// every row they read: under a causal mask the key of the query's own
// position.
//
// They differ in a row whose every visible key is masked, by a key padding
// mask or by a score term (attention_bias) that holds -inf or the lowest
// float for all of them. The arithmetic of the operation then gives the
// weight of the row to keys that the masks exclude: with a causal mask to
// the keys behind the query, whose lowest float is no longer below the rest.
// The kernel gives such a row no key behind the query: it is zeros when
// every visible key holds -inf, and the softmax of the visible keys
// otherwise. That row has no meaning in either result, and matching the
// arithmetic would cost every causal attention with a mask or a score term
// the causal mask of the kernel. The unidirectional attribute is therefore
// always the causal mask of the kernel, and the difference is documented
// (docs/design/rocmlir-fusion.md, "Rows without a visible key").

/// Whether the key lengths go to the kernel as the index of the last valid
/// key, which bounds its loop over the keys. The kernel drops a key behind
/// the length; the operation adds `maskFilterValue` to its score. With a
/// filter value that masks (isMaskingFill: at most -10000, the default) the
/// two are the same attention in every row that keeps a key whose score is
/// within the filter value of the dropped ones, which is every row of a
/// model that masks with it. A smaller filter value is arithmetic on the
/// scores and stays a term.
///
/// Known difference: a batch entry without a valid key (length <= 0). The
/// operation adds the filter value to every score of the row, which is the
/// softmax of the unmasked scores, or NaN with -inf. The kernel gets the
/// index 0 for such an entry (lastValidKeys) and attends to the first key.
bool lengthsAreNative(const AttentionDesc &desc) {
  return desc.keyPadding == KeyPadding::Lengths &&
         isMaskingFill(llvm::APFloat(desc.maskFilterValue));
}

/// Whether the key padding mask is a term of the scores.
bool maskIsTerm(const AttentionDesc &desc) {
  return desc.keyPadding != KeyPadding::None && !lengthsAreNative(desc);
}

/// Emits the TOSA ops and the attention op of one described operation.
class AttentionEmitter {
public:
  AttentionEmitter(ImplicitLocOpBuilder &builder, const AttentionDesc &desc)
      : b(builder), desc(desc), batch(desc.batch), heads(desc.numHeads),
        groups(desc.batch * desc.numHeads), seqQ(desc.seqQ),
        seqKV(desc.seqKV()), headQK(desc.headDimQK), headV(desc.headDimV) {}

  /// The output: [B, S, N * Hv], or the heads-major result of the operation.
  Value emit();

private:
  enum class Part { Query = 0, Key = 1, Value = 2 };

  Value splat(RankedTensorType type, Attribute value) {
    return tosa::ConstOp::create(b, type, DenseElementsAttr::get(type, value));
  }

  Value shapeOperand(ArrayRef<int64_t> extents) {
    return tosa::ConstShapeOp::create(
        b, tosa::shapeType::get(b.getContext(), extents.size()),
        b.getIndexTensorAttr(extents));
  }

  static RankedTensorType typeOf(Value value) {
    return cast<RankedTensorType>(value.getType());
  }

  Value reshape(Value input, ArrayRef<int64_t> shape) {
    RankedTensorType type = typeOf(input);
    if (type.getShape() == shape)
      return input;
    return tosa::ReshapeOp::create(b, type.clone(shape), input,
                                   shapeOperand(shape));
  }

  Value slice(Value input, ArrayRef<int64_t> start, ArrayRef<int64_t> size) {
    return tosa::SliceOp::create(b, typeOf(input).clone(size), input,
                                 shapeOperand(start), shapeOperand(size));
  }

  /// [B, X, N, h] <-> [B, N, X, h].
  Value swapSequenceAndHeads(Value input) {
    ArrayRef<int64_t> shape = typeOf(input).getShape();
    return tosa::TransposeOp::create(
        b, typeOf(input).clone({shape[0], shape[2], shape[1], shape[3]}), input,
        b.getDenseI32ArrayAttr({0, 2, 1, 3}));
  }

  Value groupedHeads(Part part);
  ScoreShape addScoreInput(const ScoreInput &input);
  Value lastValidKeys();
  ScoreInput additiveMask();

  ImplicitLocOpBuilder &b;
  const AttentionDesc &desc;
  const int64_t batch;
  const int64_t heads;
  const int64_t groups;
  const int64_t seqQ;
  const int64_t seqKV;
  const int64_t headQK;
  const int64_t headV;
  /// The inputs of the attention op, in the order of TosaAttention.h.
  SmallVector<Value, 8> inputs;
};

/// Q, K or V as [G, X, h], after the projection bias.
Value AttentionEmitter::groupedHeads(Part part) {
  const bool isQuery = part == Part::Query;
  const int64_t seq = isQuery ? seqQ : seqKV;
  const int64_t head = part == Part::Value ? headV : headQK;

  Value source = desc.query;
  // The index of this part along dim 3 of a packed operand.
  std::optional<int64_t> packedAt;
  switch (desc.packing) {
  case Packing::PackedQKV:
    packedAt = static_cast<int64_t>(part);
    break;
  case Packing::PackedKV:
    if (!isQuery) {
      source = desc.key;
      packedAt = part == Part::Key ? 0 : 1;
    }
    break;
  case Packing::Separate:
    if (!isQuery)
      source = part == Part::Key ? desc.key : desc.value;
    break;
  }

  // An operand of Layout::BNSH arrives projected and split into heads: no
  // bias applies and the heads already sit next to the batch.
  if (desc.packing == Packing::Separate &&
      (isQuery ? desc.queryLayout : desc.kvLayout) == Layout::BNSH) {
    if (part == Part::Key && desc.keyColumns)
      return reshape(source, {groups, head, seq});
    return reshape(source, {groups, seq, head});
  }

  if (packedAt)
    source =
        slice(source, {0, 0, 0, *packedAt, 0}, {batch, seq, heads, 1, head});
  Value split = reshape(source, {batch, seq, heads, head});
  if (desc.projectionBias) {
    // bias = [Q part: N * H | K part: N * H | V part: N * Hv].
    const int64_t offset = static_cast<int64_t>(part) * heads * headQK;
    Value biasPart = slice(desc.projectionBias, {offset}, {heads * head});
    split = tosa::AddOp::create(b, split.getType(), split,
                                reshape(biasPart, {1, 1, heads, head}));
  }
  return reshape(swapSequenceAndHeads(split), {groups, seq, head});
}

/// Adds `input` to the inputs of the attention op and returns the shape the
/// op broadcasts it to. TOSA has no broadcast that is a view, so the
/// broadcast is left to the op: the input gets the rank of its view of the
/// scores here. An input that already has every element is given as the
/// scores themselves, [G, S, T].
ScoreShape AttentionEmitter::addScoreInput(const ScoreInput &input) {
  ScoreShape aligned(input.scoreShape.size() - typeOf(input.value).getRank(),
                     1);
  llvm::append_range(aligned, typeOf(input.value).getShape());
  if (aligned == input.scoreShape) {
    inputs.push_back(reshape(input.value, {groups, seqQ, seqKV}));
    return {groups, seqQ, seqKV};
  }
  inputs.push_back(reshape(input.value, aligned));
  return ScoreShape(input.scoreShape.begin(), input.scoreShape.end());
}

/// The inclusive index of the last valid key of each group, [G]: the length
/// of the batch entry minus one, once per head. The kernel compares the
/// index as an unsigned number, so a length of 0 or below would be an index
/// behind every key; such an entry gets the index 0. The length is raised to
/// 1 before the subtraction, which cannot wrap then: the lowest i32 minus one
/// would be the highest.
Value AttentionEmitter::lastValidKeys() {
  auto perEntry = RankedTensorType::get({batch, 1}, b.getI32Type());
  auto perHead = RankedTensorType::get({batch, heads}, b.getI32Type());
  Value length = tosa::MaximumOp::create(
      b, perEntry, reshape(desc.keyPaddingMask, {batch, 1}),
      splat(perEntry, b.getI32IntegerAttr(1)));
  Value last = tosa::AddOp::create(b, perHead, length,
                                   splat(perHead, b.getI32IntegerAttr(-1)));
  return reshape(last, {groups});
}

/// The key padding mask as an f32 term of the scores [B, N, S, T]: 0 for a
/// kept key, the filter value (kernelFilterValue) for a dropped one.
ScoreInput AttentionEmitter::additiveMask() {
  // Lengths become flags [B, 1, 1, T] here; flags come in the shape they
  // broadcast to the scores from.
  const bool lengths = desc.keyPadding == KeyPadding::Lengths;
  SmallVector<int64_t> shape = {batch, 1, 1, seqKV};
  if (!lengths)
    shape.assign(desc.keyPaddingShape.begin(), desc.keyPaddingShape.end());
  Value mask =
      lengths ? desc.keyPaddingMask : reshape(desc.keyPaddingMask, shape);
  Type maskElementType = typeOf(mask).getElementType();
  auto zeroType = RankedTensorType::get(shape, maskElementType);
  auto flagType = RankedTensorType::get(shape, b.getI1Type());
  auto addendType = RankedTensorType::get(shape, b.getF32Type());

  Value zeros = splat(addendType, b.getF32FloatAttr(0.0f));
  Value filter = splat(addendType, b.getF32FloatAttr(kernelFilterValue(desc)));
  Value addend;
  if (maskElementType.isInteger(8)) {
    // Byte flags: any set bit counts, so the test is "equal to 0", which
    // also reads a byte above 127 right.
    Value clear = tosa::EqualOp::create(
        b, flagType, mask,
        splat(zeroType, b.getIntegerAttr(maskElementType, 0)));
    addend = tosa::SelectOp::create(b, addendType, clear, filter, zeros);
  } else {
    Value keep;
    if (lengths) {
      // Key t is kept when t < length.
      auto keyType = RankedTensorType::get({1, 1, 1, seqKV}, b.getI32Type());
      SmallVector<int32_t> keys =
          llvm::to_vector(llvm::seq<int32_t>(0, static_cast<int32_t>(seqKV)));
      keep = tosa::GreaterOp::create(
          b, flagType, reshape(mask, {batch, 1, 1, 1}),
          tosa::ConstOp::create(
              b, keyType,
              DenseElementsAttr::get(keyType, ArrayRef<int32_t>(keys))));
    } else {
      keep = tosa::GreaterOp::create(
          b, flagType, mask,
          splat(zeroType, b.getIntegerAttr(maskElementType, 0)));
    }
    addend = tosa::SelectOp::create(b, addendType, keep, zeros, filter);
  }
  return {addend, {batch, heads, seqQ, seqKV}};
}

Value AttentionEmitter::emit() {
  inputs.push_back(groupedHeads(Part::Query));
  inputs.push_back(groupedHeads(Part::Key));
  inputs.push_back(groupedHeads(Part::Value));

  TosaAttentionAttrs attrs;
  attrs.scale = desc.scale;
  attrs.keyColumns = desc.keyColumns;
  // The causal mask of the op drops key t > query s (see "Masks and rows
  // without a key"). The operation leaves its last query unmasked, which is the
  // same mask only for S == T; the supported set holds that.
  attrs.causal = desc.masksFuture();
  // Each factor and term is an input of its own, also when two of them view
  // one tensor.
  if (desc.scoreScale.value)
    attrs.factor = addScoreInput(desc.scoreScale);
  attrs.factorScale = desc.scoreScaleAfter;
  for (const ScoreInput &term : desc.scoreTerms) {
    // Flags with a fill value stay a selection (TosaAttention.h). A finite
    // fill value beyond the mask limit, such as the lowest float, is given
    // as the limit, as a mask filter value is: the selected scores of a row
    // stay finite and equal in the kernel.
    TosaAttentionAttrs::Term &added =
        attrs.terms.emplace_back(addScoreInput(term));
    if (term.fill)
      added.fill = kernelMaskValue(*term.fill);
    added.fillWhereSet = term.fillWhereSet;
  }
  if (maskIsTerm(desc))
    attrs.terms.push_back(addScoreInput(additiveMask()));
  if (lengthsAreNative(desc)) {
    inputs.push_back(lastValidKeys());
    attrs.lastValidKey = true;
  }

  auto resultType =
      RankedTensorType::get({groups, seqQ, headV}, desc.elementType);
  Value result =
      tosa::CustomOp::create(b, TypeRange(resultType), kTosaAttentionOperator,
                             kTosaAttentionDomain, attrs.encode(), inputs)
          .getOutputList()[0];

  if (desc.queryLayout == Layout::BNSH)
    return reshape(result, typeOf(desc.source->getResult(0)).getShape());
  Value perHead = reshape(result, {batch, heads, seqQ, headV});
  return reshape(swapSequenceAndHeads(perHead), {batch, seqQ, heads * headV});
}

/// Converts the attention operation `OpTy` that describeRockAttention
/// accepts, the rule the rocMLIR fusion outlines by. Any other operation
/// fails to match, which fails the conversion of the kernel.
template <typename OpTy>
struct AttentionConverter final : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpTy::Adaptor;

  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string reason;
    FailureOr<AttentionDesc> described = describeRockAttention(op, &reason);
    if (failed(described))
      return rewriter.notifyMatchFailure(op, [&](Diagnostic &diagnostic) {
        diagnostic << "not an attention a rocMLIR kernel takes: " << reason;
      });

    // The description names operands of the operation; the conversion reads
    // the converted value of each.
    AttentionDesc desc = *described;
    ValueRange converted = adaptor.getOperands();
    auto convertedValue = [&](Value &value) {
      if (!value)
        return;
      for (auto [index, operand] : llvm::enumerate(op->getOperands()))
        if (operand == value) {
          value = converted[index];
          return;
        }
      llvm_unreachable("the description names a value that is no operand");
    };
    convertedValue(desc.query);
    convertedValue(desc.key);
    convertedValue(desc.value);
    convertedValue(desc.projectionBias);
    convertedValue(desc.scoreScale.value);
    for (ScoreInput &term : desc.scoreTerms)
      convertedValue(term.value);
    convertedValue(desc.keyPaddingMask);

    ImplicitLocOpBuilder builder(op.getLoc(), rewriter);
    rewriter.replaceOp(op, AttentionEmitter(builder, desc).emit());
    return success();
  }
};

} // namespace

void populateAttentionToTosaPatterns(RewritePatternSet &patterns) {
  patterns.add<AttentionConverter<MultiHeadAttentionOp>,
               AttentionConverter<RocMlirAttentionOp>>(patterns.getContext());
}

} // namespace mlir::hip
