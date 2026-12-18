/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// describeAttention: reads hip.multi_head_attention into an AttentionDesc and
// refuses the forms that the com.microsoft.MultiHeadAttention contract does
// not define.

#include "hip/Dialect/Hip/IR/AttentionDesc.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <cmath>
#include <utility>

using namespace mlir;
using namespace mlir::hip;

namespace {

bool isDynamic(int64_t dim) { return ShapedType::isDynamic(dim); }

ArrayRef<int64_t> shapeOf(Value operand) {
  return cast<ShapedType>(operand.getType()).getShape();
}

Type elementTypeOf(Value operand) {
  return cast<ShapedType>(operand.getType()).getElementType();
}

bool isAttentionFloat(Type type) {
  return type.isF16() || type.isBF16() || type.isF32();
}

/// Reads one operation. Every read* step returns false after recording the
/// reason; the steps run in dependency order, because later ones compare
/// against the sizes that earlier ones established.
class Describer {
public:
  explicit Describer(MultiHeadAttentionOp op) : op(op) {}

  bool run() {
    return readOperands() && readQueryKeyValue() && readProjectionBias() &&
           readCache() && readKeyPaddingMask() && readAttentionBias() &&
           readIdMask() && readResults() && resolveScale();
  }

  AttentionDesc desc;
  std::string reason;

private:
  bool refuse(const Twine &why) {
    reason = why.str();
    return false;
  }

  /// Checks `dim` against `known` and, when only `dim` is static, records it:
  /// every operand that names a size contributes to the description.
  bool agree(int64_t &known, int64_t dim, const Twine &what) {
    if (isDynamic(dim))
      return true;
    if (isDynamic(known)) {
      known = dim;
      return true;
    }
    if (known == dim)
      return true;
    return refuse(what + " is " + Twine(dim) + ", expected " + Twine(known));
  }

  /// agree() against a size that `dim` must not refine.
  bool matches(int64_t expected, int64_t dim, const Twine &what) {
    return agree(expected, dim, what);
  }

  /// A dimension that equals `full` or broadcasts from 1.
  bool broadcasts(int64_t &full, int64_t dim, const Twine &what) {
    return dim == 1 || agree(full, dim, what);
  }

  /// Splits a hidden size into heads and reconciles the head size.
  bool agreeHidden(int64_t &headDim, int64_t hidden, StringRef name) {
    if (isDynamic(hidden))
      return true;
    if (hidden % desc.numHeads != 0) {
      // ONNX Runtime floors the head size and ignores the remainder; the
      // result is then not an attention over the whole operand.
      return refuse(name + " hidden size " + Twine(hidden) +
                    " is not a multiple of num_heads " + Twine(desc.numHeads) +
                    " (ONNX Runtime floors the head size; an exact split is "
                    "required here)");
    }
    return agree(headDim, hidden / desc.numHeads, name + " head size");
  }

  bool hasRank(Value operand, unsigned rank, StringRef name) {
    const unsigned actual = shapeOf(operand).size();
    if (actual == rank)
      return true;
    return refuse(name + " must have rank " + Twine(rank) + ", got rank " +
                  Twine(actual));
  }

  bool requireElementType(bool isExpected, StringRef name, StringRef expected) {
    if (isExpected)
      return true;
    return refuse(name + " element type must be " + expected);
  }

  bool hasDataType(Value operand, StringRef name) {
    return requireElementType(elementTypeOf(operand) == desc.elementType, name,
                              "the element type of query");
  }

  bool hasI32Type(Value operand, StringRef name) {
    return requireElementType(elementTypeOf(operand).isInteger(32), name,
                              "i32");
  }

  int64_t hiddenOf(int64_t headDim) const {
    return isDynamic(headDim) ? ShapedType::kDynamic : desc.numHeads * headDim;
  }

  /// The length of the key axis of present_key and present_value.
  int64_t presentLength() const {
    return desc.sharedBuffer() ? desc.sharedBufferLength : desc.seqKV();
  }

  bool readOperands();
  bool readQueryKeyValue();
  bool readPackedQKV();
  bool readSeparateKV(int64_t queryHidden);
  bool readHeadSplitKV(int64_t queryHidden);
  bool readPackedKV(int64_t queryHidden);
  bool readProjectionBias();
  bool readCache();
  bool readKeyPaddingMask();
  bool readAttentionBias();
  bool readIdMask();
  bool readResults();
  bool resolveScale();

  MultiHeadAttentionOp op;
};

bool Describer::readOperands() {
  const std::pair<StringRef, Value> operands[] = {
      {"query", op.getQuery()},
      {"key", op.getKey()},
      {"value", op.getValue()},
      {"bias", op.getBias()},
      {"key_padding_mask", op.getKeyPaddingMask()},
      {"attention_bias", op.getAttentionBias()},
      {"past_key", op.getPastKey()},
      {"past_value", op.getPastValue()},
      {"past_sequence_length", op.getPastSequenceLength()},
      {"cache_indirection", op.getCacheIndirection()},
      {"row_ids", op.getRowIds()},
      {"col_ids", op.getColIds()},
      {"output", op.getOutput()},
      {"present_key", op.getPresentKey()},
      {"present_value", op.getPresentValue()},
      {"qk", op.getQk()}};
  for (const auto &[name, operand] : operands) {
    if (operand && !cast<ShapedType>(operand.getType()).hasRank())
      return refuse(name + " is unranked");
  }

  desc.source = op.getOperation();
  desc.query = op.getQuery();
  desc.key = op.getKey();
  desc.value = op.getValue();
  desc.projectionBias = op.getBias();
  desc.keyPaddingMask = op.getKeyPaddingMask();
  desc.rowIds = op.getRowIds();
  desc.colIds = op.getColIds();
  desc.pastKey = op.getPastKey();
  desc.pastValue = op.getPastValue();
  desc.pastSequenceLength = op.getPastSequenceLength();
  desc.cacheIndirection = op.getCacheIndirection();
  desc.wantsQK = static_cast<bool>(op.getQk());
  desc.maskFilterValue = op.getMaskFilterValue().convertToFloat();
  desc.causal = op.getUnidirectional() != 0;

  desc.numHeads = op.getNumHeads();
  if (desc.numHeads <= 0)
    return refuse("num_heads must be positive, got " + Twine(desc.numHeads));

  desc.elementType = elementTypeOf(desc.query);
  return requireElementType(isAttentionFloat(desc.elementType), "query",
                            "f16, bf16 or f32");
}

bool Describer::readQueryKeyValue() {
  ArrayRef<int64_t> query = shapeOf(desc.query);
  if (query.size() != 3 && query.size() != 5) {
    return refuse("query must have rank 3 or 5, got rank " +
                  Twine(query.size()));
  }
  desc.batch = query[0];
  desc.seqQ = query[1];
  if (query.size() == 5)
    return readPackedQKV();

  if (!desc.key) {
    if (desc.value)
      return refuse("value is given without key");
    return refuse("a rank-3 query needs a key: only a rank-5 query packs K "
                  "and V");
  }
  // The ranks come before the batch comparisons below, which read dim 0.
  const size_t keyRank = shapeOf(desc.key).size();
  if (keyRank != 3 && keyRank != 4 && keyRank != 5)
    return refuse("key must have rank 3, 4 or 5, got rank " + Twine(keyRank));
  if (desc.value && shapeOf(desc.value).size() != 3 &&
      shapeOf(desc.value).size() != 4) {
    return refuse("value must have rank 3 or 4, got rank " +
                  Twine(shapeOf(desc.value).size()));
  }
  if (!hasDataType(desc.key, "key") ||
      !agree(desc.batch, shapeOf(desc.key)[0], "key batch"))
    return false;
  if (desc.value && (!hasDataType(desc.value, "value") ||
                     !agree(desc.batch, shapeOf(desc.value)[0], "value batch")))
    return false;

  if (keyRank == 3)
    return readSeparateKV(query[2]);
  if (keyRank == 4)
    return readHeadSplitKV(query[2]);
  return readPackedKV(query[2]);
}

/// query [B,S,N,3,H].
bool Describer::readPackedQKV() {
  if (desc.key || desc.value)
    return refuse("a rank-5 query packs Q, K and V and takes no key or value");
  ArrayRef<int64_t> query = shapeOf(desc.query);
  if (!matches(desc.numHeads, query[2], "packed query dim 2 (heads)") ||
      !matches(3, query[3], "packed query dim 3 (Q, K and V)"))
    return false;
  desc.packing = AttentionDesc::Packing::PackedQKV;
  desc.seqNew = desc.seqQ;
  desc.headDimQK = query[4];
  desc.headDimV = query[4];
  return true;
}

/// query [B,S,D], key [B,L,D], value [B,L,Dv].
bool Describer::readSeparateKV(int64_t queryHidden) {
  if (!desc.value)
    return refuse("a rank-3 key needs a value");
  if (!hasRank(desc.value, 3, "value (with a rank-3 key)"))
    return false;
  ArrayRef<int64_t> key = shapeOf(desc.key);
  ArrayRef<int64_t> value = shapeOf(desc.value);
  desc.packing = AttentionDesc::Packing::Separate;
  desc.kvLayout = AttentionDesc::Layout::BSD;
  desc.seqNew = key[1];
  return agree(desc.seqNew, value[1], "value sequence length") &&
         agreeHidden(desc.headDimQK, queryHidden, "query") &&
         agreeHidden(desc.headDimQK, key[2], "key") &&
         agreeHidden(desc.headDimV, value[2], "value");
}

/// query [B,S,D], key [B,N,L,H], value [B,N,L,Hv].
bool Describer::readHeadSplitKV(int64_t queryHidden) {
  if (!desc.value)
    return refuse("a rank-4 key needs a value");
  if (!hasRank(desc.value, 4, "value (with a rank-4 key)"))
    return false;
  ArrayRef<int64_t> key = shapeOf(desc.key);
  ArrayRef<int64_t> value = shapeOf(desc.value);
  desc.packing = AttentionDesc::Packing::Separate;
  desc.kvLayout = AttentionDesc::Layout::BNSH;
  desc.seqNew = key[2];
  desc.headDimV = value[3];
  return matches(desc.numHeads, key[1], "key dim 1 (heads)") &&
         matches(desc.numHeads, value[1], "value dim 1 (heads)") &&
         agree(desc.seqNew, value[2], "value sequence length") &&
         agreeHidden(desc.headDimQK, queryHidden, "query") &&
         agree(desc.headDimQK, key[3], "key head size");
}

/// query [B,S,D], key [B,L,N,2,H].
bool Describer::readPackedKV(int64_t queryHidden) {
  if (desc.value)
    return refuse("a rank-5 key packs K and V and takes no value");
  ArrayRef<int64_t> key = shapeOf(desc.key);
  desc.packing = AttentionDesc::Packing::PackedKV;
  desc.seqNew = key[1];
  if (!matches(desc.numHeads, key[2], "packed key dim 2 (heads)") ||
      !matches(2, key[3], "packed key dim 3 (K and V)") ||
      !agreeHidden(desc.headDimQK, queryHidden, "query") ||
      !agree(desc.headDimQK, key[4], "packed key head size"))
    return false;
  desc.headDimV = desc.headDimQK;
  return true;
}

bool Describer::readProjectionBias() {
  if (!desc.projectionBias)
    return true;
  if (desc.packing == AttentionDesc::Packing::PackedKV)
    return refuse("bias is not defined for a packed key");
  if (!hasRank(desc.projectionBias, 1, "bias") ||
      !hasDataType(desc.projectionBias, "bias"))
    return false;
  const int64_t hiddenQK = hiddenOf(desc.headDimQK);
  const int64_t hiddenV = hiddenOf(desc.headDimV);
  if (isDynamic(hiddenQK) || isDynamic(hiddenV))
    return true;
  return matches(2 * hiddenQK + hiddenV, shapeOf(desc.projectionBias)[0],
                 "bias length");
}

bool Describer::readCache() {
  if (static_cast<bool>(desc.pastKey) != static_cast<bool>(desc.pastValue))
    return refuse("past_key and past_value must be given together");
  if (desc.pastSequenceLength && !desc.pastKey)
    return refuse("past_sequence_length is given without past_key");

  if (desc.pastKey) {
    if (!hasRank(desc.pastKey, 4, "past_key") ||
        !hasRank(desc.pastValue, 4, "past_value") ||
        !hasDataType(desc.pastKey, "past_key") ||
        !hasDataType(desc.pastValue, "past_value"))
      return false;
    ArrayRef<int64_t> pastKey = shapeOf(desc.pastKey);
    ArrayRef<int64_t> pastValue = shapeOf(desc.pastValue);
    int64_t length = pastKey[2];
    if (!agree(desc.batch, pastKey[0], "past_key batch") ||
        !agree(desc.batch, pastValue[0], "past_value batch") ||
        !matches(desc.numHeads, pastKey[1], "past_key dim 1 (heads)") ||
        !matches(desc.numHeads, pastValue[1], "past_value dim 1 (heads)") ||
        !agree(length, pastValue[2], "past_value sequence length") ||
        !agree(desc.headDimQK, pastKey[3], "past_key head size") ||
        !agree(desc.headDimV, pastValue[3], "past_value head size"))
      return false;
    if (!desc.pastSequenceLength) {
      desc.seqPast = length;
    } else {
      ArrayRef<int64_t> count = shapeOf(desc.pastSequenceLength);
      if (!hasI32Type(desc.pastSequenceLength, "past_sequence_length"))
        return false;
      if (count.size() > 1 ||
          (count.size() == 1 && !isDynamic(count[0]) && count[0] != 1))
        return refuse("past_sequence_length must hold one element");
      desc.seqPast = ShapedType::kDynamic;
      desc.sharedBufferLength = length;
      if (!isDynamic(length) && !isDynamic(desc.seqNew) &&
          desc.seqNew > length) {
        return refuse("the shared buffer holds " + Twine(length) +
                      " keys, fewer than the " + Twine(desc.seqNew) +
                      " keys of this call");
      }
    }
  }

  if (desc.cacheIndirection) {
    if (!hasRank(desc.cacheIndirection, 3, "cache_indirection") ||
        !hasI32Type(desc.cacheIndirection, "cache_indirection"))
      return false;
    if (desc.sharedBuffer() &&
        !matches(desc.sharedBufferLength, shapeOf(desc.cacheIndirection)[2],
                 "cache_indirection dim 2 (buffer length)"))
      return false;
  }
  return true;
}

bool Describer::readKeyPaddingMask() {
  if (!desc.keyPaddingMask)
    return true;
  if (!hasI32Type(desc.keyPaddingMask, "key_padding_mask"))
    return false;
  ArrayRef<int64_t> mask = shapeOf(desc.keyPaddingMask);
  switch (mask.size()) {
  case 1:
    // [B] and [3B+2] never coincide. When the types cannot tell them apart
    // the mask reads as lengths, which holds for both: the lengths are the
    // first B entries of either layout.
    desc.keyPadding = AttentionDesc::KeyPadding::Lengths;
    if (isDynamic(mask[0]) || isDynamic(desc.batch) || mask[0] == desc.batch)
      return true;
    if (mask[0] == 3 * desc.batch + 2) {
      desc.keyPadding = AttentionDesc::KeyPadding::LengthsAndOffsets;
      return true;
    }
    return refuse("a rank-1 key_padding_mask must hold batch or 3 * batch + 2 "
                  "entries, got " +
                  Twine(mask[0]) + " for batch " + Twine(desc.batch));
  case 2:
    desc.keyPadding = AttentionDesc::KeyPadding::PerKey;
    return agree(desc.batch, mask[0], "key_padding_mask batch") &&
           matches(desc.seqKV(), mask[1], "key_padding_mask key count");
  case 3:
    desc.keyPadding = AttentionDesc::KeyPadding::PerQueryKey;
    return agree(desc.batch, mask[0], "key_padding_mask batch") &&
           agree(desc.seqQ, mask[1], "key_padding_mask query count") &&
           matches(desc.seqKV(), mask[2], "key_padding_mask key count");
  default:
    return refuse("key_padding_mask must have rank 1, 2 or 3, got rank " +
                  Twine(mask.size()));
  }
}

bool Describer::readAttentionBias() {
  Value attentionBias = op.getAttentionBias();
  if (!attentionBias)
    return true;
  if (!hasRank(attentionBias, 4, "attention_bias") ||
      !hasDataType(attentionBias, "attention_bias"))
    return false;
  ArrayRef<int64_t> bias = shapeOf(attentionBias);
  int64_t heads = desc.numHeads;
  if (!broadcasts(desc.batch, bias[0], "attention_bias dim 0 (batch or 1)") ||
      !broadcasts(heads, bias[1], "attention_bias dim 1 (heads or 1)") ||
      !agree(desc.seqQ, bias[2], "attention_bias query count") ||
      !matches(desc.seqKV(), bias[3], "attention_bias key count"))
    return false;
  desc.scoreTerms.push_back({attentionBias, {}});
  return true;
}

bool Describer::readIdMask() {
  if (static_cast<bool>(desc.rowIds) != static_cast<bool>(desc.colIds))
    return refuse("row_ids and col_ids must be given together");
  if (!desc.rowIds)
    return true;
  for (const auto &[name, ids] :
       {std::pair<StringRef, Value>{"row_ids", desc.rowIds},
        std::pair<StringRef, Value>{"col_ids", desc.colIds}}) {
    if (!hasRank(ids, 1, name) ||
        !requireElementType(elementTypeOf(ids).isInteger(64), name, "i64"))
      return false;
  }
  int64_t keys = desc.seqKV();
  return broadcasts(desc.seqQ, shapeOf(desc.rowIds)[0],
                    "row_ids length (query count or 1)") &&
         broadcasts(keys, shapeOf(desc.colIds)[0],
                    "col_ids length (key count or 1)");
}

bool Describer::readResults() {
  Value output = op.getOutput();
  if (!hasRank(output, 3, "output") || !hasDataType(output, "output"))
    return false;
  ArrayRef<int64_t> outputShape = shapeOf(output);
  if (!agree(desc.batch, outputShape[0], "output batch") ||
      !agree(desc.seqQ, outputShape[1], "output query count") ||
      !agreeHidden(desc.headDimV, outputShape[2], "output"))
    return false;

  Value presentKey = op.getPresentKey();
  Value presentValue = op.getPresentValue();
  if (static_cast<bool>(presentKey) != static_cast<bool>(presentValue))
    return refuse("present_key and present_value must be given together");
  desc.wantsPresent = static_cast<bool>(presentKey);
  if (desc.sharedBuffer() && !desc.wantsPresent) {
    return refuse("a shared buffer needs present_key and present_value: the "
                  "call extends the buffer in place");
  }
  if (desc.wantsPresent) {
    if (!hasRank(presentKey, 4, "present_key") ||
        !hasRank(presentValue, 4, "present_value") ||
        !hasDataType(presentKey, "present_key") ||
        !hasDataType(presentValue, "present_value"))
      return false;
    ArrayRef<int64_t> key = shapeOf(presentKey);
    ArrayRef<int64_t> value = shapeOf(presentValue);
    const int64_t length = presentLength();
    if (!agree(desc.batch, key[0], "present_key batch") ||
        !agree(desc.batch, value[0], "present_value batch") ||
        !matches(desc.numHeads, key[1], "present_key dim 1 (heads)") ||
        !matches(desc.numHeads, value[1], "present_value dim 1 (heads)") ||
        !matches(length, key[2], "present_key sequence length") ||
        !matches(length, value[2], "present_value sequence length") ||
        !agree(desc.headDimQK, key[3], "present_key head size") ||
        !agree(desc.headDimV, value[3], "present_value head size"))
      return false;
  }

  if (desc.wantsQK) {
    Value qk = op.getQk();
    // The scores may be requested in a float type of their own.
    if (!hasRank(qk, 4, "qk") ||
        !requireElementType(isAttentionFloat(elementTypeOf(qk)), "qk",
                            "f16, bf16 or f32"))
      return false;
    ArrayRef<int64_t> scores = shapeOf(qk);
    if (!agree(desc.batch, scores[0], "qk batch") ||
        !matches(desc.numHeads, scores[1], "qk dim 1 (heads)") ||
        !agree(desc.seqQ, scores[2], "qk query count") ||
        !matches(desc.seqKV(), scores[3], "qk key count"))
      return false;
  }
  return true;
}

bool Describer::resolveScale() {
  desc.scale = op.getScale().convertToFloat();
  if (desc.scale == 0.0f && !isDynamic(desc.headDimQK))
    desc.scale = 1.0f / std::sqrt(static_cast<float>(desc.headDimQK));
  // Every operand has refined the sizes by now.
  for (AttentionDesc::ScoreInput &term : desc.scoreTerms)
    term.scoreShape = {desc.batch, desc.numHeads, desc.seqQ, desc.seqKV()};
  if (desc.keyPadding == AttentionDesc::KeyPadding::PerKey)
    desc.keyPaddingShape = {desc.batch, 1, 1, desc.seqKV()};
  else if (desc.keyPadding == AttentionDesc::KeyPadding::PerQueryKey)
    desc.keyPaddingShape = {desc.batch, 1, desc.seqQ, desc.seqKV()};
  return true;
}

} // namespace

FailureOr<AttentionDesc> mlir::hip::describeAttention(MultiHeadAttentionOp op,
                                                      std::string *reason) {
  Describer describer(op);
  if (describer.run())
    return std::move(describer.desc);
  if (reason)
    *reason = std::move(describer.reason);
  return failure();
}

bool mlir::hip::isMaskingFill(const APFloat &value) {
  if (value.isNaN() || !value.isNegative())
    return false;
  if (value.isInfinity() || value.isLargest())
    return true;
  // -10000 is not exact in every type: bf16 rounds it to -9984.
  APFloat threshold(-1.0e4);
  bool losesInfo = false;
  threshold.convert(value.getSemantics(), APFloat::rmNearestTiesToEven,
                    &losesInfo);
  return value.compare(threshold) != APFloat::cmpGreaterThan;
}
