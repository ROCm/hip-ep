/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The validated reading of hip.multi_head_attention. The operation packs
// several operand layouts, mask encodings and cache modes into one optional
// operand list; every consumer needs the same answer to "which form is this",
// so the answer is computed once here. The description covers every
// well-formed form and says nothing about what a backend can execute.
//
// Dimension names:
//   B batch          N heads            S query length
//   L keys given by this call           P keys of the past
//   T = P + L keys attended             M length of a shared cache buffer
//   H = D / N head size of Q and K      Hv = Dv / N head size of V

#ifndef HIP_DIALECT_IR_ATTENTIONDESC_H
#define HIP_DIALECT_IR_ATTENTIONDESC_H

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <string>

namespace mlir::hip {

struct AttentionDesc {
  /// How Q, K and V are spread over the query, key and value operands.
  enum class Packing {
    /// query [B,S,D] with a key and a value operand laid out as `kvLayout`.
    Separate,
    /// query [B,S,N,3,H] holds Q, K and V; S == L.
    PackedQKV,
    /// query [B,S,D], key [B,L,N,2,H] holds K and V.
    PackedKV
  };

  /// Layout of an operand of `Packing::Separate`, X its sequence length and
  /// h its head size.
  enum class Layout {
    /// [B,X,N*h]: the heads share the last dimension.
    BSD,
    /// [B,N,X,h]: already split into heads.
    BNSH
  };

  /// A tensor that every score reads: it broadcasts, aligned at the last
  /// dimension, to `scoreShape`, which is the scores [B,N,S,T].
  struct ScoreInput {
    Value value;
    SmallVector<int64_t, 5> scoreShape;
  };

  /// Encoding of key_padding_mask. A mask entry > 0 keeps the key; a dropped
  /// key gets `maskFilterValue` added to its score.
  enum class KeyPadding {
    None,
    /// [B]: per batch, the exclusive end of the valid keys, counted over T.
    Lengths,
    /// [B,T]: one flag per key.
    PerKey,
    /// [B,S,T]: one flag per query and key.
    PerQueryKey,
    /// [3B+2]: the first B entries are `Lengths`; the rest are offsets.
    LengthsAndOffsets
  };

  /// The operation described.
  Operation *source = nullptr;

  // Q, K and V as the operation holds them (tensors or memrefs). `key` and
  // `value` are null when another operand carries them.
  Value query;
  Value key;
  Value value;
  Packing packing = Packing::Separate;
  /// Layout of the key and the value.
  Layout kvLayout = Layout::BSD;

  // Problem sizes; ShapedType::kDynamic where the types do not fix them.
  int64_t batch = ShapedType::kDynamic;
  int64_t seqQ = ShapedType::kDynamic;
  int64_t seqNew = ShapedType::kDynamic;
  /// 0 without a past; kDynamic for a shared buffer, whose valid length is
  /// the run-time value of `pastSequenceLength`.
  int64_t seqPast = 0;
  /// M of a shared buffer, kDynamic when not static; 0 when the cache is not
  /// a shared buffer.
  int64_t sharedBufferLength = 0;
  int64_t numHeads = 0;
  int64_t headDimQK = ShapedType::kDynamic;
  int64_t headDimV = ShapedType::kDynamic;

  // The score path, in evaluation order: scale * Q K^T, + scoreTerms,
  // + masks, softmax over T. The qk result is the score before the softmax.

  /// The scale attribute, or 1/sqrt(H) when the attribute is 0. Stays 0 when
  /// the attribute is 0 and H is not static: the consumer then computes
  /// 1/sqrt(H) at run time.
  float scale = 0.0f;
  /// Rank 1, [D + D + Dv]: added to Q, K and V before the scores. With
  /// `KVLayout::BNSH` only the Q part applies, because K and V arrive
  /// projected.
  Value projectionBias;
  /// The tensors added to the scaled scores, in order. The attention_bias
  /// [B|1, N|1, S, T] of hip.multi_head_attention is one term.
  SmallVector<ScoreInput, 2> scoreTerms;
  Value keyPaddingMask;
  KeyPadding keyPadding = KeyPadding::None;
  /// The flags of `PerKey` and `PerQueryKey` as they broadcast to the scores
  /// [B,N,S,T]: [B,1,1,T] and [B,1,S,T].
  SmallVector<int64_t, 4> keyPaddingShape;
  float maskFilterValue = 0.0f;
  /// The unidirectional attribute. The mask it requests exists only for
  /// S > 1; see masksFuture().
  bool causal = false;
  /// Id mask, both or neither: query q keeps key k only when
  /// rowIds[q] == colIds[k].
  Value rowIds;
  Value colIds;

  // The key/value cache, both or neither. The present results hold the past
  // followed by this call's K and V (after the projection bias).

  /// [B,N,P,H], or [B,N,M,H] for a shared buffer.
  Value pastKey;
  /// [B,N,P,Hv], or [B,N,M,Hv] for a shared buffer.
  Value pastValue;
  /// One i32 element: the valid length of a shared buffer. Null otherwise.
  Value pastSequenceLength;
  /// [B / beams, beams, M] i32 beam routing of the cache.
  Value cacheIndirection;

  // Results the operation produces besides the output [B,S,Dv].

  /// present_key [B,N,T,H] and present_value [B,N,T,Hv]; T is M for a shared
  /// buffer.
  bool wantsPresent = false;
  /// qk [B,N,S,T].
  bool wantsQK = false;

  /// Element type of Q, K, V, the biases, the cache and the output.
  Type elementType;

  /// T, the keys every query attends over; kDynamic when P or L is.
  int64_t seqKV() const {
    if (ShapedType::isDynamic(seqPast) || ShapedType::isDynamic(seqNew))
      return ShapedType::kDynamic;
    return seqPast + seqNew;
  }

  /// The past and the present results are one buffer of M keys that this
  /// call extends in place.
  bool sharedBuffer() const { return pastKey && pastSequenceLength; }

  /// Whether the causal mask can take effect. Query i < S - 1 loses the keys
  /// at P + i + 1 and beyond, and the last query is never masked, so a single
  /// query sees every key. A dynamic S counts as possibly > 1.
  bool masksFuture() const { return causal && seqQ != 1; }
};

/// Describes `op`, or fails when the operation is not a well-formed attention.
/// On failure `*reason`, when given, receives one line naming the violated
/// rule. Only static information is checked: a dynamic dimension never fails.
FailureOr<AttentionDesc> describeAttention(MultiHeadAttentionOp op,
                                           std::string *reason = nullptr);

/// Whether a score of `value` is read as "this key is masked": -inf, the
/// lowest finite value of the type, or a value at or below -10000 rounded to
/// the type. An additive mask of such values and the exclusion of the key
/// give the same attention in every row that keeps a key, which is what lets
/// a mask become a native feature of a kernel.
bool isMaskingFill(const llvm::APFloat &value);

} // namespace mlir::hip

#endif // HIP_DIALECT_IR_ATTENTIONDESC_H
