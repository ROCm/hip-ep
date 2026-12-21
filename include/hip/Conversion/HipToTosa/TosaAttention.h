/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The attention of a rocMLIR kernel in TOSA. TOSA has no attention operator,
// so convert-hip-to-tosa writes one as a tosa.custom op, and the step from
// TOSA to rock turns that op into one rock.attention. This header is the
// whole contract between the two: the names of the op, the order of its
// inputs, and the text of its implementation_attrs. It reads nothing of the
// hip dialect and nothing of rocMLIR.
//
//   %r = tosa.custom %q, %k, %v, [%factor], %term..., [%last]
//          operator_name("attention") domain_name("hip")
//          implementation_attrs("v1;scale=0.125;keys=rows;causal=0;
//                                factor=none;terms=2x4x8x6;last_valid_key=1")
//
// Dimension names: G groups (batch entries times heads), S queries, T keys,
// H the head size of Q and K, Hv the head size of V.
//
// Inputs, in this order:
//   %q       [G, S, H]   the queries.
//   %k       [G, T, H]   the keys (keys=rows), or [G, H, T] (keys=columns).
//   %v       [G, T, Hv]  the values.
//   %factor  optional    a tensor the scores are multiplied by.
//   %term... any number  the tensors applied to the scores, in order. A
//                        term is added, or, when it has a fill value, its
//                        byte flags select between the score and that value.
//   %last    optional    [G] i32: the inclusive index of the last valid key
//                        of each group; the keys behind it are masked.
// Result: [G, S, Hv].
//
// %q, %k, %v and the result have one float element type of at most 32 bits
// (f16, bf16 or f32). The factor and the added terms each have any such
// type; the flags of a term with a fill value are i8. Each of them is given
// with the shape it broadcasts to, a view of the scores [G, S, T] with the same
// number of elements (the scores themselves, [B, N, S, T], or a window view
// such as [B/W, W, N, S, T]): the tensor has the rank of that shape, and each
// of its dimensions equals that of the shape or is 1.
//
// Meaning, for group g, query s and key t:
//   score = f32(%q . %k) * scale * factor * factor scale, in this order,
//   then each term in order:
//     an added term:        score = score + term
//     keep:<fill> flags:    score = flag != 0 ? score : fill
//     drop:<fill> flags:    score = flag != 0 ? fill : score
//   The selection replaces the score whatever it holds, also an infinity or
//   a NaN, which an addition of -inf would not.
//   causal:  a key t > s is masked.
//   %last:   a key t > %last[g] is masked.
//   result = softmax over the unmasked keys(score) . %v
// The scores, the factor, the added terms, the fill values and the softmax
// are f32 for every element type of %q; a factor or an added term of another
// type is widened to f32.

#ifndef HIP_CONVERSION_HIPTOTOSA_TOSAATTENTION_H
#define HIP_CONVERSION_HIPTOTOSA_TOSAATTENTION_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>

namespace mlir::hip {

/// operator_name and domain_name of the tosa.custom op.
constexpr llvm::StringLiteral kTosaAttentionOperator = "attention";
constexpr llvm::StringLiteral kTosaAttentionDomain = "hip";

/// The settings of the attention op, carried in its implementation_attrs.
struct TosaAttentionAttrs {
  /// The shape a factor or a term broadcasts to.
  using ScoreShape = llvm::SmallVector<int64_t, 5>;

  /// One term input: a tensor added to the scores, or, with a fill value,
  /// byte flags that select between the score and that value.
  struct Term {
    Term() = default;
    Term(ScoreShape shape) : shape(std::move(shape)) {}
    Term(std::initializer_list<int64_t> shape) : shape(shape) {}
    Term(ScoreShape shape, float fill, bool fillWhereSet)
        : shape(std::move(shape)), fill(fill), fillWhereSet(fillWhereSet) {}

    /// The shape the input broadcasts to.
    ScoreShape shape;
    /// The value that replaces a score; finite or -inf. std::nullopt for an
    /// added term.
    std::optional<float> fill;
    /// A set flag (a byte != 0) takes the fill value; otherwise a clear flag
    /// does. Only with `fill`.
    bool fillWhereSet = false;

    bool operator==(const Term &other) const {
      return shape == other.shape && fill == other.fill &&
             fillWhereSet == other.fillWhereSet;
    }
  };

  /// The scalar the scores are multiplied by. Finite.
  float scale = 1.0f;
  /// The keys are [G, H, T] in place of [G, T, H].
  bool keyColumns = false;
  /// A key behind the query is masked.
  bool causal = false;
  /// The shape of the factor; std::nullopt without a factor input.
  std::optional<ScoreShape> factor;
  /// A scalar the scores are multiplied by after the factor. Finite, not 0;
  /// 1 without a factor.
  float factorScale = 1.0f;
  /// Each term input, in input order, which is the order they apply in.
  llvm::SmallVector<Term, 2> terms;
  /// The last input is the index of the last valid key of each group.
  bool lastValidKey = false;

  /// The number of inputs the op has with these settings.
  unsigned numInputs() const {
    return 3 + (factor ? 1 : 0) + terms.size() + (lastValidKey ? 1 : 0);
  }

  /// The text of implementation_attrs, version 1: seven fields, in this
  /// order, separated by `;`, with no spaces:
  ///
  ///   v1
  ///   scale=<number>           the shortest of %.9g that reads back exactly
  ///   keys=rows|columns
  ///   causal=0|1
  ///   factor=none|<shape>|<shape>*<number>   the number as the scale is
  ///   terms=none|<term>,<term>,...
  ///   last_valid_key=0|1
  ///
  /// A <shape> is its extents joined by `x` (2x4x8x6), each at least 1, with
  /// no sign and no leading zero. A <term> is <shape> for an added term, and
  /// keep:<fill>:<shape> or drop:<fill>:<shape> for flags that keep or drop
  /// a score where they are set; <fill> is a number written as the scale is,
  /// or -inf.
  std::string encode() const;

  /// The settings `text` encodes. A text is accepted only when it is exactly
  /// what encode() writes for those settings, so any other spelling of a
  /// value, a missing, repeated, reordered or unknown field, and another
  /// version are refused. On failure `*error`, when given, receives one line
  /// naming the first field at fault.
  static std::optional<TosaAttentionAttrs> decode(llvm::StringRef text,
                                                  std::string *error = nullptr);
};

} // namespace mlir::hip

#endif // HIP_CONVERSION_HIPTOTOSA_TOSAATTENTION_H
