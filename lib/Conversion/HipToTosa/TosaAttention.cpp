/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Conversion/HipToTosa/TosaAttention.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <cmath>

namespace mlir::hip {

namespace {

using ScoreShape = TosaAttentionAttrs::ScoreShape;

constexpr llvm::StringLiteral kVersion = "v1";
constexpr llvm::StringLiteral kNone = "none";
constexpr unsigned kNumFields = 7;

/// A float has at most 9 significant decimal digits that matter: the
/// shortest of 1 to 9 digits that reads back as `value` is its text.
std::string scaleText(float value) {
  for (int digits = 1; digits <= 9; ++digits) {
    std::string text;
    llvm::raw_string_ostream(text)
        << llvm::format("%.*g", digits, static_cast<double>(value));
    llvm::APFloat parsed(llvm::APFloat::IEEEsingle());
    auto status =
        parsed.convertFromString(text, llvm::APFloat::rmNearestTiesToEven);
    if (status && parsed.bitwiseIsEqual(llvm::APFloat(value)))
      return text;
    llvm::consumeError(status.takeError());
  }
  llvm_unreachable("9 digits identify every finite float");
}

std::string shapeText(const ScoreShape &shape) {
  std::string text;
  llvm::raw_string_ostream os(text);
  llvm::interleave(shape, os, "x");
  return text;
}

bool parseScale(llvm::StringRef text, float &value) {
  // Digits, sign, point and exponent only: no "inf", "nan" or hex float.
  if (text.empty() || text.find_first_not_of("0123456789+-.e") != text.npos)
    return false;
  llvm::APFloat parsed(llvm::APFloat::IEEEsingle());
  auto status =
      parsed.convertFromString(text, llvm::APFloat::rmNearestTiesToEven);
  if (!status) {
    llvm::consumeError(status.takeError());
    return false;
  }
  if (!parsed.isFinite())
    return false;
  value = parsed.convertToFloat();
  return true;
}

bool parseShape(llvm::StringRef text, ScoreShape &shape) {
  llvm::SmallVector<llvm::StringRef, 5> extents;
  text.split(extents, 'x');
  for (llvm::StringRef extent : extents) {
    int64_t value = 0;
    if (extent.empty() || !llvm::all_of(extent, llvm::isDigit) ||
        extent.getAsInteger(10, value) || value < 1)
      return false;
    shape.push_back(value);
  }
  return true;
}

constexpr llvm::StringLiteral kNegativeInfinity = "-inf";

std::string termText(const TosaAttentionAttrs::Term &term) {
  if (!term.fill)
    return shapeText(term.shape);
  assert((std::isfinite(*term.fill) || *term.fill == -INFINITY) &&
         "a fill value is finite or -inf");
  return (llvm::Twine(term.fillWhereSet ? "drop:" : "keep:") +
          (std::isfinite(*term.fill) ? scaleText(*term.fill)
                                     : kNegativeInfinity.str()) +
          ":" + shapeText(term.shape))
      .str();
}

bool parseTerm(llvm::StringRef text, TosaAttentionAttrs::Term &term) {
  bool keep = text.consume_front("keep:");
  if (keep || text.consume_front("drop:")) {
    auto [fill, shape] = text.split(':');
    float value = -INFINITY;
    if (fill != kNegativeInfinity && !parseScale(fill, value))
      return false;
    term.fill = value;
    term.fillWhereSet = !keep;
    text = shape;
  }
  return parseShape(text, term.shape);
}

bool parseFlag(llvm::StringRef text, bool &flag) {
  if (text != "0" && text != "1")
    return false;
  flag = text == "1";
  return true;
}

} // namespace

std::string TosaAttentionAttrs::encode() const {
  assert(std::isfinite(scale) && "the scale of an attention is finite");
  std::string text;
  llvm::raw_string_ostream os(text);
  os << kVersion << ";scale=" << scaleText(scale)
     << ";keys=" << (keyColumns ? "columns" : "rows")
     << ";causal=" << (causal ? 1 : 0)
     << ";factor=" << (factor ? shapeText(*factor) : kNone.str());
  assert((factor || factorScale == 1.0f) && std::isfinite(factorScale) &&
         "a factor scale is finite and comes with a factor");
  if (factorScale != 1.0f)
    os << "*" << scaleText(factorScale);
  os << ";terms=";
  if (terms.empty())
    os << kNone;
  else
    llvm::interleave(
        terms, os,
        [&](const TosaAttentionAttrs::Term &term) { os << termText(term); },
        ",");
  os << ";last_valid_key=" << (lastValidKey ? 1 : 0);
  return text;
}

std::optional<TosaAttentionAttrs>
TosaAttentionAttrs::decode(llvm::StringRef text, std::string *error) {
  auto fail = [&](const llvm::Twine &what) {
    if (error)
      *error = what.str();
    return std::nullopt;
  };

  llvm::SmallVector<llvm::StringRef, kNumFields> fields;
  text.split(fields, ';');
  if (fields.empty() || fields[0] != kVersion)
    return fail("not version " + kVersion + " of the attention attributes");
  if (fields.size() != kNumFields)
    return fail("expected " + llvm::Twine(kNumFields) + " fields, got " +
                llvm::Twine(fields.size()));

  // Field `index` must be `name=<value>`.
  auto value = [&](unsigned index, llvm::StringRef name, llvm::StringRef &out) {
    return fields[index].consume_front(name) &&
           fields[index].consume_front("=") && (out = fields[index], true);
  };

  TosaAttentionAttrs attrs;
  llvm::StringRef field;
  if (!value(1, "scale", field) || !parseScale(field, attrs.scale))
    return fail("field 2 is not scale=<finite number>");
  if (!value(2, "keys", field) || (field != "rows" && field != "columns"))
    return fail("field 3 is not keys=rows or keys=columns");
  attrs.keyColumns = field == "columns";
  if (!value(3, "causal", field) || !parseFlag(field, attrs.causal))
    return fail("field 4 is not causal=0 or causal=1");
  if (!value(4, "factor", field))
    return fail("field 5 is not factor=none or factor=<shape>");
  if (field != kNone) {
    attrs.factor.emplace();
    auto [shape, scalar] = field.split('*');
    if (!parseShape(shape, *attrs.factor) ||
        (field.contains('*') &&
         (!parseScale(scalar, attrs.factorScale) || attrs.factorScale == 0.0f)))
      return fail("field 5 is not factor=none, factor=<shape> or "
                  "factor=<shape>*<number>");
  }
  if (!value(5, "terms", field))
    return fail("field 6 is not terms=none or terms=<term>,...");
  if (field != kNone) {
    llvm::SmallVector<llvm::StringRef, 2> terms;
    field.split(terms, ',');
    for (llvm::StringRef term : terms)
      if (!parseTerm(term, attrs.terms.emplace_back()))
        return fail("field 6 is not terms=none or terms=<term>,...");
  }
  if (!value(6, "last_valid_key", field) ||
      !parseFlag(field, attrs.lastValidKey))
    return fail("field 7 is not last_valid_key=0 or last_valid_key=1");

  // One text for each setting: a second spelling of a number is refused.
  if (attrs.encode() != text)
    return fail("a value is not written in its one form");
  return attrs;
}

} // namespace mlir::hip
