/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- HipShapeUtilsEinsum.cpp - Einsum equation and extent helpers ------===//

#include "hip/Dialect/Hip/IR/HipShapeUtils.h"

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include <algorithm>
#include <string>

using namespace mlir;

namespace {

using Letters = SmallVector<char, 8>;

bool isEquationLetter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

/// Append the letters of one term to `letters`, with `ellipsisRank` of the
/// `maxEllipsisRank` ellipsis letters, the innermost ones, where `...` stands.
/// A null return is success; otherwise the reason of the failure.
const char *expandTerm(StringRef term, int64_t ellipsisRank,
                       int64_t maxEllipsisRank, bool allowRepeats,
                       Letters &letters) {
  size_t dots = term.find("...");
  if (dots != StringRef::npos && term.find('.', dots + 3) != StringRef::npos)
    return "more than one ellipsis in a term";
  StringRef before = dots == StringRef::npos ? term : term.take_front(dots);
  StringRef after =
      dots == StringRef::npos ? StringRef() : term.drop_front(dots + 3);
  auto append = [&](StringRef part) {
    for (char c : part) {
      if (!isEquationLetter(c) ||
          (!allowRepeats && llvm::is_contained(letters, c)))
        return false;
      letters.push_back(c);
    }
    return true;
  };
  if (!append(before))
    return "bad einsum term letter";
  if (dots != StringRef::npos) {
    if (ellipsisRank < 0 || ellipsisRank > maxEllipsisRank)
      return "ellipsis rank does not fit";
    for (int64_t i :
         llvm::seq<int64_t>(maxEllipsisRank - ellipsisRank, maxEllipsisRank))
      letters.push_back(
          static_cast<char>(mlir::hip::kEinsumFirstEllipsisLetter + i));
  }
  if (!append(after))
    return "bad einsum term letter";
  return nullptr;
}

} // namespace

FailureOr<mlir::hip::EinsumLetters> mlir::hip::parseEinsumEquation(
    StringRef equation, ArrayRef<int64_t> operandRanks, StringRef *reason) {
  auto fail = [&](StringRef why) {
    if (reason)
      *reason = why;
    return failure();
  };

  std::string text = equation.str();
  text.erase(std::remove(text.begin(), text.end(), ' '), text.end());
  size_t arrow = text.find("->");
  StringRef lhs(text.data(), arrow == std::string::npos ? text.size() : arrow);
  SmallVector<StringRef> inputTerms;
  lhs.split(inputTerms, ',');
  if (inputTerms.size() != operandRanks.size())
    return fail("einsum term count does not match the operands");

  // The ellipsis axes, aligned at the right across the operands.
  int64_t maxEllipsisRank = 0;
  for (auto [term, rank] : llvm::zip(inputTerms, operandRanks)) {
    if (term.find("...") == StringRef::npos)
      continue;
    int64_t named =
        static_cast<int64_t>(llvm::count_if(term, isEquationLetter));
    maxEllipsisRank = std::max(maxEllipsisRank, rank - named);
  }
  if (maxEllipsisRank > kEinsumMaxEllipsisRank)
    return fail("ellipsis rank too large");

  EinsumLetters letters;
  for (auto [term, rank] : llvm::zip(inputTerms, operandRanks)) {
    int64_t named =
        static_cast<int64_t>(llvm::count_if(term, isEquationLetter));
    Letters &axes = letters.operands.emplace_back();
    if (const char *why = expandTerm(term, rank - named, maxEllipsisRank,
                                     /*allowRepeats=*/true, axes))
      return fail(why);
    if (static_cast<int64_t>(axes.size()) != rank)
      return fail("equation rank does not match the tensor");
  }

  if (arrow != std::string::npos) {
    if (const char *why =
            expandTerm(StringRef(text).drop_front(arrow + 2), maxEllipsisRank,
                       maxEllipsisRank, /*allowRepeats=*/false, letters.result))
      return fail(why);
  } else {
    // Ellipsis axes, then the letters that occur once, a-z before A-Z.
    for (int64_t i : llvm::seq<int64_t>(maxEllipsisRank))
      letters.result.push_back(
          static_cast<char>(kEinsumFirstEllipsisLetter + i));
    llvm::DenseMap<char, int> count;
    for (const Letters &axes : letters.operands)
      for (char letter : axes)
        if (isEquationLetter(letter))
          ++count[letter];
    for (StringRef range :
         {"abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"})
      for (char letter : range)
        if (count.lookup(letter) == 1)
          letters.result.push_back(letter);
  }

  for (char letter : letters.result)
    if (llvm::none_of(letters.operands, [&](const Letters &axes) {
          return llvm::is_contained(axes, letter);
        }))
      return fail("output letter is not present on an input");
  return letters;
}

FailureOr<llvm::DenseMap<char, int64_t>>
mlir::hip::inferEinsumExtents(const EinsumLetters &letters,
                              ArrayRef<ArrayRef<int64_t>> operandShapes) {
  if (letters.operands.size() != operandShapes.size())
    return failure();
  llvm::DenseMap<char, int64_t> extent;
  for (auto [axes, shape] : llvm::zip(letters.operands, operandShapes)) {
    if (axes.size() != shape.size())
      return failure();
    for (auto [letter, dim] : llvm::zip(axes, shape)) {
      auto [it, inserted] = extent.try_emplace(letter, dim);
      // A unit axis broadcasts, and never shortens what is recorded.
      if (inserted || it->second == dim || dim == 1)
        continue;
      if (it->second == 1) {
        it->second = dim;
        continue;
      }
      // One of the two is dynamic: the letter keeps the static extent.
      if (ShapedType::isDynamic(dim))
        continue;
      if (!ShapedType::isDynamic(it->second))
        return failure();
      it->second = dim;
    }
  }
  return extent;
}
