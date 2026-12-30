/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ShapeSolver.cpp - Equations over a captured graph's sizes ---------===//
//
// Gaussian elimination over the integers, kept exact: an equation eliminates
// an unknown whose coefficient divides the rest of it, which every equation of
// one unknown has (it holds at the captured sizes) and every equation the
// graph makes of two extents being one has. One where no coefficient divides
// teaches nothing, and is dropped rather than approximated.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Ggml/Transforms/ShapeSolver.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/MathExtras.h"

#include <cstdlib>
#include <tuple>

namespace mlir::ggml {

using shape_expr::constant;
using shape_expr::symbol;

ShapeSolver::Expr ShapeSolver::declare(StringRef name, int64_t value,
                                       Origin origin) {
  auto existing = unknowns.find(name);
  if (existing != unknowns.end())
    return symbol(existing->first());
  auto [entry, inserted] = unknowns.try_emplace(
      saver.save(name),
      Unknown{value, origin, static_cast<unsigned>(order.size())});
  (void)inserted;
  order.push_back(entry->first());
  return symbol(entry->first());
}

void ShapeSolver::declareProduct(StringRef product, StringRef a, StringRef b) {
  StringRef name = saver.save(product), x = saver.save(a), y = saver.save(b);
  products.try_emplace(name, x, y);
  for (shape_expr::Arithmetic *into : {&arithmetic, &resolving, &multiplying})
    into->declareProduct(name, x, y);
}

void ShapeSolver::declareMadeOf(StringRef name, ArrayRef<Expr> parts) {
  madeOf.try_emplace(saver.save(name), parts.begin(), parts.end());
}

bool ShapeSolver::isDecided(StringRef name,
                            SmallVectorImpl<StringRef> &seen) const {
  auto unknown = unknowns.find(name);
  if (unknown == unknowns.end())
    return true;
  const auto allDecided = [&](const Expr &expression) {
    return llvm::all_of(expression.terms, [&](const auto &term) {
      return isDecided(term.first, seen);
    });
  };
  // What it is made of decides it, however it was solved: an input's extent
  // in whole patches is solved as the input's.
  if (auto parts = madeOf.find(name); parts != madeOf.end()) {
    if (llvm::is_contained(seen, name))
      return false;
    seen.push_back(name);
    const bool decided = llvm::all_of(parts->second, allDecided);
    seen.pop_back();
    return decided;
  }
  if (unknown->second.origin == Origin::Input)
    return true;
  // A declared product nothing solved is what its factors make, once they
  // make something else than itself: decided as that is.
  if (!solved.count(name) && isProductName(name)) {
    const Expr made = resolve(symbol(name));
    const std::optional<std::pair<StringRef, int64_t>> itself =
        made.getSingleTerm();
    if ((itself && itself->first == name) || llvm::is_contained(seen, name))
      return false;
    seen.push_back(name);
    const bool decided = allDecided(made);
    seen.pop_back();
    return decided;
  }
  return solved.count(name) && allDecided(resolve(symbol(name)));
}

std::optional<int64_t> ShapeSolver::valueOf(StringRef name) const {
  auto found = unknowns.find(name);
  if (found == unknowns.end())
    return std::nullopt;
  return found->second.value;
}

FailureOr<int64_t> ShapeSolver::evaluate(const Expr &expression) const {
  int64_t total = expression.offset;
  for (auto [name, coefficient] : expression.terms) {
    std::optional<int64_t> value = valueOf(name);
    int64_t scaled = 0;
    if (!value || llvm::MulOverflow(coefficient, *value, scaled) ||
        llvm::AddOverflow(total, scaled, total))
      return failure();
  }
  return total;
}

bool ShapeSolver::isFree(StringRef name) const {
  return unknowns.count(name) && !solved.count(name);
}

ShapeSolver::Expr ShapeSolver::resolve(const Expr &expression) const {
  // Most extents name no unknown that was solved: nothing to do.
  if (llvm::none_of(expression.terms, [&](const auto &term) {
        return solved.count(term.first) || isProductName(term.first);
      }))
    return expression;
  SmallVector<std::pair<StringRef, int64_t>, 4> terms;
  int64_t offset = expression.offset;
  bool overflow = false;
  for (auto [name, coefficient] : expression.terms) {
    Expr value = symbol(name);
    if (auto found = solved.find(name); found != solved.end()) {
      value = found->second;
    } else if (isProductName(name)) {
      // A declared product of factors since solved is what they make.
      const auto &[a, b] = products.find(name)->second;
      if (solved.count(a) || solved.count(b)) {
        shape_expr::Arithmetic multiply = arithmetic;
        multiply.clearFailure();
        Expr made = multiply.multiply(resolve(symbol(a)), resolve(symbol(b)));
        // What they make may be a product solved in turn.
        if (!multiply.hasFailure())
          value = resolve(made);
      }
    }
    for (auto [term, factor] : value.terms) {
      int64_t scaled = 0;
      overflow |= llvm::MulOverflow(factor, coefficient, scaled);
      terms.emplace_back(term, scaled);
    }
    int64_t scaled = 0;
    overflow |= llvm::MulOverflow(value.offset, coefficient, scaled) ||
                llvm::AddOverflow(offset, scaled, offset);
  }
  resolving.clearFailure();
  Expr result = resolving.normalize(terms, offset);
  return overflow || resolving.hasFailure() ? expression : result;
}

bool ShapeSolver::isProductName(StringRef name) const {
  return products.count(name) != 0;
}

std::optional<ShapeSolver::Expr>
ShapeSolver::linearize(ArrayRef<Product> sum) const {
  multiplying.clearFailure();
  Expr total = constant(0);
  for (const Product &product : sum) {
    Expr made = constant(1);
    for (const Expr &factor : product)
      made = multiplying.multiply(made, resolve(factor));
    total = multiplying.add(total, made);
  }
  if (multiplying.hasFailure())
    return std::nullopt;
  // A declared product the factors made may itself be solved.
  return resolve(total);
}

/// `lhs` and `rhs` without the products both have, factor for factor in the
/// unknowns still free (a reshape that keeps two varying extents as they
/// were): true at any sizes, those say nothing.
static std::pair<SmallVector<ShapeSolver::Product, 2>,
                 SmallVector<ShapeSolver::Product, 2>>
withoutCommonProducts(
    ArrayRef<ShapeSolver::Product> lhs, ArrayRef<ShapeSolver::Product> rhs,
    llvm::function_ref<ShapeSolver::Expr(const ShapeSolver::Expr &)> resolve) {
  using Expr = ShapeSolver::Expr;
  struct NormalizedProduct {
    int64_t constantFactor = 1;
    SmallVector<Expr, 2> dynamicFactors;
  };
  const auto factors = [&](const ShapeSolver::Product &product) {
    NormalizedProduct made;
    for (const Expr &factor : product) {
      Expr resolved = resolve(factor);
      if (resolved.isConstant()) {
        int64_t combined = 0;
        if (!llvm::MulOverflow(made.constantFactor, resolved.offset,
                               combined)) {
          made.constantFactor = combined;
          continue;
        }
      }
      made.dynamicFactors.push_back(std::move(resolved));
    }
    return made;
  };
  const auto same = [&](const NormalizedProduct &a,
                        const NormalizedProduct &b) {
    if (a.constantFactor != b.constantFactor ||
        a.dynamicFactors.size() != b.dynamicFactors.size())
      return false;
    SmallVector<bool, 2> used(b.dynamicFactors.size(), false);
    for (const Expr &x : a.dynamicFactors) {
      bool found = false;
      for (size_t i = 0; i < b.dynamicFactors.size() && !found; ++i)
        if (!used[i] && x.hasSameTerms(b.dynamicFactors[i]) &&
            x.offset == b.dynamicFactors[i].offset)
          used[i] = found = true;
      if (!found)
        return false;
    }
    return true;
  };
  SmallVector<ShapeSolver::Product, 2> left(lhs.begin(), lhs.end());
  SmallVector<ShapeSolver::Product, 2> right(rhs.begin(), rhs.end());
  for (size_t i = 0; i < left.size();) {
    auto match = llvm::find_if(right, [&](const ShapeSolver::Product &other) {
      return same(factors(left[i]), factors(other));
    });
    if (match == right.end()) {
      ++i;
      continue;
    }
    right.erase(match);
    left.erase(left.begin() + i);
  }
  return {std::move(left), std::move(right)};
}

LogicalResult ShapeSolver::equate(const Expr &lhs, const Expr &rhs,
                                  std::string &reason) {
  return equate(ArrayRef<Product>{Product{lhs}},
                ArrayRef<Product>{Product{rhs}}, reason);
}

LogicalResult ShapeSolver::equate(ArrayRef<Product> lhs, ArrayRef<Product> rhs,
                                  std::string &reason) {
  // Both sides at the captured sizes: the one solution every equation has.
  const auto value = [&](ArrayRef<Product> sum) -> FailureOr<int64_t> {
    int64_t total = 0;
    for (const Product &product : sum) {
      int64_t made = 1;
      for (const Expr &factor : product) {
        FailureOr<int64_t> at = evaluate(factor);
        if (failed(at) || llvm::MulOverflow(made, *at, made))
          return failure();
      }
      if (llvm::AddOverflow(total, made, total))
        return failure();
    }
    return total;
  };
  FailureOr<int64_t> left = value(lhs), right = value(rhs);
  if (failed(left) || failed(right)) {
    reason = "an extent cannot be evaluated at the captured sizes";
    return failure();
  }
  if (*left != *right) {
    reason = "requires " + std::to_string(*left) + " to be " +
             std::to_string(*right);
    return failure();
  }

  Pending equation{SmallVector<Product, 2>(lhs.begin(), lhs.end()),
                   SmallVector<Product, 2>(rhs.begin(), rhs.end())};
  std::optional<Expr> l = linearize(lhs), r = linearize(rhs);
  if (!l || !r) {
    auto [left, right] = withoutCommonProducts(
        lhs, rhs, [&](const Expr &factor) { return resolve(factor); });
    if (left.empty() && right.empty())
      return success();
    pending.push_back(std::move(equation));
    return success();
  }
  shape_expr::Arithmetic local = arithmetic;
  local.clearFailure();
  const Expr difference = local.add(*l, local.scale(*r, -1));
  if (!local.hasFailure())
    (void)eliminate(difference);
  retryPending();
  return success();
}

bool ShapeSolver::eliminate(const Expr &difference) {
  if (difference.terms.empty())
    return false;
  // The unknown to eliminate: one whose coefficient divides the rest, a
  // view's start before its length before an input's extent, and of alike
  // the one declared last, so that the first of a class names it. An input's
  // extent is never made what a view's start or length is: those are fixed
  // at a number when nothing else decides them, the input's would be too.
  const auto divides = [&](int64_t coefficient) {
    if (difference.offset % coefficient != 0)
      return false;
    return llvm::all_of(difference.terms, [&](const auto &term) {
      return term.second % coefficient == 0;
    });
  };
  const auto originOf = [&](StringRef name) {
    auto unknown = unknowns.find(name);
    return unknown == unknowns.end() ? Origin::Input : unknown->second.origin;
  };
  const auto rank = [&](StringRef name, int64_t coefficient) {
    auto unknown = unknowns.find(name);
    return std::make_tuple(static_cast<int>(originOf(name)),
                           std::abs(coefficient),
                           -static_cast<int64_t>(unknown->second.ordinal));
  };
  // What is made of the request's sizes alone (a product of an image's
  // columns and rows of patches) is as much the request's as they are.
  const bool onlyInputs = llvm::all_of(difference.terms, [&](const auto &t) {
    return originOf(t.first) == Origin::Input || madeOf.count(t.first);
  });
  std::optional<std::pair<StringRef, int64_t>> pivot;
  for (const auto &[name, coefficient] : difference.terms) {
    if (!unknowns.count(name) || !divides(coefficient) ||
        (originOf(name) == Origin::Input && !onlyInputs))
      continue;
    if (!pivot || rank(name, coefficient) < rank(pivot->first, pivot->second))
      pivot = std::make_pair(name, coefficient);
  }
  if (!pivot)
    return false;

  // difference = coefficient * x + rest = 0, so x = -rest / coefficient.
  shape_expr::Arithmetic local = arithmetic;
  local.clearFailure();
  SmallVector<std::pair<StringRef, int64_t>, 4> rest;
  for (const auto &term : difference.terms)
    if (term.first != pivot->first)
      rest.push_back(term);
  Expr value = local.divide(
      local.scale(local.normalize(rest, difference.offset), -1), pivot->second);
  if (local.hasFailure())
    return false;
  substitute(pivot->first, value);
  return true;
}

void ShapeSolver::substitute(StringRef name, const Expr &value) {
  shape_expr::Arithmetic local = arithmetic;
  for (auto &entry : solved) {
    Expr &expression = entry.second;
    auto term = llvm::find_if(expression.terms,
                              [&](const auto &t) { return t.first == name; });
    if (term == expression.terms.end())
      continue;
    const int64_t coefficient = term->second;
    SmallVector<std::pair<StringRef, int64_t>, 4> rest;
    for (const auto &t : expression.terms)
      if (t.first != name)
        rest.push_back(t);
    local.clearFailure();
    Expr replaced = local.add(local.normalize(rest, expression.offset),
                              local.scale(value, coefficient));
    if (!local.hasFailure())
      expression = replaced;
  }
  solved[name] = value;
  changed = true;
  ++substitutions;
}

void ShapeSolver::retryPending() {
  if (retriedAt == substitutions)
    return;
  bool progress = true;
  while (progress) {
    progress = false;
    // One pass over them all, again while one became linear (what it
    // solved may make an earlier one linear too).
    for (size_t i = 0; i < pending.size();) {
      std::optional<Expr> l = linearize(pending[i].lhs),
                          r = linearize(pending[i].rhs);
      if (!l || !r) {
        ++i;
        continue;
      }
      pending.erase(pending.begin() + i);
      shape_expr::Arithmetic local = arithmetic;
      local.clearFailure();
      const Expr difference = local.add(*l, local.scale(*r, -1));
      if (!local.hasFailure())
        (void)eliminate(difference);
      progress = true;
    }
    // A declared product solved before a factor was (the patches of a row
    // times a number still unknown): what the factors make now is what it
    // was solved as.
    for (const auto &[name, factors] : products) {
      if (!solved.count(name) ||
          (!solved.count(factors.first) && !solved.count(factors.second)))
        continue;
      multiplying.clearFailure();
      const Expr made = multiplying.multiply(resolve(symbol(factors.first)),
                                             resolve(symbol(factors.second)));
      if (multiplying.hasFailure())
        continue;
      shape_expr::Arithmetic local = arithmetic;
      local.clearFailure();
      const Expr difference =
          local.add(resolve(symbol(name)), local.scale(resolve(made), -1));
      if (!local.hasFailure() && !difference.isConstant() &&
          eliminate(difference))
        progress = true;
    }
  }
  multiplying.clearFailure();
  retriedAt = substitutions;
}

bool ShapeSolver::fix(StringRef name) {
  std::optional<int64_t> value = valueOf(name);
  if (!value)
    return false;
  const Expr resolved = resolve(symbol(name));
  if (resolved.isConstant())
    return false;
  shape_expr::Arithmetic local = arithmetic;
  local.clearFailure();
  const Expr difference = local.add(resolved, constant(-*value));
  if (local.hasFailure() || !eliminate(difference))
    return false;
  retryPending();
  return true;
}

bool ShapeSolver::pin(Origin origin, bool zeroOnly, bool undecidedOnly) {
  bool any = false;
  for (StringRef name : order) {
    const Unknown &unknown = unknowns.find(name)->second;
    if (unknown.origin != origin || (zeroOnly && unknown.value != 0))
      continue;
    SmallVector<StringRef> seen;
    if (undecidedOnly && isDecided(name, seen))
      continue;
    const uint64_t before = substitutions;
    any = fix(name) || any;
    // One that taught more than its own size (a product it was the last
    // unknown factor of) may have decided the others: they are asked again
    // once that is derived from.
    if (undecidedOnly && substitutions > before + 1)
      return true;
  }
  return any;
}

bool ShapeSolver::pinFree(Origin origin) {
  bool any = false;
  for (StringRef name : order) {
    if (unknowns.find(name)->second.origin != origin || !isFree(name))
      continue;
    // A declared product of factors since solved is what they make.
    std::optional<std::pair<StringRef, int64_t>> itself =
        resolve(symbol(name)).getSingleTerm();
    if (itself && itself->first == name)
      any = fix(name) || any;
  }
  return any;
}

bool ShapeSolver::fixInputProducts() {
  SmallVector<StringRef> inputs;
  for (const Pending &pendingEquation : pending) {
    // Products both sides have (the same varying extents, kept) say nothing
    // of the others.
    auto [left, right] = withoutCommonProducts(
        pendingEquation.lhs, pendingEquation.rhs,
        [&](const Expr &factor) { return resolve(factor); });
    const Pending equation{std::move(left), std::move(right)};
    // The equation's linear part, which must be a number, and the free
    // inputs its other products multiply.
    shape_expr::Arithmetic local = arithmetic;
    local.clearFailure();
    Expr linear = constant(0);
    SmallVector<StringRef> multiplied;
    bool numbers = true;
    // Products on both sides may cancel (w * t = w * t): only products on
    // one side equal to a positive number on the other fix their inputs.
    std::optional<int64_t> side;
    bool oneSide = true;
    for (auto [sum, sign] :
         {std::make_pair(ArrayRef<Product>(equation.lhs), int64_t{1}),
          std::make_pair(ArrayRef<Product>(equation.rhs), int64_t{-1})}) {
      for (const Product &product : sum) {
        if (std::optional<Expr> made = linearize(ArrayRef<Product>{product})) {
          linear = local.add(linear, local.scale(*made, sign));
          continue;
        }
        oneSide = oneSide && (!side || *side == sign);
        side = sign;
        for (const Expr &factor : product)
          for (const auto &[name, coefficient] : resolve(factor).terms) {
            auto unknown = unknowns.find(name);
            if (unknown == unknowns.end() ||
                unknown->second.origin != Origin::Input)
              numbers = false;
            multiplied.push_back(name);
          }
      }
    }
    if (numbers && oneSide && side && !local.hasFailure() &&
        linear.isConstant() &&
        (*side > 0 ? linear.offset < 0 : linear.offset > 0))
      inputs.append(multiplied);
  }
  bool any = false;
  for (StringRef name : inputs)
    any = fix(name) || any;
  return any;
}

SmallVector<StringRef> ShapeSolver::getFree(Origin origin) const {
  SmallVector<StringRef> free;
  for (StringRef name : order)
    if (unknowns.find(name)->second.origin == origin && isFree(name))
      free.push_back(name);
  return free;
}

} // namespace mlir::ggml
