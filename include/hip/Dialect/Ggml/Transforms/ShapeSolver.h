/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ShapeSolver.h - Equations over a captured graph's sizes -*- C++ -*-===//
//
// A captured graph records the number every extent had, not what it was made
// of. What is known is what the operations require: that two extents are one
// (a product's shared dimension), that a reshape keeps its elements, that a
// view lies where the capture saw it. Each requirement is an equation over the
// sizes the graph does not fix - its inputs' extents, and the lengths and
// starts of its views - and the solver eliminates them: an unknown an equation
// pins becomes what the others make it, or a number.
//
// Every equation holds at the sizes the capture saw, since the capture is one
// solution of them all; one that does not is a wrong rule, not a graph
// property. Whatever is left free can therefore also be fixed at its captured
// size without contradicting anything: which ones are fixed, and in which
// order, is the caller's policy.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_GGML_TRANSFORMS_SHAPESOLVER_H
#define HIP_DIALECT_GGML_TRANSFORMS_SHAPESOLVER_H

#include "hip/Dialect/Ggml/IR/GgmlShapeArithmetic.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/StringSaver.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir::ggml {

class ShapeSolver {
public:
  using Expr = shape_expr::Expr;
  /// A product of extents. An equation over products is linear once all but
  /// one factor of each are numbers.
  using Product = SmallVector<Expr, 2>;

  /// Where an unknown comes from, which decides which one an equation
  /// eliminates: a view's start before its length, both before a product of
  /// unknowns named as one, and all before an input's extent, the size the
  /// request makes.
  enum class Origin { Start, Extent, Product, Input };

  /// `arithmetic` multiplies the products the module declares.
  explicit ShapeSolver(const shape_expr::Arithmetic &arithmetic)
      : arithmetic(arithmetic), resolving(arithmetic), multiplying(arithmetic),
        saver(allocator) {}

  /// The unknown `name`, which the capture saw at `value`. Declaring it again
  /// returns the same unknown.
  Expr declare(StringRef name, int64_t value, Origin origin);
  /// Declares `product` an unknown whose value is that of `a` times `b`'s.
  void declareProduct(StringRef product, StringRef a, StringRef b);
  /// Says that the unknown `name` is made of `parts` alone: a product
  /// (Origin::Product) of its factors (an image's columns and rows of
  /// patches), a quotient of its dividend (an image's width in patches). It
  /// is decided by the request while they all are, and `pin` leaves it to
  /// them.
  void declareMadeOf(StringRef name, ArrayRef<Expr> parts);
  bool isDeclared(StringRef name) const { return unknowns.count(name); }
  /// The declared unknown `name`, named by the solver's own copy of it.
  Expr symbolOf(StringRef name) const {
    return shape_expr::symbol(unknowns.find(name)->first());
  }
  /// The factors of the declared product `product`.
  std::optional<std::pair<StringRef, StringRef>>
  factorsOf(StringRef product) const {
    auto found = products.find(product);
    if (found == products.end())
      return std::nullopt;
    return found->second;
  }
  std::optional<int64_t> valueOf(StringRef name) const;

  /// `expression` at the sizes the capture saw.
  FailureOr<int64_t> evaluate(const Expr &expression) const;
  /// `expression` in the unknowns still free.
  Expr resolve(const Expr &expression) const;
  bool isFree(StringRef name) const;

  /// Learns that `lhs` is `rhs`. Fails, saying why in `reason`, when the two
  /// differ at the captured sizes.
  LogicalResult equate(const Expr &lhs, const Expr &rhs, std::string &reason);
  /// Learns that the sum of the products `lhs` is that of `rhs`: now, where
  /// that is linear in the unknowns, or once it is.
  LogicalResult equate(ArrayRef<Product> lhs, ArrayRef<Product> rhs,
                       std::string &reason);

  /// Forgets the equations not yet linear: whoever made them makes them
  /// again, in what is known by then.
  void clearPending() { pending.clear(); }

  /// Whether anything has been learnt since the last call.
  bool takeChanged() {
    const bool was = changed;
    changed = false;
    return was;
  }

  /// Pins each unknown of `origin` at its captured size, in the order they
  /// were declared - each pinned may make an equation linear that decides
  /// the next. Only those captured at zero, if `zeroOnly`; only those still
  /// made of unknowns other than inputs' (not decided by the request), if
  /// `undecidedOnly` - what is made of inputs alone (declareMadeOf) is
  /// decided by them.
  /// One already a number is left. Whether anything was learnt.
  bool pin(Origin origin, bool zeroOnly, bool undecidedOnly);
  /// Pins each unknown of `origin` still free (solved in no others, nor a
  /// declared product its factors make) at its captured size. Whether
  /// anything was learnt.
  bool pinFree(Origin origin);
  /// Pins `name` at its captured size. Whether anything was learnt.
  bool fix(StringRef name);
  /// For an equation still not linear whose products of inputs equal a
  /// number (a head's width times the heads, a row's width), fixes those
  /// inputs at their captured sizes: they could vary only together and
  /// inversely, as no size a request makes does. Whether any was.
  bool fixInputProducts();

  /// The sum of `products` in the unknowns still free, or nullopt while one
  /// is not affine.
  std::optional<Expr> linearize(ArrayRef<Product> products) const;

  /// The free unknowns of `origin`, in the order they were declared.
  SmallVector<StringRef> getFree(Origin origin) const;

private:
  struct Unknown {
    int64_t value = 0;
    Origin origin = Origin::Input;
    unsigned ordinal = 0;
  };
  struct Pending {
    SmallVector<Product, 2> lhs;
    SmallVector<Product, 2> rhs;
  };

  /// Whether `name` is a declared product.
  bool isProductName(StringRef name) const;
  /// Whether the request decides the unknown `name`: whether it is an
  /// input's extent, made of such alone (declareMadeOf), or solved in such.
  /// `seen` holds the unknowns being asked about: one made of itself is not.
  bool isDecided(StringRef name, SmallVectorImpl<StringRef> &seen) const;
  /// Eliminates an unknown of `difference` = 0. Whether one was.
  bool eliminate(const Expr &difference);
  /// Replaces `name` by `value` everywhere it was solved in.
  void substitute(StringRef name, const Expr &value);
  /// Retries the equations not yet linear.
  void retryPending();

  shape_expr::Arithmetic arithmetic;
  /// Scratch arithmetic for `resolve` and `linearize`, which run often
  /// enough that copying `arithmetic` each time shows.
  mutable shape_expr::Arithmetic resolving;
  mutable shape_expr::Arithmetic multiplying;
  llvm::BumpPtrAllocator allocator;
  llvm::StringSaver saver;
  llvm::StringMap<Unknown> unknowns;
  SmallVector<StringRef> order;
  /// Declared products: by product, its factors.
  DenseMap<StringRef, std::pair<StringRef, StringRef>> products;
  /// What unknowns are made of alone (declareMadeOf).
  llvm::StringMap<SmallVector<Expr, 2>> madeOf;
  /// Each eliminated unknown in the free ones.
  llvm::StringMap<Expr> solved;
  std::vector<Pending> pending;
  bool changed = false;
  /// Substitutions made, and how many there were when the pending equations
  /// were last retried: until one more, none of them can have become linear.
  uint64_t substitutions = 0;
  uint64_t retriedAt = ~uint64_t(0);
};

} // namespace mlir::ggml

#endif // HIP_DIALECT_GGML_TRANSFORMS_SHAPESOLVER_H
