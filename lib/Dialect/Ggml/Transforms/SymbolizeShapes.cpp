/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- SymbolizeShapes.cpp - Recover request-dependent extents ----------===//
//
// GGML records the value a dimension had, not the expression that produced it,
// so a captured graph arrives with one request size already substituted in.
// This pass puts the expressions back.
//
// Every size the graph does not fix is an unknown: each extent of a runtime
// input the module declares a symbol at, each length and start of a view, and
// each extent whoever built the graph chose. The operations' shape rules carry
// their operands' extents to their results'; what the operations require -
// two extents being one, a reshape keeping its elements, a view ending where
// its source does when it did in the capture - is equations among the
// unknowns, which ShapeSolver eliminates. Derivation and elimination
// alternate until nothing new is learnt. A view's start or length that
// nothing decides is then fixed at what the capture saw - a start at its
// source's beginning first, then lengths, then the other starts - and each
// one fixed may decide others. A
// product of two unknowns a rule makes is an unknown of its own until its
// factors are numbers. What is left free is what the request makes: the
// inputs' symbols. One size is taken from how llama.cpp builds its graphs
// rather than derived: a count of the states a step keeps per token, which
// it makes min(tokens, slots), is the step's tokens where the capture saw
// the two equal (StepStates).
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Ggml/Transforms/Passes.h"
#include "hip/Dialect/Ggml/Transforms/ShapeSolver.h"

#include "hip/Dialect/Ggml/IR/GgmlLayout.h"
#include "hip/Dialect/Ggml/IR/GgmlOps.h"
#include "hip/Dialect/Ggml/IR/GgmlProvenance.h"
#include "hip/Dialect/Ggml/IR/GgmlShapeArithmetic.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mlir {
namespace ggml {

#define GEN_PASS_DEF_GGMLSYMBOLIZESHAPESPASS
#include "hip/Dialect/Ggml/Transforms/Passes.h.inc"

namespace {

using namespace mlir::ggml::shape_expr;
using Origin = ShapeSolver::Origin;
using Product = ShapeSolver::Product;

//===----------------------------------------------------------------------===//
// Reading the captured graph
//===----------------------------------------------------------------------===//

/// Four constants the capture observed, or nullopt when any of them varies.
///
/// The pass runs on a module straight from the capture, where every extent,
/// stride, and offset is the one number that request produced. Finding an
/// expression here means the pass has already run, and nothing to observe.
std::optional<SmallVector<int64_t, kGgmlRank>>
getConstants(ArrayRef<Attribute> expressions) {
  if (expressions.size() != kGgmlRank)
    return std::nullopt;
  SmallVector<int64_t, kGgmlRank> observed;
  for (Attribute entry : expressions) {
    std::optional<int64_t> constant = getShapeExprConstant(entry);
    if (!constant)
      return std::nullopt;
    observed.push_back(*constant);
  }
  return observed;
}

/// The extents the capture observed for `value`, innermost first.
std::optional<SmallVector<int64_t, kGgmlRank>> getObservedExtents(Value value) {
  return getConstants(getGgmlExtents(value));
}

/// The byte strides the capture observed for `value`, in the same order.
std::optional<SmallVector<int64_t, kGgmlRank>> getObservedStrides(Value value) {
  return getConstants(getGgmlStrides(value));
}

//===----------------------------------------------------------------------===//
// Derivation
//===----------------------------------------------------------------------===//

/// What has been derived for one value.
struct Derived {
  Shape shape;
  /// The byte strides, or nullopt while no affine expression holds them (two
  /// unknown extents multiplied).
  std::optional<Shape> strides;
  /// Where it begins in its root's storage, in bytes, likewise.
  std::optional<Expr> storageOffset;
  /// Dimensions whose stride no dense layout fixes (denseStrides).
  unsigned freeStrides = 0;
};

/// That the sum of products `big` is at least that of `small` at every size:
/// a view lies inside its source.
struct AtLeast {
  SmallVector<Product, 2> big;
  SmallVector<Product, 2> small;
};

/// Whether `value` lies in memory kept across steps (a cache, a recurrent
/// state): an entry argument the module says is state. Its size is what it
/// was made to hold, not what a request makes, so a view that read it to its
/// end - a reserved graph's window over the whole cache - says nothing of the
/// request.
bool isKept(Value value) {
  auto argument = dyn_cast_or_null<BlockArgument>(getStorageRoot(value));
  if (!argument)
    return false;
  auto function = dyn_cast<func::FuncOp>(argument.getOwner()->getParentOp());
  auto kind = function ? function.getArgAttrOfType<StringAttr>(
                             argument.getArgNumber(), "ggml.io_kind")
                       : StringAttr();
  return kind && kind.getValue() == "state";
}

/// The GGML slot each SSA operand of `op` fills.
///
/// An operation with optional operands carries only the ones it was given, so
/// a slot is the declared operand group rather than the position: a soft max
/// without a mask has its sinks at SSA operand one and at GGML slot two. The
/// segment sizes say which group each operand belongs to. Where there are none
/// every operand is required, or the one optional is last, and the two orders
/// coincide.
std::optional<SmallVector<int64_t>> operandSlots(Operation *op) {
  SmallVector<int64_t> slots;
  if (op->hasTrait<OpTrait::AttrSizedOperandSegments>()) {
    // The trait's own verifier requires these, and requires them to account
    // for every operand, so they are read rather than checked again.
    std::optional<Attribute> segments =
        op->getInherentAttr("operandSegmentSizes");
    auto sizes =
        segments ? dyn_cast_or_null<DenseI32ArrayAttr>(*segments) : nullptr;
    if (!sizes)
      return std::nullopt;
    for (auto [group, count] : llvm::enumerate(sizes.asArrayRef()))
      slots.append(count, static_cast<int64_t>(group));
    return slots;
  }
  for (unsigned index : llvm::seq<unsigned>(op->getNumOperands()))
    slots.push_back(index);
  return slots;
}

class Symbolizer {
public:
  /// `open`: the CONTs whose extents are left to what reads them
  /// (redrawOpen), the others redrawn as reshapes are; null, all of them.
  Symbolizer(func::FuncOp function,
             const llvm::DenseSet<Operation *> *open = nullptr)
      : function(function), open(open) {}

  LogicalResult run();
  /// The CONTs whose extents what reads them decides, given them all open:
  /// the rounds run while they teach something, nothing pinned.
  llvm::DenseSet<Operation *> probeDecidedOpen();

private:
  class Derivation;

  /// Where a declared symbol enters, by the value's GGML name: `scale` times
  /// the symbol, plus `bias`, at `dimension`, or, at kOffsetDimension, where
  /// the view begins.
  struct DeclaredSeed {
    StringRef input;
    unsigned dimension = 0;
    int64_t scale = 1;
    StringRef name;
    int64_t bias = 0;
  };
  static constexpr unsigned kOffsetDimension = 4;

  /// A view's walk: its extents and strides, whether those strides are not
  /// affine yet, and where it begins.
  struct ViewWalk {
    Walk walk;
    bool stridesPending = false;
    std::optional<Expr> offset;
  };

  /// Reads `ggml.symbols`.
  LogicalResult readDeclarations();
  /// Learns what each declared symbol was worth in the capture, from where it
  /// enters, and declares it to the solver.
  LogicalResult learnSymbolValues();

  /// One round: every value derived from the solver's current knowledge, and
  /// every requirement met on the way handed to it.
  LogicalResult deriveAll();
  LogicalResult deriveArgument(BlockArgument argument);
  LogicalResult deriveNode(Operation *op);

  /// Records a value's derivation, its strides the dense ones of its extents
  /// unless given.
  LogicalResult record(Value value, Shape shape,
                       std::optional<std::optional<Shape>> strides,
                       std::optional<Expr> storageOffset);

  /// The strides of an entry argument laid out densely in another order than
  /// its dimensions': dense strides of its extents taken in stride order.
  /// Empty when it is dense in its own order, or no permutation of a dense
  /// layout.
  std::optional<Shape> permutedDenseStrides(BlockArgument argument,
                                            const Shape &shape);

  /// The dense strides of `shape`; `free` gets the dimensions whose stride
  /// is no affine expression and does not matter.
  Shape denseStrides(const Shape &shape, BlockLayout layout,
                     unsigned *free = nullptr);

  /// Recovers the symbols in a reinterpreted shape from the element layout:
  /// by the boundaries of declared products where there are any, unless
  /// `byMatching` - matching whole source extents alone.
  std::optional<Shape> relayout(const Shape &source, ArrayRef<int64_t> observed,
                                SmallVectorImpl<unsigned> &unmatchedExtents,
                                bool byMatching = false);

  /// The same for a graph of declared products (an image's), where a
  /// boundary may also fall inside a source extent - splitting an image's
  /// columns in two, or its blocks into columns and rows: each result
  /// boundary is a source boundary, or one times the one factor of the next
  /// source extent it reaches.
  std::optional<Shape> relayoutByBoundaries(const Shape &source,
                                            ArrayRef<int64_t> observed);

  /// The scaled symbols an observed number is a multiple of.
  SmallVector<Expr, 2> multiplesOf(int64_t observed);

  /// A reshape's extents: redrawn from its source's where the boundaries
  /// fall alike, else unknowns of their own; either way as many elements.
  std::optional<Shape> redraw(Operation *op, const Shape &source,
                              ArrayRef<int64_t> observed);

  /// A result of `source`'s elements whose boundaries only what reads it
  /// decides (ShapeDerivation::redrawOpen): unknowns of their own, as many
  /// elements as the source, recorded in `openRedraws`.
  std::optional<Shape> redrawOpen(Operation *op, const Shape &source,
                                  ArrayRef<int64_t> observed);
  /// Redraws each open result (redrawOpen) whose unknowns nothing decided
  /// from its source, as `redraw` does. Whether anything was learnt.
  bool redrawOpenDefaults();

  /// A view's walk of its source (`op`'s operand).
  std::optional<ViewWalk> walkView(Operation *op, ArrayRef<int64_t> extents,
                                   ArrayRef<int64_t> strides,
                                   BlockLayout layout);
  /// Its dimensions each stepping along a source dimension, or along several
  /// lying end to end.
  std::optional<ViewWalk>
  walkAlong(Operation *op, const Derived &source, ArrayRef<int64_t> size,
            ArrayRef<int64_t> step, ArrayRef<int64_t> extents,
            ArrayRef<int64_t> strides, int64_t relative, BlockLayout layout);
  /// Its elements as a run of its source's.
  ViewWalk walkFlat(Operation *op, const Derived &source,
                    ArrayRef<int64_t> size, ArrayRef<int64_t> step,
                    ArrayRef<int64_t> extents, ArrayRef<int64_t> strides,
                    int64_t relative, BlockLayout layout);

  /// The name of the unknown `op` holds as its `role`'s `index`th.
  std::string unknownName(Operation *op, char role, unsigned index) const;
  /// The unknown `op` holds as its `role`'s `index`th, captured at `value`.
  Expr unknown(Operation *op, char role, unsigned index, int64_t value,
               Origin origin);
  /// An extent `op` chose: a number of one or none, else an unknown.
  Expr choose(Operation *op, char role, unsigned index, int64_t value);

  /// `a` times `b`, two unknowns multiplied named as one unknown of its own
  /// (Origin::Product) equal to them: the same product wherever and whenever
  /// it is met, and never one name for two. Recorded in `mergedProducts` when
  /// `merged`.
  std::optional<Expr> nameProduct(Operation *op, const Expr &a, const Expr &b,
                                  bool merged);
  /// `dividend` over `divisor` where that is no affine expression (a
  /// convolution's windows over a varying width): an extent the request makes
  /// of its own, the divisor times it the dividend - which holds where the
  /// capture's dividend is a multiple of the divisor, and a request whose is
  /// not fails the guard. Recorded in `quotients`.
  std::optional<Expr> nameQuotient(Operation *op, const Expr &dividend,
                                   int64_t divisor);
  /// Result extents `dimension` and the next of a reshape that are a merged
  /// product of the source (mergedProducts), split back: its factors, the
  /// first innermost. A source extent the graph has yet to make one (an
  /// image's tokens counted by its positions) is one where it splits exactly
  /// as the product was made, its factors captured as the two result extents.
  std::optional<std::pair<Expr, Expr>> splitExtents(Operation *op,
                                                    const Shape &source,
                                                    ArrayRef<int64_t> observed,
                                                    unsigned dimension);
  /// Result extent `dimension` of a reshape that begins or ends inside a
  /// varying source extent split by a number (an image's columns of patches
  /// as pairs of them, merged two by two): the source extent's rest past that
  /// number - a quotient (nameQuotient) - or its leading part, times the whole
  /// extents between. Only where a varying extent is split, or, if
  /// `whole`, it is one whole source extent.
  std::optional<Expr> piecesOfExtents(Operation *op, const Shape &source,
                                      ArrayRef<int64_t> observed,
                                      unsigned dimension, bool whole = false);
  /// The source of `op` with each extent its operand has as a merged
  /// product (mergedAt) that product's two factors - a fitted grid's patches
  /// as its columns and rows - or nullopt where it has none.
  std::optional<Shape> expandMergedProducts(Operation *op, const Shape &source);
  /// Result extent `dimension` of a reshape that is a run of whole source
  /// extents, two or more of them varying (an image's columns and rows of
  /// patches as its tokens): their product, its unknowns' products named.
  std::optional<Expr> mergedExtents(Operation *op, const Shape &source,
                                    ArrayRef<int64_t> observed,
                                    unsigned dimension);

  /// Hands `lhs` = `rhs` to the solver. A contradiction, which only a wrong
  /// rule makes, is kept to be reported on `op`.
  LogicalResult equate(Operation *op, ArrayRef<Product> lhs,
                       ArrayRef<Product> rhs);

  /// Fixes the inputs `op`'s operands carry, at what the capture saw.
  bool fixInputsOf(Operation *op);

  /// Makes each count of states kept per token still undecided the step's
  /// tokens where the capture saw it so (stepStates).
  void adoptStepTokens();

  /// Two merged products found one (an image's patch tokens and its position
  /// embeddings fitted to them, added): their factors one each, the inner
  /// with the inner, where the capture saw them so. A request whose differ
  /// fails the guard. Whether anything was learnt.
  bool pairMergedProducts();

  /// Gives what is still not affine the numbers the capture saw, inferring,
  /// or says what it is.
  LogicalResult finish();

  /// Recomputes every derived extent at the captured symbol values and requires
  /// it to reproduce what was observed.
  LogicalResult verify();

  /// Replaces the observed constants with the derived expressions.
  void writeBack();

  /// Writes each declared symbol's class and the classes' bounds.
  void writeInferred();

  int64_t at(const Expr &expression) {
    FailureOr<int64_t> value = solver->evaluate(expression);
    if (failed(value)) {
      arithmetic.unresolved("an extent has no captured value");
      return 0;
    }
    return *value;
  }

  InFlightDiagnostic reportOn(Value value);

  func::FuncOp function;
  Arithmetic arithmetic;
  std::unique_ptr<ShapeSolver> solver;
  SmallVector<DeclaredSeed> declaredSeeds;
  /// Declared products: name, factor, factor.
  SmallVector<std::array<StringRef, 3>> declaredProducts;
  /// The declared symbols in the order the module declares them, and what
  /// each was worth.
  SmallVector<StringRef> declaredOrder;
  llvm::StringMap<int64_t> captured;
  bool declaresSymbols = false;
  /// Inferring (`ggml.infer_symbols` on the module), the declared symbols are
  /// guesses: which are one size, and which a number, is written to
  /// `ggml.inferred` rather than the layouts.
  bool inferring = false;

  DenseMap<Operation *, unsigned> ordinals;
  DenseMap<Value, Derived> derived;
  std::vector<AtLeast> bounds;
  /// A view's count of the states a step keeps, one per token of its last:
  /// llama.cpp's rollback snapshots - a gated delta rule's states, a
  /// convolution's windows - of which it writes min(tokens, slots). Nothing
  /// in the graph says which the number it recorded is; equal to the step's
  /// tokens in the capture, and fewer than the slots, it is taken to be
  /// them. (As many as the slots, it is the slots: the views of all of them
  /// reach their ends, which says so.) Rebuilt each round.
  struct StepStates {
    Operation *op;
    Expr count;
    int64_t captured;
    int64_t slots;
    /// The extent of the source it steps along, the tokens among its terms.
    Expr extent;
    /// Where it begins, and what that is in the step's tokens.
    std::optional<std::pair<Expr, Expr>> start;
    /// A window's width: a number its builder chose (a convolution's).
    std::optional<Expr> width;
  };
  std::vector<StepStates> stepStates;
  /// The products of varying extents a reshape merged into one
  /// (mergedExtents): the product's name and its two factors. What a request
  /// makes, not a size the capture fixes: inferring, which classes they join
  /// is written beside the classes (`ggml.inferred_products`).
  struct MergedProduct {
    std::string name;
    Expr a, b;
  };
  std::vector<MergedProduct> mergedProducts;
  /// The result extents a reshape merged (mergedExtents), by value and
  /// dimension: a reshape of that value may split them back.
  DenseMap<std::pair<Value, unsigned>, Expr> mergedAt;
  /// Of each declared product a reshape made of two whole extents (an
  /// image's columns and rows of patches as its tokens), the innermost
  /// factor: what a reshape splitting it back has first, where the two are
  /// alike in the capture (a square image).
  llvm::StringMap<StringRef> innerFactors;
  /// The unknowns nameQuotient made.
  llvm::StringSet<> quotients;
  /// The results redrawOpen left to their readers, in the order derived:
  /// their unknowns and what they were derived from.
  struct OpenRedraw {
    Shape source;
    SmallVector<int64_t, kGgmlRank> observed;
    Shape unknowns;
  };
  llvm::MapVector<Operation *, OpenRedraw> openRedraws;
  const llvm::DenseSet<Operation *> *open = nullptr;
  /// The first operation a round could not derive, and why.
  Operation *stuck = nullptr;
  std::string stuckReason;
  /// The first contradiction met, and where.
  Operation *contradicted = nullptr;
  std::string contradiction;
};

/// What a shape rule reads and produces, for one operation.
class Symbolizer::Derivation final : public ShapeDerivation {
public:
  Derivation(Symbolizer &owner, Operation *op,
             const DenseMap<int64_t, const Derived *> &operands,
             const DenseMap<int64_t, Value> &values, ArrayRef<int64_t> observed,
             ArrayRef<int64_t> observedStrides, BlockLayout layout)
      : owner(owner), op(op), operands(operands), values(values),
        observed(observed), observedStrides(observedStrides), layout(layout) {}

  const Shape &operandShape(int64_t slot) const override {
    static const Shape empty;
    auto entry = operands.find(slot);
    return entry == operands.end() ? empty : entry->second->shape;
  }
  const Shape &operandStrides(int64_t slot) const override {
    static const Shape empty;
    auto entry = operands.find(slot);
    if (entry == operands.end())
      return empty;
    if (entry->second->strides)
      return *entry->second->strides;
    // Not affine yet: the numbers the capture saw stand in, and what is made
    // of them is not affine either.
    stridesPending = true;
    Shape &standIn = standIns[slot];
    standIn.clear();
    if (std::optional<SmallVector<int64_t, kGgmlRank>> seen =
            getObservedStrides(values.lookup(slot)))
      for (int64_t stride : *seen)
        standIn.push_back(constant(stride));
    return standIn;
  }
  bool hasOperand(int64_t slot) const override {
    return operands.count(slot) != 0;
  }
  ArrayRef<int64_t> observedResultExtents() const override { return observed; }
  std::optional<Shape> redrawOpen(const Shape &source,
                                  ArrayRef<int64_t> extents) override {
    if (owner.open && !owner.open->contains(op))
      return relayout(source, extents);
    return owner.redrawOpen(op, source, extents);
  }
  std::optional<SmallVector<int64_t, 4>>
  observedOperandExtents(int64_t slot) const override {
    std::optional<SmallVector<int64_t, kGgmlRank>> seen =
        getObservedExtents(values.lookup(slot));
    if (!seen)
      return std::nullopt;
    return SmallVector<int64_t, 4>(seen->begin(), seen->end());
  }
  ArrayRef<int64_t> observedResultStrides() const override {
    return observedStrides;
  }
  std::optional<Shape> relayout(const Shape &source,
                                ArrayRef<int64_t> extents) override {
    // Redrawing compares what products are; it names none.
    auto named = std::exchange(owner.arithmetic.unknownProduct, nullptr);
    auto quotient = std::exchange(owner.arithmetic.unknownQuotient, nullptr);
    std::optional<Shape> redrawn = owner.redraw(op, source, extents);
    owner.arithmetic.unknownProduct = std::move(named);
    owner.arithmetic.unknownQuotient = std::move(quotient);
    return redrawn;
  }
  std::optional<Walk> recoverWalk(const Shape &, const Shape &,
                                  ArrayRef<int64_t> extents,
                                  ArrayRef<int64_t> strides) override {
    auto named = std::exchange(owner.arithmetic.unknownProduct, nullptr);
    auto quotient = std::exchange(owner.arithmetic.unknownQuotient, nullptr);
    std::optional<ViewWalk> walked =
        owner.walkView(op, extents, strides, layout);
    owner.arithmetic.unknownProduct = std::move(named);
    owner.arithmetic.unknownQuotient = std::move(quotient);
    if (!walked)
      return std::nullopt;
    stridesPending = stridesPending || walked->stridesPending;
    viewOffset = walked->offset;
    return std::move(walked->walk);
  }
  Expr chosenExtent(unsigned dimension) override {
    return owner.choose(op, 'x', dimension,
                        dimension < observed.size() ? observed[dimension] : 1);
  }
  Arithmetic &arithmetic() override { return owner.arithmetic; }
  void setResultShape(Shape value) override { shape = std::move(value); }
  void setResultStrides(Shape value) override { strides = std::move(value); }

  Shape shape;
  std::optional<Shape> strides;
  mutable bool stridesPending = false;
  std::optional<Expr> viewOffset;

private:
  Symbolizer &owner;
  Operation *op;
  const DenseMap<int64_t, const Derived *> &operands;
  const DenseMap<int64_t, Value> &values;
  ArrayRef<int64_t> observed;
  ArrayRef<int64_t> observedStrides;
  BlockLayout layout;
  mutable DenseMap<int64_t, Shape> standIns;
};

InFlightDiagnostic Symbolizer::reportOn(Value value) {
  if (Operation *producer = value.getDefiningOp())
    return producer->emitOpError();
  return function.emitOpError()
         << "entry argument " << cast<BlockArgument>(value).getArgNumber()
         << ": ";
}

//===----------------------------------------------------------------------===//
// What the module declares
//===----------------------------------------------------------------------===//

LogicalResult Symbolizer::readDeclarations() {
  // The module says which dimensions a request varies (`ggml.symbols`), and
  // at which runtime inputs each enters.
  auto module = function->getParentOfType<ModuleOp>();
  if (!module)
    return success();
  inferring = module->hasAttr("ggml.infer_symbols");
  auto symbols = module->getAttrOfType<ArrayAttr>("ggml.symbols");
  if (!symbols)
    return success();
  declaresSymbols = true;
  for (Attribute entry : symbols) {
    auto described = dyn_cast<DictionaryAttr>(entry);
    auto name = described ? described.getAs<StringAttr>("name") : StringAttr();
    if (!name || name.getValue().empty())
      return function.emitOpError("a declared symbol has no name");
    declaredOrder.push_back(name.getValue());
    if (auto factors = described.getAs<ArrayAttr>("product")) {
      auto a =
          factors.size() == 2 ? dyn_cast<StringAttr>(factors[0]) : StringAttr();
      auto b =
          factors.size() == 2 ? dyn_cast<StringAttr>(factors[1]) : StringAttr();
      if (!a || !b)
        return function.emitOpError("symbol '")
               << name.getValue() << "' is a product of two named symbols";
      arithmetic.declareProduct(name.getValue(), a.getValue(), b.getValue());
      declaredProducts.push_back({name.getValue(), a.getValue(), b.getValue()});
    }
    // Where it enters: `input` (at `dimension`, `scale` times it), and any
    // more such places in `inputs`.
    SmallVector<DictionaryAttr> places{described};
    if (auto more = described.getAs<ArrayAttr>("inputs"))
      for (Attribute place : more) {
        auto dictionary = dyn_cast<DictionaryAttr>(place);
        if (!dictionary || !dictionary.getAs<StringAttr>("input"))
          return function.emitOpError("symbol '")
                 << name.getValue()
                 << "' lists an input it enters at without a name";
        places.push_back(dictionary);
      }
    for (DictionaryAttr place : places) {
      auto input = place.getAs<StringAttr>("input");
      if (!input)
        continue;
      auto dimension = place.getAs<IntegerAttr>("dimension");
      auto scale = place.getAs<IntegerAttr>("scale");
      auto bias = place.getAs<IntegerAttr>("offset");
      if (!dimension || dimension.getInt() < 0 ||
          dimension.getInt() > kOffsetDimension ||
          (scale && scale.getInt() <= 0))
        return function.emitOpError("symbol '")
               << name.getValue()
               << "' enters at a dimension and a positive scale";
      declaredSeeds.push_back({input.getValue(),
                               static_cast<unsigned>(dimension.getInt()),
                               scale ? scale.getInt() : 1, name.getValue(),
                               bias ? bias.getInt() : 0});
    }
  }
  return success();
}

LogicalResult Symbolizer::learnSymbolValues() {
  // Runtime inputs are where a request size enters the graph, so they are
  // the evidence of what each symbol was worth.
  Block &entry = function.getBody().front();
  for (BlockArgument argument : entry.getArguments()) {
    std::optional<SmallVector<int64_t, kGgmlRank>> observed =
        getObservedExtents(argument);
    auto source = function.getArgAttrOfType<StringAttr>(argument.getArgNumber(),
                                                        "ggml.source_name");
    if (!observed || !source)
      continue;
    for (const DeclaredSeed &seed : declaredSeeds) {
      if (seed.input != source.getValue() || seed.dimension == kOffsetDimension)
        continue;
      const int64_t extent = (*observed)[seed.dimension];
      if ((extent - seed.bias) % seed.scale != 0)
        return function.emitOpError()
               << "input '" << source.getValue() << "' holds " << extent
               << " at dimension " << seed.dimension << ", not a multiple of "
               << seed.scale << " " << seed.name;
      const int64_t value = (extent - seed.bias) / seed.scale;
      auto [existing, inserted] = captured.try_emplace(seed.name, value);
      if (!inserted && existing->second != value)
        return function.emitOpError()
               << "runtime inputs disagree on '" << seed.name
               << "': " << existing->second << " and " << value << " (argument "
               << argument.getArgNumber() << ")";
    }
  }
  // A symbol the module declares at a value the graph computes (a view whose
  // extents or start its caller chose) was worth what that value had.
  WalkResult walked = function.walk([&](Operation *op) {
    auto source = op->getAttrOfType<StringAttr>("ggml.source_name");
    if (!source || op->getNumResults() != 1)
      return WalkResult::advance();
    Value result = op->getResult(0);
    for (const DeclaredSeed &seed : declaredSeeds) {
      if (seed.input != source.getValue())
        continue;
      std::optional<int64_t> seen;
      if (seed.dimension == kOffsetDimension) {
        seen = getStorageOffset(result);
      } else if (std::optional<SmallVector<int64_t, kGgmlRank>> observed =
                     getObservedExtents(result)) {
        seen = (*observed)[seed.dimension];
      }
      if (!seen || (*seen - seed.bias) % seed.scale != 0) {
        op->emitOpError() << "holds " << seen.value_or(-1) << " at dimension "
                          << seed.dimension << ", not a multiple of "
                          << seed.scale << " " << seed.name;
        return WalkResult::interrupt();
      }
      const int64_t value = (*seen - seed.bias) / seed.scale;
      auto [existing, inserted] = captured.try_emplace(seed.name, value);
      if (!inserted && existing->second != value) {
        op->emitOpError() << "holds " << *seen << " at dimension "
                          << seed.dimension << ", which is not " << seed.scale
                          << " " << seed.name;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (walked.wasInterrupted())
    return failure();

  // A product is worth its factors' product, whether or not an input carries
  // it, and one seen on its own must agree. A factor no input carries is what
  // the product seen leaves of the other (a sequence's tokens: the step's
  // over its sequences).
  const auto lookup = [&](StringRef name) -> std::optional<int64_t> {
    auto found = captured.find(name);
    if (found == captured.end())
      return std::nullopt;
    return found->second;
  };
  for (const auto &[product, a, b] : declaredProducts) {
    std::optional<int64_t> left = lookup(a), right = lookup(b);
    const std::optional<int64_t> whole = lookup(product);
    for (auto [known, unknown, name] :
         {std::tuple{left, &right, b}, std::tuple{right, &left, a}})
      if (known && !*unknown && whole && *known > 0 && *whole % *known == 0) {
        *unknown = *whole / *known;
        captured[name] = **unknown;
      }
    if (!left || !right)
      return function.emitOpError()
             << "no runtime input carries '" << (left ? b : a)
             << "', a factor of '" << product << "'";
    if (whole && *whole != *left * *right)
      return function.emitOpError() << "'" << product << "' was " << *whole
                                    << ", its factors make " << *left * *right;
    captured[product] = *left * *right;
  }

  // A graph the request does not reach has nothing to symbolize, and says so
  // by declaring no symbols; every extent in it is already the number it is.
  // A graph that declares one and never places it is the contradiction.
  if (captured.empty() && (!declaresSymbols || !declaredOrder.empty())) {
    return function.emitOpError()
           << "no runtime input declares a request-dependent extent; nothing "
              "to symbolize";
  }

  solver = std::make_unique<ShapeSolver>(Arithmetic());
  for (const auto &[product, a, b] : declaredProducts)
    solver->declareProduct(product, a, b);
  for (StringRef name : declaredOrder)
    if (std::optional<int64_t> value = lookup(name))
      solver->declare(name, *value, Origin::Input);
  unsigned ordinal = 0;
  function.walk([&](Operation *op) { ordinals[op] = ordinal++; });
  return success();
}

//===----------------------------------------------------------------------===//
// One round
//===----------------------------------------------------------------------===//

LogicalResult Symbolizer::deriveAll() {
  derived.clear();
  bounds.clear();
  stepStates.clear();
  solver->clearPending();
  stuck = nullptr;
  stuckReason.clear();
  for (BlockArgument argument : function.getBody().front().getArguments())
    if (failed(deriveArgument(argument)))
      return failure();
  // Operations are emitted in execution order, so one walk in IR order sees
  // every operand already derived, or not derivable this round.
  WalkResult walked = function.walk([&](Operation *op) {
    if (!isa_and_nonnull<GgmlDialect>(op->getDialect()) ||
        llvm::any_of(op->getOperands(),
                     [&](Value operand) { return !derived.count(operand); }))
      return WalkResult::advance();
    return failed(deriveNode(op)) ? WalkResult::interrupt()
                                  : WalkResult::advance();
  });
  return failure(walked.wasInterrupted());
}

LogicalResult Symbolizer::deriveArgument(BlockArgument argument) {
  std::optional<SmallVector<int64_t, kGgmlRank>> observed =
      getObservedExtents(argument);
  // Arguments the GGML frontend did not describe, such as an inserted context
  // handle, carry no extents.
  if (!observed)
    return success();
  Shape shape;
  for (int64_t extent : *observed)
    shape.push_back(constant(extent));
  // The symbols the module says enter here.
  if (auto source = function.getArgAttrOfType<StringAttr>(
          argument.getArgNumber(), "ggml.source_name"))
    for (const DeclaredSeed &seed : declaredSeeds)
      if (seed.input == source.getValue() && seed.dimension != kOffsetDimension)
        shape[seed.dimension] =
            arithmetic.add(arithmetic.scale(symbol(seed.name), seed.scale),
                           constant(seed.bias));
  // A copy the scheduler made of a permuted view keeps the view's layout
  // (`ggml_dup_tensor_layout`): dense, in another order.
  std::optional<std::optional<Shape>> strides;
  if (std::optional<Shape> permuted = permutedDenseStrides(argument, shape))
    strides = std::move(permuted);
  return record(argument, std::move(shape), std::move(strides), constant(0));
}

LogicalResult Symbolizer::record(Value value, Shape shape,
                                 std::optional<std::optional<Shape>> strides,
                                 std::optional<Expr> storageOffset) {
  std::optional<BlockLayout> layout = getStorageLayout(value);
  if (!layout)
    return reportOn(value) << "has no known GGML block layout";

  // In what is known now.
  for (Expr &extent : shape)
    extent = solver->resolve(extent);
  Derived description{std::move(shape), std::nullopt, std::nullopt, 0};
  if (storageOffset)
    description.storageOffset = solver->resolve(*storageOffset);
  if (strides) {
    if (*strides) {
      description.strides.emplace();
      for (const Expr &stride : **strides)
        description.strides->push_back(solver->resolve(stride));
    }
  } else {
    arithmetic.clearFailure();
    unsigned free = 0;
    Shape dense = denseStrides(description.shape, *layout, &free);
    if (!arithmetic.hasFailure()) {
      description.strides = std::move(dense);
      description.freeStrides = free;
    }
    arithmetic.clearFailure();
  }
  derived[value] = std::move(description);
  return success();
}

LogicalResult Symbolizer::deriveNode(Operation *op) {
  if (op->getNumResults() != 1)
    return op->emitOpError() << "expects exactly one result to derive";
  Value result = op->getResult(0);

  std::optional<SmallVector<int64_t>> slots = operandSlots(op);
  if (!slots)
    return op->emitOpError() << "has no operand segment sizes to read";
  DenseMap<int64_t, const Derived *> operands;
  DenseMap<int64_t, Value> values;
  for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
    operands[(*slots)[index]] = &derived.find(operand)->second;
    values[(*slots)[index]] = operand;
  }

  std::optional<SmallVector<int64_t, kGgmlRank>> observed =
      getObservedExtents(result);
  std::optional<SmallVector<int64_t, kGgmlRank>> observedStrides =
      getObservedStrides(result);
  if (!observed || !observedStrides)
    return op->emitOpError() << "requires a rank-4 `ggml.ne` and `ggml.nb`";
  // An operation with no rule is refused rather than left at whatever extents
  // the capture observed.
  auto rule = dyn_cast<GgmlShapeRule>(op);
  if (!rule)
    return op->emitOpError() << "has no shape rule";
  const auto reportContradiction = [&]() -> LogicalResult {
    return contradicted->emitOpError()
           << "cannot hold what the capture saw: " << contradiction;
  };

  // What the operation requires of its operands.
  class Requirements final : public ShapeConstraints {
  public:
    void equate(int64_t slot, unsigned dimension, int64_t otherSlot,
                unsigned otherDimension) override {
      pairs.push_back({slot, dimension, otherSlot, otherDimension});
    }
    void equateElements(int64_t slot, int64_t otherSlot) override {
      elements.push_back({slot, otherSlot});
    }
    void repeatInto(int64_t slot, unsigned dimension, int64_t otherSlot,
                    unsigned otherDimension) override {
      repeats.push_back({slot, dimension, otherSlot, otherDimension});
    }
    SmallVector<std::tuple<int64_t, unsigned, int64_t, unsigned>> pairs;
    SmallVector<std::tuple<int64_t, unsigned, int64_t, unsigned>> repeats;
    SmallVector<std::pair<int64_t, int64_t>> elements;
  } requirements;
  rule.constrainOperands(requirements);
  for (auto [slot, otherSlot] : requirements.elements) {
    auto a = operands.find(slot), b = operands.find(otherSlot);
    if (a == operands.end() || b == operands.end())
      continue;
    if (failed(equate(
            op, {Product(a->second->shape.begin(), a->second->shape.end())},
            {Product(b->second->shape.begin(), b->second->shape.end())})))
      return reportContradiction();
  }
  for (auto [slot, dimension, otherSlot, otherDimension] : requirements.pairs) {
    auto a = operands.find(slot), b = operands.find(otherSlot);
    if (a == operands.end() || b == operands.end() || dimension >= kGgmlRank ||
        otherDimension >= kGgmlRank)
      continue;
    if (failed(equate(op, {Product{a->second->shape[dimension]}},
                      {Product{b->second->shape[otherDimension]}})))
      return reportContradiction();
  }

  // What is repeated into one element is one element.
  for (auto [slot, dimension, otherSlot, otherDimension] :
       requirements.repeats) {
    auto a = operands.find(slot), b = operands.find(otherSlot);
    if (a == operands.end() || b == operands.end() || dimension >= kGgmlRank ||
        otherDimension >= kGgmlRank)
      continue;
    const Expr into = solver->resolve(b->second->shape[otherDimension]);
    if (!into.isConstant() || into.offset != 1)
      continue;
    if (failed(equate(op, {Product{a->second->shape[dimension]}},
                      {Product{constant(1)}})))
      return reportContradiction();
  }

  // Its result, from its operands. A rule that cannot say yet - an extent not
  // affine until an unknown is decided - waits for a round that can, and
  // says why only if none does.
  Derivation derivation(*this, op, operands, values, *observed,
                        *observedStrides,
                        getStorageLayout(result).value_or(BlockLayout{4, 1}));
  arithmetic.clearFailure();
  std::string said;
  LogicalResult ruled = success();
  {
    ScopedDiagnosticHandler quiet(op->getContext(), [&](Diagnostic &d) {
      if (said.empty())
        said = d.str();
      return success();
    });
    // A product of two unknowns (a head's width times the heads) is an
    // unknown of its own, equal to it, so that what follows still derives.
    // It is named by its factors: the same product wherever and whenever it
    // is met, and never one name for two.
    arithmetic.unknownProduct = [&](const Expr &a,
                                    const Expr &b) -> std::optional<Expr> {
      return nameProduct(op, a, b, /*merged=*/false);
    };
    arithmetic.unknownQuotient = [&](const Expr &dividend,
                                     int64_t divisor) -> std::optional<Expr> {
      return nameQuotient(op, dividend, divisor);
    };
    ruled = rule.deriveResultShape(derivation);
    arithmetic.unknownProduct = nullptr;
    arithmetic.unknownQuotient = nullptr;
  }
  if (contradicted)
    return reportContradiction();
  if (failed(ruled) || arithmetic.hasFailure()) {
    if (!stuck) {
      stuck = op;
      stuckReason = said.empty() ? arithmetic.getFailure().str() : said;
    }
    arithmetic.clearFailure();
    return success();
  }

  // Where it begins: a view where its walk says, a value sharing its
  // source's storage where that does, anything else at its own start.
  std::optional<Expr> offset = constant(0);
  if (isa<ViewOp>(op)) {
    offset = derivation.viewOffset;
  } else if (Value source = getStorageSource(result)) {
    auto found = derived.find(source);
    offset =
        found == derived.end() ? std::nullopt : found->second.storageOffset;
  }

  // A symbol the module declares at this value (a view whose extents its
  // caller chose) is its extent, or its start, there.
  if (auto source = op->getAttrOfType<StringAttr>("ggml.source_name")) {
    for (const DeclaredSeed &seed : declaredSeeds) {
      if (seed.input != source.getValue())
        continue;
      const Expr declared = arithmetic.add(
          arithmetic.scale(symbol(seed.name), seed.scale), constant(seed.bias));
      std::optional<Expr> at =
          seed.dimension < kGgmlRank
              ? std::optional<Expr>(derivation.shape[seed.dimension])
              : offset;
      if (at && failed(equate(op, {Product{*at}}, {Product{declared}})))
        return reportContradiction();
    }
  }

  // A permutation's strides are its operand's, relabelled: one its operand's
  // dense layout leaves free stays free where it lands. Read before record():
  // inserting the result may grow `derived` and move what `operands` points at.
  unsigned permutedFree = 0;
  auto permute = dyn_cast<PermuteOp>(op);
  if (permute) {
    const unsigned operandFree = operands.find(0)->second->freeStrides;
    for (auto [source, destination] : llvm::enumerate(permute.getAxes()))
      if (operandFree & (1u << source))
        permutedFree |= 1u << cast<IntegerAttr>(destination).getInt();
  }

  std::optional<std::optional<Shape>> strides;
  if (derivation.stridesPending)
    strides = std::optional<Shape>();
  else if (derivation.strides)
    strides = std::move(derivation.strides);
  if (failed(record(result, std::move(derivation.shape), std::move(strides),
                    std::move(offset))))
    return failure();
  if (permute)
    derived[result].freeStrides |= permutedFree;
  return success();
}

std::string Symbolizer::unknownName(Operation *op, char role,
                                    unsigned index) const {
  // `%` is in no name a module declares.
  return "%" + std::to_string(ordinals.lookup(op)) + role +
         std::to_string(index);
}

ShapeSolver::Expr Symbolizer::unknown(Operation *op, char role, unsigned index,
                                      int64_t value, Origin origin) {
  return solver->resolve(
      solver->declare(unknownName(op, role, index), value, origin));
}

std::optional<ShapeSolver::Expr> Symbolizer::nameProduct(Operation *op,
                                                         const Expr &a,
                                                         const Expr &b,
                                                         bool merged) {
  // Of two scaled unknowns (columns of patch pairs, twice over), the
  // numbers times the unknowns' product, which is declared: the solver then
  // multiplies the two wherever they meet, and a product of others solved as
  // scaled ones is the same.
  std::optional<std::pair<StringRef, int64_t>> x = a.getSingleTerm();
  std::optional<std::pair<StringRef, int64_t>> y = b.getSingleTerm();
  const bool scaledUnknowns = x && y && a.offset == 0 && b.offset == 0;
  if (scaledUnknowns && (x->second != 1 || y->second != 1)) {
    std::optional<Expr> bare =
        nameProduct(op, symbol(x->first), symbol(y->first), merged);
    if (!bare)
      return std::nullopt;
    Arithmetic local;
    const Expr scaled = local.scale(*bare, x->second * y->second);
    if (local.hasFailure())
      return std::nullopt;
    return scaled;
  }
  FailureOr<int64_t> left = solver->evaluate(a);
  FailureOr<int64_t> right = solver->evaluate(b);
  int64_t value = 0;
  if (failed(left) || failed(right) || llvm::MulOverflow(*left, *right, value))
    return std::nullopt;
  const auto describe = [](const Expr &expression) {
    std::string text = std::to_string(expression.offset);
    for (const auto &[name, coefficient] : expression.terms)
      text += "+" + std::to_string(coefficient) + "*" + name.str();
    return text;
  };
  std::string first = describe(a), second = describe(b);
  if (second < first)
    std::swap(first, second);
  const std::string name = "%(" + first + ")*(" + second + ")";
  const Expr named =
      solver->resolve(solver->declare(name, value, Origin::Product));
  if (scaledUnknowns)
    solver->declareProduct(name, x->first, y->first);
  if (failed(equate(op, {Product{named}}, {Product{a, b}})))
    return std::nullopt;
  // Inferring, a product of what the request decides is decided by it too:
  // pinned, it would fix its factors with it.
  if (merged || inferring)
    solver->declareMadeOf(name, {a, b});
  if (merged) {
    if (llvm::none_of(mergedProducts, [&](const MergedProduct &product) {
          return product.name == name;
        }))
      mergedProducts.push_back({name, a, b});
  }
  return named;
}

bool Symbolizer::pairMergedProducts() {
  const auto same = [](const Expr &a, const Expr &b) {
    return a.hasSameTerms(b) && a.offset == b.offset;
  };
  bool learnt = false;
  for (size_t i = 0; i < mergedProducts.size(); ++i)
    for (size_t j = i + 1; j < mergedProducts.size(); ++j) {
      const MergedProduct &x = mergedProducts[i], &y = mergedProducts[j];
      if (!same(solver->resolve(solver->symbolOf(x.name)),
                solver->resolve(solver->symbolOf(y.name))))
        continue;
      const Expr xa = solver->resolve(x.a), xb = solver->resolve(x.b);
      const Expr ya = solver->resolve(y.a), yb = solver->resolve(y.b);
      if ((same(xa, ya) && same(xb, yb)) || at(xa) != at(ya) ||
          at(xb) != at(yb) || arithmetic.hasFailure()) {
        arithmetic.clearFailure();
        continue;
      }
      std::string reason;
      if (succeeded(solver->equate(xa, ya, reason)))
        (void)solver->equate(xb, yb, reason);
      learnt |= solver->takeChanged();
    }
  // One a declared product times a number (an image's patches, fitted or
  // in pairs, as many as its patch rows times columns): its factors are the
  // declared one's, each times the part of the number the capture saw - in
  // the declared order where both fit (a square image).
  for (const MergedProduct &x : mergedProducts) {
    const Expr whole = solver->resolve(solver->symbolOf(x.name));
    std::optional<std::pair<StringRef, int64_t>> term = whole.getSingleTerm();
    if (!term || whole.offset != 0)
      continue;
    std::optional<std::pair<StringRef, StringRef>> factors =
        solver->factorsOf(term->first);
    if (!factors)
      continue;
    const Expr xa = solver->resolve(x.a), xb = solver->resolve(x.b);
    const int64_t a = at(xa), b = at(xb);
    if (arithmetic.hasFailure()) {
      arithmetic.clearFailure();
      continue;
    }
    for (auto [first, second] :
         {*factors, std::make_pair(factors->second, factors->first)}) {
      std::optional<int64_t> p = solver->valueOf(first);
      std::optional<int64_t> q = solver->valueOf(second);
      if (!p || !q || *p <= 0 || *q <= 0 || a % *p != 0 || b % *q != 0 ||
          (a / *p) * (b / *q) != term->second)
        continue;
      std::string reason;
      if (succeeded(solver->equate(xa, arithmetic.scale(symbol(first), a / *p),
                                   reason)))
        (void)solver->equate(xb, arithmetic.scale(symbol(second), b / *q),
                             reason);
      learnt |= solver->takeChanged();
      break;
    }
  }
  return learnt;
}

std::optional<ShapeSolver::Expr>
Symbolizer::piecesOfExtents(Operation *op, const Shape &source,
                            ArrayRef<int64_t> observed, unsigned dimension,
                            bool whole) {
  // The result extent's elements [start, end) and the source's boundaries,
  // as the capture saw them.
  int64_t start = 1;
  for (unsigned below : llvm::seq<unsigned>(dimension))
    if (llvm::MulOverflow(start, observed[below], start))
      return std::nullopt;
  int64_t end = 0;
  if (llvm::MulOverflow(start, observed[dimension], end))
    return std::nullopt;
  SmallVector<int64_t, kGgmlRank + 1> bounds{1};
  for (const Expr &extent : source) {
    const int64_t value = at(extent);
    int64_t next = 0;
    if (value <= 0 || llvm::MulOverflow(bounds.back(), value, next))
      return std::nullopt;
    bounds.push_back(next);
  }
  if (arithmetic.hasFailure()) {
    arithmetic.clearFailure();
    return std::nullopt;
  }
  // Source extent `first` holds the start, `last` the end.
  unsigned first = 0, last = 0;
  while (first + 1 < bounds.size() && bounds[first + 1] <= start)
    ++first;
  while (last + 1 < bounds.size() && bounds[last + 1] < end)
    ++last;
  if (first >= source.size() || last >= source.size() || last < first ||
      start % bounds[first] != 0 || end % bounds[last] != 0)
    return std::nullopt;
  const int64_t into = start / bounds[first];
  const int64_t reach = end / bounds[last];
  const bool startsInside = into > 1, endsInside = reach < at(source[last]);
  if (whole && first == last && !startsInside && !endsInside)
    return source[first];
  // A varying extent split, or pieces of several one of which varies (the
  // rows of patch pairs past half a split number); else the rule does not
  // apply.
  if (!(startsInside && !isConstant(source[first])) &&
      !(endsInside && !isConstant(source[last])) &&
      (first == last ||
       llvm::all_of(llvm::seq_inclusive(first, last),
                    [&](unsigned k) { return isConstant(source[k]); })))
    return std::nullopt;
  // An input's extent as the request states it (a row's width, which heads
  // a reshape splits it in) is not taken apart by the numbers the capture
  // saw: only what the graph derived from one (an image's patches).
  const auto stated = [&](const Expr &extent) {
    std::optional<std::pair<StringRef, int64_t>> term =
        solver->resolve(extent).getSingleTerm();
    return term && llvm::is_contained(declaredOrder, term->first);
  };
  if (!whole && ((startsInside && stated(source[first])) ||
                 (endsInside && stated(source[last]))))
    return std::nullopt;
  // Within one source extent: its leading part (a number), or its rest past
  // a number (a quotient); a part in its middle is neither.
  if (first == last) {
    if (startsInside && endsInside)
      return std::nullopt;
    if (endsInside)
      return constant(reach);
    return nameQuotient(op, source[first], into);
  }
  SmallVector<Expr, kGgmlRank> factors;
  if (!startsInside) {
    factors.push_back(source[first]);
  } else if (isConstant(source[first])) {
    if (source[first].offset % into != 0)
      return std::nullopt;
    factors.push_back(constant(source[first].offset / into));
  } else {
    std::optional<Expr> rest = nameQuotient(op, source[first], into);
    if (!rest)
      return std::nullopt;
    factors.push_back(*rest);
  }
  for (unsigned k = first + 1; k < last; ++k)
    factors.push_back(source[k]);
  factors.push_back(endsInside ? constant(reach) : source[last]);
  Expr made = constant(1);
  for (const Expr &factor : factors) {
    if (isConstant(made) || isConstant(factor)) {
      made = arithmetic.multiply(made, factor);
      if (arithmetic.hasFailure()) {
        arithmetic.clearFailure();
        return std::nullopt;
      }
      continue;
    }
    std::optional<Expr> named = nameProduct(op, made, factor, /*merged=*/true);
    if (!named)
      return std::nullopt;
    made = *named;
  }
  if (at(made) != observed[dimension] || arithmetic.hasFailure()) {
    arithmetic.clearFailure();
    return std::nullopt;
  }
  return made;
}

std::optional<Shape> Symbolizer::expandMergedProducts(Operation *op,
                                                      const Shape &source) {
  if (op->getNumOperands() == 0)
    return std::nullopt;
  Shape expanded;
  bool any = false;
  for (auto [dimension, extent] : llvm::enumerate(source)) {
    const Expr resolved = solver->resolve(extent);
    auto merged = mergedAt.find({op->getOperand(0), dimension});
    const auto same = [](const Expr &a, const Expr &b) {
      return a.hasSameTerms(b) && a.offset == b.offset;
    };
    if (merged == mergedAt.end() ||
        !same(solver->resolve(merged->second), resolved)) {
      expanded.push_back(extent);
      continue;
    }
    auto product = llvm::find_if(mergedProducts, [&](const MergedProduct &p) {
      const Expr named = solver->resolve(solver->symbolOf(p.name));
      return named.hasSameTerms(resolved) && named.offset == resolved.offset;
    });
    if (product == mergedProducts.end()) {
      expanded.push_back(extent);
      continue;
    }
    const Expr a = solver->resolve(product->a), b = solver->resolve(product->b);
    if (at(a) * at(b) != at(resolved) || arithmetic.hasFailure()) {
      arithmetic.clearFailure();
      expanded.push_back(extent);
      continue;
    }
    expanded.push_back(a);
    expanded.push_back(b);
    any = true;
  }
  if (!any)
    return std::nullopt;
  return expanded;
}

std::optional<ShapeSolver::Expr>
Symbolizer::nameQuotient(Operation *op, const Expr &dividend, int64_t divisor) {
  FailureOr<int64_t> value = solver->evaluate(dividend);
  if (failed(value) || divisor <= 0 || *value % divisor != 0)
    return std::nullopt;
  std::string name = "%(" + std::to_string(dividend.offset);
  for (const auto &[term, coefficient] : dividend.terms)
    name += "+" + std::to_string(coefficient) + "*" + term.str();
  name += ")/" + std::to_string(divisor);
  const Expr quotient =
      solver->resolve(solver->declare(name, *value / divisor, Origin::Input));
  solver->declareMadeOf(name, {dividend});
  quotients.insert(name);
  Arithmetic local;
  const Expr made = local.scale(quotient, divisor);
  if (local.hasFailure() ||
      failed(equate(op, {Product{dividend}}, {Product{made}})))
    return std::nullopt;
  return solver->resolve(quotient);
}

std::optional<std::pair<ShapeSolver::Expr, ShapeSolver::Expr>>
Symbolizer::splitExtents(Operation *op, const Shape &source,
                         ArrayRef<int64_t> observed, unsigned dimension) {
  if (mergedProducts.empty() || dimension + 1 >= kGgmlRank)
    return std::nullopt;
  int64_t start = 1;
  for (unsigned below : llvm::seq<unsigned>(dimension))
    if (llvm::MulOverflow(start, observed[below], start))
      return std::nullopt;
  int64_t sourceStart = 1;
  unsigned k = 0;
  for (; k < kGgmlRank && sourceStart < start; ++k) {
    const int64_t extent = at(source[k]);
    if (extent <= 0 || llvm::MulOverflow(sourceStart, extent, sourceStart))
      return std::nullopt;
  }
  if (arithmetic.hasFailure() || sourceStart != start || k >= kGgmlRank)
    return std::nullopt;
  const Expr whole = solver->resolve(source[k]);
  for (const MergedProduct &product : mergedProducts) {
    const Expr named = solver->resolve(solver->symbolOf(product.name));
    if (!named.hasSameTerms(whole) || named.offset != whole.offset)
      continue;
    const Expr a = solver->resolve(product.a), b = solver->resolve(product.b);
    if (at(a) == observed[dimension] && at(b) == observed[dimension + 1] &&
        !arithmetic.hasFailure())
      return std::make_pair(a, b);
  }
  arithmetic.clearFailure();
  // Only a size the request states (a guess, the positions' count) is taken
  // for a product by its numbers: the graph's own unknowns are derived.
  std::optional<std::pair<StringRef, int64_t>> stated = whole.getSingleTerm();
  if (!stated || stated->second != 1 || whole.offset != 0 ||
      !llvm::is_contained(declaredOrder, stated->first))
    return std::nullopt;
  for (const MergedProduct &product : mergedProducts) {
    const Expr named = solver->resolve(solver->symbolOf(product.name));
    const Expr a = solver->resolve(product.a), b = solver->resolve(product.b);
    // A square's (its factors alike) is no evidence of which is which.
    if (isConstant(named) || isConstant(a) || isConstant(b) ||
        failed(solver->evaluate(whole)) || failed(solver->evaluate(named)) ||
        at(named) != at(whole) || at(a) != observed[dimension] ||
        at(b) != observed[dimension + 1] || at(a) == at(b) ||
        arithmetic.hasFailure()) {
      arithmetic.clearFailure();
      continue;
    }
    if (failed(equate(op, {Product{whole}}, {Product{named}})))
      return std::nullopt;
    return std::make_pair(a, b);
  }
  return std::nullopt;
}

std::optional<ShapeSolver::Expr>
Symbolizer::mergedExtents(Operation *op, const Shape &source,
                          ArrayRef<int64_t> observed, unsigned dimension) {
  // Where the result extent begins, in elements, and the source extent that
  // begins there.
  int64_t start = 1;
  for (unsigned below : llvm::seq<unsigned>(dimension))
    if (llvm::MulOverflow(start, observed[below], start))
      return std::nullopt;
  int64_t sourceStart = 1;
  unsigned first = 0;
  for (; first < kGgmlRank && sourceStart < start; ++first) {
    const int64_t extent = at(source[first]);
    if (extent <= 0 || llvm::MulOverflow(sourceStart, extent, sourceStart))
      return std::nullopt;
  }
  if (arithmetic.hasFailure() || sourceStart != start)
    return std::nullopt;
  // The whole source extents from there that make it.
  int64_t value = 1;
  unsigned varying = 0;
  SmallVector<Expr, kGgmlRank> factors;
  for (unsigned k = first; k < kGgmlRank && value < observed[dimension]; ++k) {
    const int64_t extent = at(source[k]);
    if (extent <= 0 || llvm::MulOverflow(value, extent, value))
      return std::nullopt;
    if (!isConstant(source[k]))
      ++varying;
    factors.push_back(source[k]);
  }
  if (arithmetic.hasFailure() || value != observed[dimension] || varying < 2)
    return std::nullopt;
  Expr made = constant(1);
  for (const Expr &factor : factors) {
    if (isConstant(made) || isConstant(factor)) {
      made = arithmetic.multiply(made, factor);
      if (arithmetic.hasFailure())
        return std::nullopt;
      continue;
    }
    std::optional<Expr> named = nameProduct(op, made, factor, /*merged=*/true);
    if (!named)
      return std::nullopt;
    made = *named;
  }
  return made;
}

std::optional<Shape> Symbolizer::redrawOpen(Operation *op, const Shape &source,
                                            ArrayRef<int64_t> observed) {
  // Fixed extents' elements are a number: so is each result extent.
  if (llvm::all_of(source,
                   [](const Expr &extent) { return isConstant(extent); })) {
    SmallVector<unsigned, kGgmlRank> unmatched;
    return relayout(source, observed, unmatched);
  }
  // Each extent past one an unknown, kept as the unknown itself: what it
  // was solved in tells whether the readers decided it.
  Shape result, unknowns;
  for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank)) {
    if (observed[dimension] <= 1) {
      result.push_back(constant(observed[dimension]));
      unknowns.push_back(result.back());
      continue;
    }
    unknowns.push_back(solver->declare(unknownName(op, 'c', dimension),
                                       observed[dimension], Origin::Extent));
    result.push_back(solver->resolve(unknowns.back()));
  }
  if (failed(equate(op, {Product(source.begin(), source.end())},
                    {Product(result.begin(), result.end())})))
    return std::nullopt;
  OpenRedraw &redrawn = openRedraws[op];
  redrawn.source = source;
  redrawn.observed.assign(observed.begin(), observed.end());
  redrawn.unknowns = std::move(unknowns);
  return result;
}

bool Symbolizer::redrawOpenDefaults() {
  bool any = false;
  for (auto &[op, open] : openRedraws) {
    // Its unknowns still unknowns: nothing that reads the result said.
    SmallVector<unsigned, kGgmlRank> undecided;
    for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank)) {
      const Expr extent = solver->resolve(open.unknowns[dimension]);
      std::optional<std::pair<StringRef, int64_t>> term =
          extent.getSingleTerm();
      if (term && term->second == 1 && extent.offset == 0 &&
          term->first.starts_with("%") && solver->isFree(term->first))
        undecided.push_back(dimension);
    }
    if (undecided.empty())
      continue;
    Shape source;
    for (const Expr &extent : open.source)
      source.push_back(solver->resolve(extent));
    arithmetic.clearFailure();
    std::optional<Shape> drawn = redraw(op, source, open.observed);
    arithmetic.clearFailure();
    if (!drawn)
      continue;
    for (unsigned dimension : undecided)
      any = succeeded(equate(op, {Product{open.unknowns[dimension]}},
                             {Product{(*drawn)[dimension]}})) ||
            any;
  }
  return any;
}

ShapeSolver::Expr Symbolizer::choose(Operation *op, char role, unsigned index,
                                     int64_t value) {
  if (value <= 1)
    return constant(value);
  return unknown(op, role, index, value, Origin::Extent);
}

LogicalResult Symbolizer::equate(Operation *op, ArrayRef<Product> lhs,
                                 ArrayRef<Product> rhs) {
  std::string reason;
  if (succeeded(solver->equate(lhs, rhs, reason)))
    return success();
  if (!contradicted) {
    contradicted = op;
    contradiction = reason;
  }
  return failure();
}

void Symbolizer::adoptStepTokens() {
  const SmallVector<StringRef> inputs = solver->getFree(Origin::Input);
  for (const StepStates &states : stepStates) {
    if (states.captured >= states.slots)
      continue;
    const Expr count = solver->resolve(states.count);
    if (isConstant(count) || llvm::any_of(count.terms, [&](const auto &term) {
          return llvm::is_contained(inputs, term.first);
        }))
      continue;
    // The step's tokens: the input's extent the source's grows with, one
    // only.
    SmallVector<StringRef, 1> tokens;
    for (const auto &[name, coefficient] : solver->resolve(states.extent).terms)
      if (llvm::is_contained(inputs, name) &&
          solver->valueOf(name) == states.captured &&
          !llvm::is_contained(tokens, name))
        tokens.push_back(name);
    if (tokens.size() != 1 || failed(equate(states.op, {Product{count}},
                                            {Product{symbol(tokens.front())}})))
      continue;
    if (states.start)
      (void)equate(states.op, {Product{states.start->first}},
                   {Product{states.start->second}});
    if (states.width)
      for (const auto &[name, coefficient] :
           solver->resolve(*states.width).terms)
        if (!llvm::is_contained(inputs, name))
          (void)solver->fix(name);
  }
}

bool Symbolizer::fixInputsOf(Operation *op) {
  bool any = false;
  for (Value operand : op->getOperands()) {
    auto found = derived.find(operand);
    if (found == derived.end())
      continue;
    for (const Expr &extent : found->second.shape)
      for (const auto &[name, coefficient] : solver->resolve(extent).terms)
        any = solver->fix(name) || any;
  }
  return any;
}

//===----------------------------------------------------------------------===//
// Reshapes and views
//===----------------------------------------------------------------------===//

std::optional<Shape> Symbolizer::redraw(Operation *op, const Shape &source,
                                        ArrayRef<int64_t> observed) {
  SmallVector<unsigned, kGgmlRank> unmatchedExtents;
  std::optional<Shape> result = relayout(source, observed, unmatchedExtents);
  // A merged product split where no declared product says how (a fitted
  // grid's patches read as rows of patch pairs): its pieces are derived
  // below.
  if (!result) {
    arithmetic.clearFailure();
    if (expandMergedProducts(op, source))
      result =
          relayout(source, observed, unmatchedExtents, /*byMatching=*/true);
  }
  // A run of whole source extents merged into one is their product, which
  // the request makes. Any other is a size of its own (one too: blocks of
  // rows a step of few tokens has only one of are as many as another step
  // has).
  // A merged product split back into its factors (the tokens laid out as
  // the image's columns and rows again) is those factors.
  if (result) {
    SmallVector<bool, kGgmlRank> drawn(kGgmlRank, false);
    for (unsigned dimension : unmatchedExtents) {
      if (drawn[dimension])
        continue;
      if (std::optional<std::pair<Expr, Expr>> factors =
              splitExtents(op, source, observed, dimension)) {
        (*result)[dimension] = factors->first;
        (*result)[dimension + 1] = factors->second;
        drawn[dimension] = drawn[dimension + 1] = true;
        continue;
      }
      if (std::optional<Expr> merged =
              mergedExtents(op, source, observed, dimension)) {
        (*result)[dimension] = *merged;
        mergedAt[{op->getResult(0), dimension}] = *merged;
        continue;
      }
      // Pieces of a merged product (a fitted grid's patches read as rows
      // of patch pairs) are pieces of its factors.
      if (std::optional<Shape> factors = expandMergedProducts(op, source))
        if (std::optional<Expr> drawn = piecesOfExtents(
                op, *factors, observed, dimension, /*whole=*/true)) {
          (*result)[dimension] = *drawn;
          continue;
        }
      if (std::optional<Expr> drawn =
              piecesOfExtents(op, source, observed, dimension)) {
        (*result)[dimension] = *drawn;
        continue;
      }
      (*result)[dimension] =
          unknown(op, 'r', dimension, observed[dimension], Origin::Extent);
    }
  }
  if (!result) {
    // No source extent survives where it is clear which: each is a size of
    // its own, which what else the graph requires decides.
    arithmetic.clearFailure();
    Shape chosen;
    for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank))
      chosen.push_back(choose(op, 'r', dimension, observed[dimension]));
    result = std::move(chosen);
  }
  // As many elements either way, and where the result keeps an extent of
  // the source, as many below it in both.
  if (failed(equate(op, {Product(source.begin(), source.end())},
                    {Product(result->begin(), result->end())})))
    return std::nullopt;
  for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank)) {
    const Expr &kept = (*result)[dimension];
    if (isConstant(kept))
      continue;
    for (unsigned from : llvm::seq<unsigned>(kGgmlRank)) {
      if (!kept.hasSameTerms(source[from]) ||
          kept.offset != source[from].offset)
        continue;
      const Product below(source.begin(), source.begin() + from);
      const Product above(result->begin(), result->begin() + dimension);
      int64_t belowCount = 1, aboveCount = 1;
      for (const Expr &extent : below)
        belowCount *= at(extent);
      for (const Expr &extent : above)
        aboveCount *= at(extent);
      if (belowCount == aboveCount &&
          failed(equate(op, {below.empty() ? Product{constant(1)} : below},
                        {above.empty() ? Product{constant(1)} : above})))
        return std::nullopt;
    }
  }
  return result;
}

std::optional<Symbolizer::ViewWalk>
Symbolizer::walkView(Operation *op, ArrayRef<int64_t> extents,
                     ArrayRef<int64_t> strides, BlockLayout layout) {
  Value view = op->getResult(0);
  Value from = op->getOperand(0);
  const Derived &source = derived.find(from)->second;
  // GGML measures every view of a chain from the chain's root, but the
  // view's operand is the view it was made from: its own part is the
  // difference.
  std::optional<int64_t> viewOffset = getStorageOffset(view);
  const int64_t fromOffset = from.getDefiningOp<ViewOp>()
                                 ? getStorageOffset(from).value_or(-1)
                                 : getStorageOffset(from).value_or(0);
  std::optional<SmallVector<int64_t, kGgmlRank>> step =
      getObservedStrides(from);
  if (!viewOffset || fromOffset < 0 || *viewOffset < fromOffset || !step) {
    arithmetic.unresolved("a view begins outside its source");
    return std::nullopt;
  }
  const int64_t relative = *viewOffset - fromOffset;
  SmallVector<int64_t, kGgmlRank> size;
  for (const Expr &extent : source.shape)
    size.push_back(at(extent));
  if (arithmetic.hasFailure())
    return std::nullopt;

  // A view of nothing addresses no bytes, so its strides say nothing about
  // how it would walk them, and an empty dimension is empty at every request.
  if (llvm::is_contained(extents, 0)) {
    ViewWalk empty;
    for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank)) {
      empty.walk.extents.push_back(constant(extents[dimension]));
      empty.walk.strides.push_back(constant(strides[dimension]));
    }
    if (source.storageOffset)
      empty.offset = arithmetic.add(*source.storageOffset, constant(relative));
    return empty;
  }
  if (std::optional<ViewWalk> along = walkAlong(
          op, source, size, *step, extents, strides, relative, layout))
    return along;
  // A walk not affine yet waits for a round that can say; only one that is
  // no walk is a run of elements.
  if (contradicted || arithmetic.hasFailure())
    return std::nullopt;
  return walkFlat(op, source, size, *step, extents, strides, relative, layout);
}

std::optional<Symbolizer::ViewWalk>
Symbolizer::walkAlong(Operation *op, const Derived &source,
                      ArrayRef<int64_t> size, ArrayRef<int64_t> step,
                      ArrayRef<int64_t> extents, ArrayRef<int64_t> strides,
                      int64_t relative, BlockLayout layout) {
  const int64_t typeSize = layout.typeSize, blocked = layout.blockElements;
  // Along a quantized row, positions are elements, `blocked` of them in a
  // block's bytes; along anything else a position is a stride's bytes.
  const auto bytesPerUnit = [&](unsigned k) {
    return k == 0 && blocked > 1 ? typeSize : step[k];
  };
  const auto positionsPerUnit = [&](unsigned k) -> int64_t {
    return k == 0 && blocked > 1 ? blocked : 1;
  };

  // The source dimensions a view may step along: those of more than one
  // element, by stride.
  SmallVector<unsigned, kGgmlRank> dims;
  for (unsigned k : llvm::seq<unsigned>(kGgmlRank))
    if (size[k] > 1)
      dims.push_back(k);
  llvm::stable_sort(dims, [&](unsigned a, unsigned b) {
    return bytesPerUnit(a) < bytesPerUnit(b);
  });
  for (auto [index, k] : llvm::enumerate(dims))
    if (bytesPerUnit(k) <= 0 ||
        (index > 0 && bytesPerUnit(k) <= bytesPerUnit(dims[index - 1])))
      return std::nullopt;
  if (blocked > 1 && size[0] > 1 && (dims.empty() || dims.front() != 0))
    return std::nullopt;

  // Where it begins: a coordinate along each, outermost first.
  SmallVector<int64_t, kGgmlRank> coordinate(kGgmlRank, 0);
  int64_t remaining = relative;
  for (unsigned k : llvm::reverse(dims)) {
    const int64_t whole = remaining / bytesPerUnit(k);
    coordinate[k] = whole * positionsPerUnit(k);
    remaining -= whole * bytesPerUnit(k);
  }
  if (remaining != 0)
    return std::nullopt;

  // The source dimension each of its own steps along - the one of the
  // largest stride its stride is a multiple of - and by how many positions.
  struct Along {
    unsigned dimension;
    unsigned target;
    int64_t positions;
  };
  SmallVector<Along, kGgmlRank> along;
  for (unsigned d : llvm::seq<unsigned>(kGgmlRank)) {
    if (extents[d] <= 1 || strides[d] == 0)
      continue;
    std::optional<unsigned> target;
    for (unsigned k : dims)
      if (bytesPerUnit(k) <= strides[d] && strides[d] % bytesPerUnit(k) == 0)
        target = k;
    if (!target || (blocked > 1 && d == 0 && *target != 0))
      return std::nullopt;
    const int64_t positions =
        blocked > 1 && d == 0
            ? 1
            : strides[d] / bytesPerUnit(*target) * positionsPerUnit(*target);
    along.push_back({d, *target, positions});
  }

  // Source dimensions lying end to end, taken as one where the view runs past
  // the one it steps along (a row's heads read as one width). `scale` is how
  // many positions of the group's first a position of each member is.
  struct Group {
    SmallVector<unsigned, 2> members;
    SmallVector<int64_t, 2> scale;
    int64_t extent;
    int64_t coordinate;
  };
  SmallVector<Group, kGgmlRank> groups;
  for (unsigned k : dims)
    groups.push_back({{k}, {1}, size[k], coordinate[k]});
  const auto scaleIn = [](const Group &group,
                          unsigned k) -> std::optional<int64_t> {
    for (auto [member, scale] : llvm::zip_equal(group.members, group.scale))
      if (member == k)
        return scale;
    return std::nullopt;
  };
  // How many positions of the group's first the view reaches, from its own.
  const auto spanOf = [&](const Group &group) -> std::optional<int64_t> {
    int64_t span = 1;
    for (const Along &a : along) {
      std::optional<int64_t> scale = scaleIn(group, a.target);
      int64_t reach = 0;
      if (scale && (llvm::MulOverflow(a.positions * *scale,
                                      extents[a.dimension] - 1, reach) ||
                    llvm::AddOverflow(span, reach, span)))
        return std::nullopt;
    }
    return span;
  };
  for (size_t g : llvm::seq<size_t>(groups.size())) {
    while (true) {
      std::optional<int64_t> span = spanOf(groups[g]);
      if (!span)
        return std::nullopt;
      if (groups[g].coordinate + *span <= groups[g].extent)
        break;
      if (g + 1 == groups.size())
        return std::nullopt;
      const unsigned last = groups[g].members.back();
      const unsigned next = groups[g + 1].members.front();
      const int64_t lastBytes = last == 0 && blocked > 1
                                    ? size[0] / blocked * typeSize
                                    : step[last] * size[last];
      if (step[next] != lastBytes)
        return std::nullopt;
      Group outer = groups[g + 1];
      Group &into = groups[g];
      for (auto [member, scale] : llvm::zip_equal(outer.members, outer.scale)) {
        into.members.push_back(member);
        into.scale.push_back(scale * into.extent);
      }
      into.coordinate += outer.coordinate * into.extent;
      into.extent *= outer.extent;
      groups.erase(groups.begin() + g + 1);
    }
  }

  // The unknowns: each length a dimension walks, and each group's start.
  ViewWalk result;
  const auto alongOf = [&](unsigned d) {
    return llvm::find_if(
        along, [&](const Along &entry) { return entry.dimension == d; });
  };
  Shape length(kGgmlRank, constant(1));
  for (unsigned d : llvm::seq<unsigned>(kGgmlRank)) {
    if (auto a = alongOf(d); a != along.end())
      length[d] = unknown(op, 'e', d, extents[d], Origin::Extent);
    else if (extents[d] > 1)
      // Stepping by nothing, it repeats what is under it as many times as
      // its builder said.
      length[d] = choose(op, 'b', d, extents[d]);
    else
      length[d] = constant(extents[d]);
  }
  // Each group's start, a start along each of its members (a step's states
  // after as many rows as it has tokens), and its members' extents below
  // each in positions of its first.
  SmallVector<std::pair<unsigned, Expr>, kGgmlRank> starts;
  for (const Group &group : groups) {
    Expr start = constant(0);
    Expr below = constant(1);
    SmallVector<Expr, 2> scales;
    for (unsigned member : group.members) {
      scales.push_back(below);
      // A start of nothing along a member above the first is that: a start
      // at a beginning is pinned there whatever else, and saying so now
      // keeps its product with the extents below affine.
      const Expr along =
          member != group.members.front() && coordinate[member] == 0
              ? constant(0)
              : unknown(op, 'c', member, coordinate[member], Origin::Start);
      starts.push_back({member, along});
      if (!isConstant(along) || along.offset != 0)
        start = arithmetic.add(start, arithmetic.multiply(below, along));
      if (member != group.members.back())
        below = arithmetic.multiply(below, source.shape[member]);
    }
    Expr end = arithmetic.add(start, constant(1));
    for (const Along &a : along)
      for (auto [member, scale] : llvm::zip_equal(group.members, scales))
        if (member == a.target)
          end = arithmetic.add(
              end, arithmetic.multiply(
                       arithmetic.scale(scale, a.positions),
                       arithmetic.add(length[a.dimension], constant(-1))));
    Product whole;
    for (unsigned member : group.members)
      whole.push_back(source.shape[member]);
    // Not affine yet (a start along a dimension above one of unknown
    // extent): a later round.
    if (arithmetic.hasFailure())
      return std::nullopt;
    // A view that reached its source's end in the capture reaches it at
    // every size, unless the source is kept memory.
    if (group.coordinate + *spanOf(group) == group.extent &&
        !isKept(op->getOperand(0)) &&
        failed(equate(op, {Product{end}}, {whole})))
      return std::nullopt;
    bounds.push_back({{Product{start}}, {}});
    bounds.push_back({{whole}, {Product{end}}});
  }
  for (const Along &a : along)
    bounds.push_back({{Product{length[a.dimension]}}, {}});
  if (arithmetic.hasFailure())
    return std::nullopt;

  // A count of the states a step keeps (StepStates), and of the slots they
  // go to: a gated delta rule's, one snapshot further along its result per
  // dimension step, or a convolution's windows - a dimension stepping by one
  // position along the source dimension another does - set as rows of
  // slots, chosen from as many.
  const auto slotsOf = [&](const Along &a) -> std::optional<int64_t> {
    if (auto rule = op->getOperand(0).getDefiningOp<GatedDeltaNetOp>()) {
      std::optional<SmallVector<int64_t, kGgmlRank>> value =
          getObservedExtents(rule.getValue());
      if (rule.getStateSnapshotCount() > 1 && value && a.target == 1 &&
          strides[a.dimension] == step[1] * (*value)[0] * (*value)[3])
        return rule.getStateSnapshotCount();
      return std::nullopt;
    }
    if (a.dimension != 1 || a.positions != 1 ||
        llvm::none_of(along, [&](const Along &other) {
          return other.dimension == 0 && other.target == a.target &&
                 other.positions == 1;
        }))
      return std::nullopt;
    // The windows as rows, through what only lays them out.
    Value rows = op->getResult(0);
    while (rows.hasOneUse() &&
           isa<PermuteOp, ContOp, ReshapeOp>(*rows.getUsers().begin()))
      rows = rows.getUsers().begin()->getResult(0);
    for (Operation *user : rows.getUsers()) {
      auto setRows = dyn_cast<SetRowsOp>(user);
      auto chosen =
          setRows ? setRows.getIndices().getDefiningOp<ViewOp>() : ViewOp();
      if (!chosen || setRows.getUpdates() != rows)
        continue;
      if (std::optional<SmallVector<int64_t, kGgmlRank>> slots =
              getObservedExtents(chosen.getOperand()))
        return (*slots)[0];
    }
    return std::nullopt;
  };
  for (const Along &a : along) {
    std::optional<int64_t> slots;
    if (isConstant(length[a.dimension]) || !(slots = slotsOf(a)))
      continue;
    StepStates states{op, length[a.dimension], extents[a.dimension], *slots,
                      source.shape[a.target]};
    if (a.dimension == 1 && alongOf(0) != along.end())
      states.width = length[0];
    // A gated delta rule's begin after its attention's rows, so many states
    // on.
    if (auto rule = op->getOperand(0).getDefiningOp<GatedDeltaNetOp>()) {
      const Shape &value = derived.find(rule.getValue())->second.shape;
      Arithmetic local = arithmetic;
      local.clearFailure();
      const Expr attention = local.multiply(value[2], value[3]);
      for (const auto &[member, start] : starts)
        if (member == a.target && !local.hasFailure())
          states.start = std::make_pair(
              start, local.add(attention,
                               constant(coordinate[member] - at(attention))));
    }
    stepStates.push_back(std::move(states));
  }

  // Its strides: a walking dimension's the source dimension's, times the
  // positions it steps by; one of one element steps nowhere and its stride is
  // what GGML makes it, the span of those under it, one of the source's, or
  // the number.
  result.stridesPending = !source.strides;
  for (unsigned d : llvm::seq<unsigned>(kGgmlRank)) {
    result.walk.extents.push_back(length[d]);
    const Along *a = alongOf(d);
    if (a != along.end()) {
      result.walk.strides.push_back(
          (a->target == 0 && blocked > 1) || !source.strides
              ? constant(strides[d])
              : arithmetic.scale((*source.strides)[a->target], a->positions));
      continue;
    }
    if (extents[d] > 1) {
      result.walk.strides.push_back(constant(0));
      continue;
    }
    result.walk.strides.push_back(constant(strides[d]));
    if (d > 0) {
      const bool blockedBelow = d == 1 && blocked > 1;
      const int64_t below = blockedBelow ? extents[0] / blocked * typeSize
                                         : strides[d - 1] * extents[d - 1];
      Arithmetic local = arithmetic;
      local.clearFailure();
      const Expr spanned =
          blockedBelow
              ? local.scale(local.divide(length[0], blocked), typeSize)
              : local.multiply(result.walk.strides[d - 1], length[d - 1]);
      if (strides[d] == below && !local.hasFailure()) {
        result.walk.strides.back() = spanned;
        continue;
      }
    }
    if (source.strides)
      for (unsigned k : dims)
        if (step[k] == strides[d]) {
          result.walk.strides.back() = (*source.strides)[k];
          break;
        }
  }

  // Where it begins: its source's start, and each group's start's bytes.
  if (source.storageOffset) {
    Arithmetic local = arithmetic;
    local.clearFailure();
    Expr offset = *source.storageOffset;
    bool known = true;
    for (const auto &[member, start] : starts) {
      if (member == 0 && blocked > 1) {
        offset = local.add(offset,
                           local.divide(local.scale(start, typeSize), blocked));
      } else if (source.strides) {
        offset =
            local.add(offset, local.multiply((*source.strides)[member], start));
      } else {
        known = false;
      }
    }
    if (known && !local.hasFailure())
      result.offset = offset;
  }
  return result;
}

Symbolizer::ViewWalk
Symbolizer::walkFlat(Operation *op, const Derived &source,
                     ArrayRef<int64_t> size, ArrayRef<int64_t> step,
                     ArrayRef<int64_t> extents, ArrayRef<int64_t> strides,
                     int64_t relative, BlockLayout layout) {
  const int64_t typeSize = layout.typeSize;
  ViewWalk result;
  // A quantized run, or one not starting at an element: the numbers the
  // capture saw.
  if (layout.blockElements > 1 || relative % typeSize != 0) {
    for (unsigned d : llvm::seq<unsigned>(kGgmlRank)) {
      result.walk.extents.push_back(constant(extents[d]));
      result.walk.strides.push_back(constant(strides[d]));
    }
    if (source.storageOffset)
      result.offset = arithmetic.add(*source.storageOffset, constant(relative));
    return result;
  }

  const Expr start = unknown(op, 'f', 0, relative / typeSize, Origin::Start);
  for (unsigned d : llvm::seq<unsigned>(kGgmlRank)) {
    result.walk.extents.push_back(
        extents[d] <= 1 ? constant(extents[d])
                        : unknown(op, 'e', d, extents[d], Origin::Extent));
    // Each stride the span of those under it, where it is, or the number.
    Expr stride = constant(strides[d]);
    if (d > 0 && strides[d] == strides[d - 1] * extents[d - 1]) {
      Arithmetic local = arithmetic;
      local.clearFailure();
      const Expr spanned = local.multiply(result.walk.strides[d - 1],
                                          result.walk.extents[d - 1]);
      if (local.hasFailure())
        result.stridesPending = true;
      else
        stride = spanned;
    }
    result.walk.strides.push_back(stride);
  }
  if (source.storageOffset)
    result.offset = arithmetic.add(*source.storageOffset,
                                   arithmetic.scale(start, typeSize));

  // Of a source whose elements lie in order, the run is its elements from
  // its start to its last: one that reached the source's end in the capture
  // reaches it at every size, unless the source is kept memory.
  bool dense = true;
  int64_t expected = typeSize;
  for (unsigned k : llvm::seq<unsigned>(kGgmlRank)) {
    if (size[k] > 1 && step[k] != expected)
      dense = false;
    expected *= size[k];
  }
  if (!dense)
    return result;
  SmallVector<Product, kGgmlRank + 2> end{Product{start}, Product{constant(1)}};
  int64_t reach = relative / typeSize + 1;
  for (unsigned d : llvm::seq<unsigned>(kGgmlRank)) {
    if (extents[d] <= 1)
      continue;
    Arithmetic local = arithmetic;
    local.clearFailure();
    Expr positions = local.divide(result.walk.strides[d], typeSize);
    if (local.hasFailure() || result.stridesPending)
      positions = constant(strides[d] / typeSize);
    end.push_back(
        {arithmetic.add(result.walk.extents[d], constant(-1)), positions});
    reach += (extents[d] - 1) * (strides[d] / typeSize);
    bounds.push_back({{Product{result.walk.extents[d]}}, {}});
  }
  Product whole(source.shape.begin(), source.shape.end());
  if (reach == expected / typeSize && !isKept(op->getOperand(0)) &&
      failed(equate(op, end, {whole})))
    return result;
  bounds.push_back({{Product{start}}, {}});
  bounds.push_back({{whole}, SmallVector<Product, 2>(end.begin(), end.end())});
  return result;
}

Shape Symbolizer::denseStrides(const Shape &shape, BlockLayout layout,
                               unsigned *freeDimensions) {
  Shape strides;
  strides.push_back(constant(layout.typeSize));
  strides.push_back(arithmetic.scale(
      arithmetic.divide(shape[0], layout.blockElements), layout.typeSize));
  bool free = false;
  for (unsigned dimension : llvm::seq<unsigned>(2, kGgmlRank)) {
    // Dimensions of one element step nowhere, so their strides say nothing
    // (GGML's own contiguity ignores them). Past two request-dependent
    // extents - a mask as wide as the session's cache and as tall as the
    // step - the dense stride is no affine expression, and such dimensions
    // keep the last one.
    const bool steps = llvm::any_of(
        llvm::drop_begin(shape, dimension), [](const Expr &extent) {
          return !isConstant(extent) || extent.offset != 1;
        });
    // (A declared product of the two is one: an image's blocks.)
    if (!steps && !free && !isConstant(strides[dimension - 1]) &&
        !isConstant(shape[dimension - 1])) {
      if (std::optional<Expr> product = arithmetic.symbolProduct(
              strides[dimension - 1], shape[dimension - 1])) {
        strides.push_back(*product);
        continue;
      }
    }
    if (!steps && !isConstant(strides[dimension - 1]) &&
        (free || !isConstant(shape[dimension - 1]))) {
      free = true;
      if (freeDimensions)
        *freeDimensions |= 1u << dimension;
      strides.push_back(strides[dimension - 1]);
      continue;
    }
    strides.push_back(
        arithmetic.multiply(strides[dimension - 1], shape[dimension - 1]));
  }
  return strides;
}

std::optional<Shape> Symbolizer::permutedDenseStrides(BlockArgument argument,
                                                      const Shape &shape) {
  std::optional<BlockLayout> layout = getStorageLayout(argument);
  std::optional<SmallVector<int64_t, kGgmlRank>> observed =
      getObservedStrides(argument);
  if (!layout || layout->blockElements != 1 || !observed)
    return std::nullopt;
  std::array<unsigned, kGgmlRank> order;
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
    return (*observed)[a] < (*observed)[b];
  });
  if (llvm::is_sorted(order))
    return std::nullopt;
  Shape permuted;
  for (unsigned dimension : order)
    permuted.push_back(shape[dimension]);
  arithmetic.clearFailure();
  const Shape dense = denseStrides(permuted, *layout);
  Shape strides(kGgmlRank, constant(0));
  for (auto [position, dimension] : llvm::enumerate(order))
    strides[dimension] = dense[position];
  // A dimension of one element steps nowhere: its stride is anything.
  for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank))
    if (at(shape[dimension]) != 1 &&
        at(strides[dimension]) != (*observed)[dimension])
      arithmetic.unresolved("not a permuted dense layout");
  if (arithmetic.hasFailure()) {
    arithmetic.clearFailure();
    return std::nullopt;
  }
  return strides;
}

std::optional<Shape>
Symbolizer::relayout(const Shape &source, ArrayRef<int64_t> observed,
                     SmallVectorImpl<unsigned> &unmatchedExtents,
                     bool byMatching) {
  unmatchedExtents.clear();
  // Boundaries that are products of the graph's own unknowns, which no
  // declared product makes (a fitted grid's columns times its rows): the
  // extents are matched as below instead, and what matches none derived from
  // the source's pieces (redraw).
  if (arithmetic.hasProducts() && !byMatching) {
    std::optional<Shape> result = relayoutByBoundaries(source, observed);
    const bool ownUnknowns = llvm::any_of(source, [&](const Expr &extent) {
      return llvm::any_of(extent.terms, [&](const auto &term) {
        return term.first.starts_with("%");
      });
    });
    if (result || !ownUnknowns ||
        arithmetic.getFailureKind() != Arithmetic::FailureKind::NonAffine)
      return result;
    arithmetic.clearFailure();
  }
  // RESHAPE and a zero-offset VIEW keep every element at the same linear index
  // and only redraw the dimension boundaries, so a source extent survives in
  // the result exactly when both start at the same cumulative element count and
  // span the same number of elements.
  SmallVector<int64_t, 4> sourceOffsets;
  int64_t running = 1;
  for (const Expr &extent : source) {
    sourceOffsets.push_back(running);
    running *= at(extent);
  }
  if (arithmetic.hasFailure())
    return std::nullopt;

  Shape result;
  SmallVector<unsigned, kGgmlRank> unmatched;
  running = 1;
  for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank)) {
    const int64_t extent = observed[dimension];
    SmallVector<const Expr *, 2> matches;
    for (const Expr &candidate : source) {
      const size_t index = &candidate - source.begin();
      if (!isConstant(candidate) && sourceOffsets[index] == running &&
          at(candidate) == extent)
        matches.push_back(&candidate);
    }
    // Which of several unknowns the graph drew at one (a reshape's unit
    // dimensions) an extent of one is never asked; nor, matching alone after
    // redrawing by boundaries failed, which extent of one at all.
    if (!matches.empty() && extent == 1 &&
        (byMatching || llvm::all_of(matches, [](const Expr *candidate) {
           return llvm::all_of(candidate->terms, [](const auto &term) {
             return term.first.starts_with("%");
           });
         })))
      matches.clear();
    bool distinct = llvm::any_of(matches, [&](const Expr *candidate) {
      return !(candidate->hasSameTerms(*matches.front()) &&
               candidate->offset == matches.front()->offset);
    });
    if (distinct) {
      arithmetic.unresolved("dimension " + Twine(dimension) +
                            " matches several source extents");
      return std::nullopt;
    }
    // A capture where an extent happens to be one carries no evidence of
    // which it is: every constant extent of one matches it just as well. The
    // dimension is a size of its own, which the rest decides.
    if (!matches.empty() && extent == 1)
      matches.clear();
    // A number of the source where all below are numbers on both sides (a
    // row's width) is that number.
    const bool fixedBelow =
        unmatched.empty() &&
        llvm::all_of(result, [](const Expr &e) { return isConstant(e); });
    const bool keptNumber =
        fixedBelow && llvm::any_of(llvm::enumerate(source), [&](auto entry) {
          return sourceOffsets[entry.index()] == running &&
                 isConstant(entry.value()) && at(entry.value()) == extent &&
                 llvm::all_of(llvm::seq<size_t>(entry.index()),
                              [&](size_t k) { return isConstant(source[k]); });
        });
    if (!matches.empty()) {
      result.push_back(*matches.front());
    } else {
      result.push_back(constant(extent));
      if (extent > 0 && !keptNumber)
        unmatched.push_back(dimension);
    }
    running *= extent;
  }

  // Every varying source extent survived whole and the numbers multiply alike:
  // an extent of one the reshape put between them (a unit axis to repeat
  // along) is the number one, not a size of its own.
  if (!unmatched.empty() && llvm::all_of(unmatched, [&](unsigned dimension) {
        return observed[dimension] == 1;
      })) {
    int64_t sourceNumbers = 1, resultNumbers = 1;
    bool allKept = true;
    for (const Expr &extent : source) {
      if (isConstant(extent))
        sourceNumbers *= at(extent);
      else
        allKept &= llvm::any_of(result, [&](const Expr &kept) {
          return kept.hasSameTerms(extent) && kept.offset == extent.offset;
        });
    }
    for (const Expr &extent : result)
      if (isConstant(extent))
        resultNumbers *= at(extent);
    if (allKept && sourceNumbers == resultNumbers && !arithmetic.hasFailure())
      unmatched.clear();
  }

  // Totals of two unknown extents multiplied are no affine expression yet:
  // the elements' equation (redraw) holds the rest until they are.
  const Expr sourceTotal = arithmetic.product(source);
  const Expr resultTotal = arithmetic.product(result);
  if (arithmetic.getFailureKind() == Arithmetic::FailureKind::NonAffine) {
    arithmetic.clearFailure();
    unmatchedExtents.assign(unmatched.begin(), unmatched.end());
    return result;
  }
  const int64_t recovered = at(resultTotal);
  const int64_t expected = at(sourceTotal);
  if (arithmetic.hasFailure())
    return std::nullopt;
  if (!resultTotal.hasSameTerms(sourceTotal)) {
    // No source extent survived whole, but the source may still hold a fixed
    // number of rows per symbol -- a gather of several table rows per token,
    // reshaped to one wide row per token. The symbol is then the one result
    // dimension that spans exactly what it was worth, with the others making
    // up the rest.
    std::optional<std::pair<StringRef, int64_t>> term =
        sourceTotal.getSingleTerm();
    const std::optional<int64_t> symbolValue =
        term && sourceTotal.offset == 0 ? solver->valueOf(term->first)
                                        : std::nullopt;
    std::optional<unsigned> symbolDimension;
    if (symbolValue && *symbolValue > 1) {
      for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank)) {
        if (observed[dimension] != *symbolValue)
          continue;
        int64_t rest = 1;
        for (unsigned other : llvm::seq<unsigned>(kGgmlRank))
          rest *= other == dimension ? 1 : observed[other];
        if (rest != term->second)
          continue;
        if (symbolDimension) {
          symbolDimension.reset();
          break;
        }
        symbolDimension = dimension;
      }
    }
    if (symbolDimension) {
      for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank)) {
        result[dimension] = dimension == *symbolDimension
                                ? shape_expr::symbol(term->first)
                                : constant(observed[dimension]);
      }
      return result;
    }
    // Source extents merged into one (a step's heads and tokens as the rows a
    // rotation multiplies): the result's boundaries are its source's.
    if (std::optional<Shape> merged = relayoutByBoundaries(source, observed))
      return merged;
    arithmetic.clearFailure();
    // What the source's varying extents became, its numbers do not say (a
    // run of rows split into blocks of them): the result's other extents
    // are sizes of their own.
    unmatchedExtents.assign(unmatched.begin(), unmatched.end());
  }
  if (recovered != expected) {
    arithmetic.nonAffine("reinterpreted shape holds " + Twine(recovered) +
                         " elements, source holds " + Twine(expected));
    return std::nullopt;
  }
  return result;
}

SmallVector<Expr, 2> Symbolizer::multiplesOf(int64_t observed) {
  SmallVector<Expr, 2> found;
  for (StringRef name : solver->getFree(Origin::Input)) {
    const int64_t value = *solver->valueOf(name);
    if (value > 1 && observed % value == 0)
      found.push_back(
          arithmetic.scale(shape_expr::symbol(name), observed / value));
  }
  return found;
}

std::optional<Shape>
Symbolizer::relayoutByBoundaries(const Shape &source,
                                 ArrayRef<int64_t> observed) {
  const auto same = [](const Expr &a, const Expr &b) {
    return a.hasSameTerms(b) && a.offset == b.offset;
  };
  // The source's cumulative element counts, as expressions and numbers.
  SmallVector<Expr, kGgmlRank + 1> bounds{constant(1)};
  for (const Expr &extent : source)
    bounds.push_back(arithmetic.multiply(bounds.back(), extent));
  SmallVector<int64_t, kGgmlRank + 1> boundValues;
  for (const Expr &bound : bounds)
    boundValues.push_back(at(bound));
  if (arithmetic.hasFailure())
    return std::nullopt;

  Shape result;
  Expr below = constant(1);
  int64_t belowValue = 1;
  // The source boundary the dimension below ends at, when it ends at one.
  unsigned belowAt = 0;
  // Where the dimension below ends inside a source extent (a sequence's
  // tokens in the step's): that extent and the factor of it below.
  std::optional<std::pair<unsigned, Expr>> inside;
  for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank)) {
    int64_t reach = 0;
    if (llvm::MulOverflow(belowValue, observed[dimension], reach)) {
      arithmetic.overflow("reinterpreted shape overflows int64");
      return std::nullopt;
    }
    std::optional<Expr> boundary;
    std::optional<unsigned> boundaryAt;
    std::optional<std::pair<unsigned, Expr>> endsInside;
    for (unsigned k = 0; k < bounds.size() && !boundary; ++k)
      if (boundValues[k] == reach) {
        boundary = bounds[k];
        boundaryAt = k;
      }
    if (!boundary) {
      // Inside source extent k: the source boundary below it times the one
      // factor of that extent the number names.
      for (unsigned k = 0; k + 1 < bounds.size(); ++k) {
        if (!(boundValues[k] < reach && reach < boundValues[k + 1]) ||
            reach % boundValues[k] != 0)
          continue;
        const int64_t part = reach / boundValues[k];
        SmallVector<Expr, 2> factors;
        SmallVector<Expr, 3> candidates{constant(part)};
        candidates.append(multiplesOf(part));
        for (const Expr &candidate : candidates)
          if (arithmetic.quotient(source[k], candidate) &&
              !llvm::any_of(factors,
                            [&](const Expr &f) { return same(f, candidate); }))
            factors.push_back(candidate);
        // A product made of two whole extents (each maybe a number times
        // one) splits back as it was made.
        if (factors.size() > 1)
          if (std::optional<std::pair<StringRef, int64_t>> whole =
                  source[k].getSingleTerm();
              whole && source[k].offset == 0)
            if (auto inner = innerFactors.find(whole->first);
                inner != innerFactors.end())
              if (auto first = llvm::find_if(
                      factors,
                      [&](const Expr &f) {
                        std::optional<std::pair<StringRef, int64_t>> term =
                            f.getSingleTerm();
                        return term && f.offset == 0 &&
                               term->first == inner->second;
                      });
                  first != factors.end())
                factors = {*first};
        if (factors.size() != 1) {
          arithmetic.unresolved("dimension " + Twine(dimension) +
                                " splits extent " + Twine(k) + " in " +
                                Twine(factors.size()) + " ways");
          return std::nullopt;
        }
        boundary = arithmetic.multiply(bounds[k], factors.front());
        endsInside = std::make_pair(k, factors.front());
        break;
      }
    }
    if (!boundary) {
      arithmetic.unresolved("dimension " + Twine(dimension) +
                            " ends at no boundary of its source");
      return std::nullopt;
    }
    std::optional<Expr> extent;
    if (same(*boundary, below)) {
      extent = constant(1);
    } else if (inside && boundaryAt && *boundaryAt > inside->first) {
      // From inside source extent k to a boundary of the source: the rest of
      // extent k, and the whole extents after it.
      extent = arithmetic.quotient(source[inside->first], inside->second);
      for (unsigned k = inside->first + 1; extent && k < *boundaryAt; ++k)
        extent = arithmetic.multiply(*extent, source[k]);
    } else {
      extent = arithmetic.quotient(*boundary, below);
    }
    if (!extent || at(*extent) != observed[dimension]) {
      std::string sizes;
      for (unsigned d : llvm::seq<unsigned>(kGgmlRank))
        sizes += (d ? "," : "") + std::to_string(at(source[d])) + "/" +
                 std::to_string(observed[d]);
      arithmetic.unresolved("dimension " + Twine(dimension) +
                            " is no exact part of its source (source/result " +
                            sizes + ")");
      return std::nullopt;
    }
    // Two whole source extents of one symbol each (times a number) made
    // one: a declared product, its inner factor remembered.
    if (!inside && !endsInside && boundaryAt && *boundaryAt == belowAt + 2)
      if (std::optional<std::pair<StringRef, int64_t>> made =
              extent->getSingleTerm();
          made && extent->offset == 0 && arithmetic.factorsOf(made->first))
        if (std::optional<std::pair<StringRef, int64_t>> first =
                source[belowAt].getSingleTerm();
            first && source[belowAt].offset == 0)
          innerFactors[made->first] = first->first;
    result.push_back(*extent);
    below = *boundary;
    belowValue = reach;
    if (boundaryAt)
      belowAt = *boundaryAt;
    inside = endsInside;
  }
  if (!same(below, bounds.back())) {
    arithmetic.nonAffine(
        "reinterpreted shape does not hold its source's elements");
    return std::nullopt;
  }
  return result;
}

LogicalResult Symbolizer::verify() {
  // Evaluating a derived expression at the capture's symbol values must
  // reproduce the observed extent exactly, so a wrong rule fails on the graph
  // that produced it.
  for (auto &[value, description] : derived) {
    // (`finish` has made every stride and offset an expression.)
    const Shape &strides = *description.strides;
    std::optional<SmallVector<int64_t, 4>> observedShape =
        getObservedExtents(value);
    std::optional<SmallVector<int64_t, 4>> observedStrides =
        getObservedStrides(value);
    if (!observedShape || !observedStrides)
      return reportOn(value) << "lost its observed `ggml.ne` or `ggml.nb`";

    for (unsigned dimension = 0; dimension < kGgmlRank; ++dimension) {
      arithmetic.clearFailure();
      const int64_t derivedExtent = at(description.shape[dimension]);
      const int64_t derivedStride = at(strides[dimension]);
      if (arithmetic.hasFailure())
        return reportOn(value)
               << "cannot evaluate: " << arithmetic.getFailure();
      // With the module's symbols, what is written back is stated in them.
      const auto stated = [&](const Expr &expression) {
        return inferring ||
               llvm::all_of(expression.terms, [&](const auto &term) {
                 return llvm::is_contained(declaredOrder, term.first) ||
                        llvm::any_of(declaredProducts, [&](const auto &p) {
                          return p[0] == term.first;
                        });
               });
      };
      if (!stated(description.shape[dimension]) || !stated(strides[dimension]))
        return reportOn(value) << "dimension " << dimension
                               << " is no expression of the module's symbols";
      if (derivedExtent != (*observedShape)[dimension]) {
        return reportOn(value)
               << "derived extent " << derivedExtent << " at dimension "
               << dimension << " but the capture observed "
               << (*observedShape)[dimension];
      }
      // A trailing dimension of one element past two request-dependent
      // extents steps nowhere, and its dense stride is none to compare; nor
      // is a view's that keeps its neighbour's for that reason,
      // nor an input's always of one element (a scheduler's copy of a view
      // keeps the view's strides there, and the code reads an input dense).
      const bool free =
          (description.freeStrides & (1u << dimension)) ||
          (isa<BlockArgument>(value) && derivedExtent == 1 &&
           isConstant(description.shape[dimension])) ||
          (dimension > 0 && derivedExtent == 1 &&
           strides[dimension].hasSameTerms(strides[dimension - 1]) &&
           strides[dimension].offset == strides[dimension - 1].offset &&
           !isConstant(strides[dimension]));
      if (!free && derivedStride != (*observedStrides)[dimension]) {
        return reportOn(value)
               << "derived stride " << derivedStride << " at dimension "
               << dimension << " but the capture observed "
               << (*observedStrides)[dimension];
      }
    }

    if (std::optional<int64_t> observedOffset = getStorageOffset(value)) {
      arithmetic.clearFailure();
      const int64_t offset = at(*description.storageOffset);
      if (arithmetic.hasFailure())
        return reportOn(value)
               << "cannot evaluate: " << arithmetic.getFailure();
      if (offset != *observedOffset) {
        return reportOn(value)
               << "derived storage offset " << offset
               << " but the capture observed " << *observedOffset;
      }
    }
  }
  return success();
}

void Symbolizer::writeBack() {
  MLIRContext *context = function.getContext();
  Builder builder(context);

  const auto toList = [&](const Shape &expressions) {
    SmallVector<Attribute, kGgmlRank> entries;
    for (const Expr &expression : expressions)
      entries.push_back(toAttribute(context, expression));
    return entries;
  };

  // What was derived is the value's layout, and a value's layout is its type.
  // Setting it also sets the shape, since `#ggml.layout` requires the two to
  // be the same four extents read in opposite directions.
  const auto symbolicType = [&](Value value, const Derived &description) {
    auto typed = cast<RankedTensorType>(value.getType());
    // What the bytes are encoded as is not something a shape says, so it is
    // carried across rather than derived.
    StringAttr storage;
    if (auto was = dyn_cast_or_null<LayoutAttr>(typed.getEncoding()))
      storage = was.getStorage();
    return withGgmlLayout(
        typed, LayoutAttr::get(context, toList(description.shape),
                               toList(*description.strides),
                               toAttribute(context, *description.storageOffset),
                               storage));
  };

  for (auto &[value, description] : derived) {
    Operation *producer = value.getDefiningOp();
    if (!producer)
      continue;
    value.setType(symbolicType(value, description));
  }

  Block &entry = function.getBody().front();
  for (BlockArgument argument : entry.getArguments()) {
    auto entryDerived = derived.find(argument);
    if (entryDerived != derived.end())
      argument.setType(symbolicType(argument, entryDerived->second));
  }

  // The entry signature follows the argument and result types.
  SmallVector<Type> results(function.getResultTypes());
  auto terminator = cast<func::ReturnOp>(entry.getTerminator());
  results.assign(terminator.getOperandTypes().begin(),
                 terminator.getOperandTypes().end());
  function.setType(builder.getFunctionType(entry.getArgumentTypes(), results));
}

//===----------------------------------------------------------------------===//
// The result
//===----------------------------------------------------------------------===//

LogicalResult Symbolizer::finish() {
  // Every operation has a rule, and a round derived it.
  WalkResult walked = function.walk([&](Operation *op) {
    if (!isa_and_nonnull<GgmlDialect>(op->getDialect()) ||
        op->getNumResults() != 1 || derived.count(op->getResult(0)))
      return WalkResult::advance();
    op->emitOpError() << "cannot derive its result: an operand has no derived "
                         "shape";
    return WalkResult::interrupt();
  });
  if (walked.wasInterrupted())
    return failure();

  for (auto &[value, description] : derived) {
    for (Expr &extent : description.shape)
      extent = solver->resolve(extent);
    if (description.strides) {
      for (Expr &stride : *description.strides)
        stride = solver->resolve(stride);
    } else if (inferring) {
      // A layout no affine expression holds is the one the capture saw:
      // strides say nothing of which extents are one size.
      description.strides.emplace();
      if (std::optional<SmallVector<int64_t, kGgmlRank>> observed =
              getObservedStrides(value))
        for (int64_t stride : *observed)
          description.strides->push_back(constant(stride));
    } else {
      return reportOn(value)
             << "cannot express its layout: two varying extents multiply";
    }
    if (description.storageOffset)
      description.storageOffset = solver->resolve(*description.storageOffset);
    else if (inferring)
      description.storageOffset = constant(getStorageOffset(value).value_or(0));
    else
      return reportOn(value) << "cannot resolve its position in its storage";
  }
  return success();
}

void Symbolizer::writeInferred() {
  Builder builder(function.getContext());
  // Each guess's class - the guess it is one with - or its number. One the
  // others make otherwise (one more than another) is a class of its own,
  // which the next derivation makes what the others make again.
  SmallVector<NamedAttribute> classes;
  SmallVector<NamedAttribute> scales;
  // A class that is the product of two others (an image's tokens, its
  // columns times its rows of patches), by the classes' guesses - a guess's
  // class, or a quotient's - and the number it is times their product where
  // the factors are multiples of the classes (patches in threes).
  llvm::StringMap<std::pair<StringRef, StringRef>> productClasses;
  llvm::StringMap<int64_t> productScales;
  // Guesses solved as a number times a declared product of classes, by the
  // product: the first such guess, which names the class, and the number.
  llvm::StringMap<std::pair<StringRef, int64_t>> productGuesses;
  const auto classOfFactor = [&](StringRef factor) -> std::optional<StringRef> {
    const Expr resolved = solver->resolve(solver->symbolOf(factor));
    std::optional<std::pair<StringRef, int64_t>> term =
        resolved.getSingleTerm();
    if (!term || term->second != 1 || resolved.offset != 0 ||
        (!llvm::is_contained(declaredOrder, term->first) &&
         !quotients.contains(term->first)))
      return std::nullopt;
    return term->first;
  };
  for (StringRef name : declaredOrder) {
    if (!solver->isDeclared(name))
      continue;
    const Expr resolved = solver->resolve(symbol(name));
    std::optional<std::pair<StringRef, int64_t>> term =
        resolved.getSingleTerm();
    std::optional<std::pair<StringRef, StringRef>> factors =
        term && resolved.offset == 0 ? solver->factorsOf(term->first)
                                     : std::nullopt;
    std::optional<StringRef> a =
        factors ? classOfFactor(factors->first) : std::nullopt;
    std::optional<StringRef> b =
        factors ? classOfFactor(factors->second) : std::nullopt;
    if (a && b && term->second >= 1) {
      auto [first, inserted] =
          productGuesses.try_emplace(term->first, name, term->second);
      if (inserted) {
        productClasses.try_emplace(name, *a, *b);
        if (term->second > 1)
          productScales[name] = term->second;
      }
      const bool alike = first->second.second == term->second;
      classes.push_back(builder.getNamedAttr(
          name, builder.getStringAttr(alike ? first->second.first : name)));
      continue;
    }
    // A multiple of a quotient (an image's width, its patches times the
    // patch): of the quotient's class, at that scale.
    const bool scaled = term && term->second > 1 && resolved.offset == 0 &&
                        quotients.contains(term->first);
    if (scaled)
      scales.push_back(
          builder.getNamedAttr(name, builder.getI64IntegerAttr(term->second)));
    Attribute described =
        resolved.isConstant()
            ? Attribute(builder.getI64IntegerAttr(resolved.offset))
        : term && (term->second == 1 || scaled) && resolved.offset == 0
            ? Attribute(builder.getStringAttr(term->first))
            : Attribute(builder.getStringAttr(name));
    classes.push_back(builder.getNamedAttr(name, described));
  }
  // Each class's least and greatest size at which every view lies inside its
  // source: one coefficient's bound of a slack that must not be negative.
  llvm::StringMap<std::pair<int64_t, int64_t>> ranges;
  for (const AtLeast &bound : bounds) {
    std::optional<Expr> big = solver->linearize(bound.big);
    std::optional<Expr> small = solver->linearize(bound.small);
    if (!big || !small)
      continue;
    Arithmetic local;
    const Expr slack = local.add(*big, local.scale(*small, -1));
    std::optional<std::pair<StringRef, int64_t>> term = slack.getSingleTerm();
    if (local.hasFailure() || !term)
      continue;
    auto &range =
        ranges
            .try_emplace(term->first, std::numeric_limits<int64_t>::min(),
                         std::numeric_limits<int64_t>::max())
            .first->second;
    if (term->second > 0)
      range.first = std::max(
          range.first, llvm::divideCeilSigned(-slack.offset, term->second));
    else
      range.second = std::min(
          range.second, llvm::divideFloorSigned(slack.offset, -term->second));
  }
  SmallVector<NamedAttribute> rangeAttributes;
  for (const auto &entry : ranges)
    rangeAttributes.push_back(builder.getNamedAttr(
        entry.getKey(), builder.getDenseI64ArrayAttr(
                            {entry.second.first, entry.second.second})));
  // A merged product's class is one too.
  const auto classOf =
      [&](const Expr &expression,
          bool quotient) -> std::optional<std::pair<StringRef, int64_t>> {
    const Expr resolved = solver->resolve(expression);
    std::optional<std::pair<StringRef, int64_t>> term =
        resolved.getSingleTerm();
    if (!term || term->second < 1 || resolved.offset != 0 ||
        (!llvm::is_contained(declaredOrder, term->first) &&
         !(quotient && quotients.contains(term->first))))
      return std::nullopt;
    return term;
  };
  for (const MergedProduct &product : mergedProducts) {
    auto whole = classOf(solver->symbolOf(product.name), /*quotient=*/false);
    auto a = classOf(product.a, true), b = classOf(product.b, true);
    if (!whole || !a || !b || whole->second != 1 || whole->first == a->first ||
        whole->first == b->first)
      continue;
    if (productClasses.try_emplace(whole->first, a->first, b->first).second &&
        a->second * b->second > 1)
      productScales[whole->first] = a->second * b->second;
  }
  SmallVector<NamedAttribute> productAttributes;
  for (const auto &entry : productClasses)
    productAttributes.push_back(builder.getNamedAttr(
        entry.getKey(),
        builder.getStrArrayAttr({entry.second.first, entry.second.second})));
  SmallVector<NamedAttribute> productScaleAttributes;
  for (const auto &entry : productScales)
    productScaleAttributes.push_back(builder.getNamedAttr(
        entry.getKey(), builder.getI64IntegerAttr(entry.second)));
  if (auto module = function->getParentOfType<ModuleOp>()) {
    module->setAttr("ggml.inferred", builder.getDictionaryAttr(classes));
    module->setAttr("ggml.inferred_products",
                    builder.getDictionaryAttr(productAttributes));
    module->setAttr("ggml.inferred_product_scales",
                    builder.getDictionaryAttr(productScaleAttributes));
    module->setAttr("ggml.inferred_scales", builder.getDictionaryAttr(scales));
    module->setAttr("ggml.inferred_bounds",
                    builder.getDictionaryAttr(rangeAttributes));
  }
}

llvm::DenseSet<Operation *> Symbolizer::probeDecidedOpen() {
  llvm::DenseSet<Operation *> decided;
  // What fails here is said again, or not at all, by the run that follows.
  ScopedDiagnosticHandler quiet(function.getContext(),
                                [](Diagnostic &) { return success(); });
  if (failed(readDeclarations()) || failed(learnSymbolValues()))
    return decided;
  constexpr unsigned kRounds = 256;
  for (unsigned round = 0; round < kRounds; ++round) {
    if (failed(deriveAll()) || contradicted) {
      return decided;
    }
    if (solver->takeChanged())
      continue;
    adoptStepTokens();
    if (solver->takeChanged())
      continue;
    if (pairMergedProducts()) {
      (void)solver->takeChanged();
      continue;
    }
    break;
  }
  if (contradicted)
    return decided;
  // Decided: an unknown solved in the request's symbols and numbers alone,
  // no other unknown (two results found equal say nothing of either).
  for (auto &[op, redrawn] : openRedraws)
    if (llvm::any_of(redrawn.unknowns, [&](const Expr &extent) {
          if (isConstant(extent))
            return false;
          return llvm::none_of(
              solver->resolve(extent).terms,
              [](const auto &term) { return term.first.starts_with("%"); });
        }))
      decided.insert(op);
  return decided;
}

LogicalResult Symbolizer::run() {
  if (failed(readDeclarations()) || failed(learnSymbolValues()))
    return failure();

  // Each round derives everything from what is known and hands the solver
  // what it meets. A round that teaches nothing ends with what nothing
  // decides fixed at what the capture saw - views' starts at their source's
  // beginning, then lengths, then the other starts, then products named as
  // unknowns - and the next derives from that.
  constexpr unsigned kRounds = 256;
  for (unsigned round = 0;; ++round) {
    if (round == kRounds)
      return function.emitOpError() << "extents do not settle";
    if (failed(deriveAll()))
      return failure();
    if (solver->takeChanged())
      continue;
    adoptStepTokens();
    if (contradicted)
      return contradicted->emitOpError()
             << "cannot hold what the capture saw: " << contradiction;
    if (solver->takeChanged())
      continue;
    if (pairMergedProducts()) {
      (void)solver->takeChanged();
      continue;
    }
    if (solver->pin(Origin::Start, /*zeroOnly=*/true,
                    /*undecidedOnly=*/false)) {
      (void)solver->takeChanged();
      continue;
    }
    // Open results nothing that reads them decided, redrawn from their
    // sources, before what is left is pinned at the capture's numbers.
    if (redrawOpenDefaults() && solver->takeChanged())
      continue;
    if (solver->pin(Origin::Extent, false, true) ||
        solver->pin(Origin::Start, false, true) ||
        solver->pin(Origin::Product, false, true)) {
      (void)solver->takeChanged();
      continue;
    }
    // Inferring, inputs whose product is a number vary only together, as no
    // request does; and what a rule still cannot derive is derived at the
    // sizes its operands had.
    if (inferring &&
        (solver->fixInputProducts() || (stuck && fixInputsOf(stuck)))) {
      (void)solver->takeChanged();
      continue;
    }
    // With the module's symbols, a product of them its declared ones do not
    // make (three of an image's sizes) is no extent the module can state:
    // it is the number the capture saw.
    if (!inferring && solver->pinFree(Origin::Product)) {
      (void)solver->takeChanged();
      continue;
    }
    if (!stuck)
      break;
    return stuck->emitOpError() << "cannot derive its extents: " << stuckReason;
  }
  if (failed(finish()) || failed(verify()))
    return failure();
  if (inferring)
    writeInferred();
  else
    writeBack();
  return success();
}

struct GgmlSymbolizeShapesPass
    : impl::GgmlSymbolizeShapesPassBase<GgmlSymbolizeShapesPass> {
  using GgmlSymbolizeShapesPassBase::GgmlSymbolizeShapesPassBase;

  void runOnOperation() override {
    for (func::FuncOp function : getOperation().getOps<func::FuncOp>()) {
      if (function.getBody().empty())
        continue;
      // A CONT's extents left to its readers where they decide them, else
      // redrawn as a reshape's.
      const llvm::DenseSet<Operation *> open =
          Symbolizer(function).probeDecidedOpen();
      Symbolizer symbolizer(function, &open);
      if (failed(symbolizer.run()))
        return signalPassFailure();
    }
  }
};

} // namespace

} // namespace ggml
} // namespace mlir
